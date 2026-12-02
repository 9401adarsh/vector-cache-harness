#include "vector_cache_harness/replay.hpp"
#include "vector_cache_harness/cache/lru.hpp"
#include "vector_cache_harness/cache/tiny_lfu.hpp"
#include "vector_cache_harness/cache/gds.hpp"
#include "vector_cache_harness/cache/prediction.hpp"
#include "vector_cache_harness/features.hpp"
#include "vector_cache_harness/model.hpp"
#include "vector_cache_harness/tree_model.hpp"
#include <memory>
#include <type_traits>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cerrno>
#include <system_error>
#include <time.h>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <variant>

namespace {
using u64 = std::uint64_t;

u64 thread_cpu_ns() {
    timespec timestamp{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &timestamp) != 0)
        throw std::system_error(errno, std::generic_category(), "CLOCK_THREAD_CPUTIME_ID failed");
    return static_cast<u64>(timestamp.tv_sec)*1000000000ULL + static_cast<u64>(timestamp.tv_nsec);
}

struct TimingCalibration {
    static constexpr size_t samples = 101;
    u64 cpu_ns;
    u64 wall_ns;
};

TimingCalibration calibrate_timing_bracket() {
    std::array<u64,TimingCalibration::samples> cpu{}, wall{};
    for (size_t i=0; i<TimingCalibration::samples; ++i) {
        const auto cpu_start=thread_cpu_ns();
        const auto wall_start=std::chrono::steady_clock::now();
        // Empty bracket: same clock-read ordering as policy access, no subtraction.
        const auto wall_end=std::chrono::steady_clock::now();
        const auto cpu_end=thread_cpu_ns();
        cpu[i]=cpu_end-cpu_start;
        wall[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(wall_end-wall_start).count();
    }
    std::sort(cpu.begin(),cpu.end());
    std::sort(wall.begin(),wall.end());
    return {cpu[TimingCalibration::samples/2],wall[TimingCalibration::samples/2]};
}

u64 integer(const std::string& value) {
    u64 result = 0;
    auto [end, error] = std::from_chars(value.data(), value.data()+value.size(), result);
    if (error != std::errc{} || end != value.data()+value.size() || value.empty())
        throw std::invalid_argument("Invalid unsigned CSV integer");
    return result;
}

u64 unsigned_setting(const json& value) {
    if (!value.is_number_unsigned()) throw std::invalid_argument("Expected unsigned integer setting");
    return value.get<u64>();
}

// The artifact contract uses only numeric fields and unquoted split names.
class Csv {
public:
    Csv(const fs::path& path, const std::string& header) : input_(path) {
        std::string line;
        if (!input_ || !std::getline(input_, line)) throw std::invalid_argument("Cannot read CSV " + path.string());
        trim_cr(line);
        if (line != header) throw std::invalid_argument("CSV header mismatch");
    }
    bool next(std::vector<std::string>& fields, size_t columns) {
        std::string line;
        if (!std::getline(input_, line)) {
            if (!input_.eof()) throw std::runtime_error("CSV read failed");
            return false;
        }
        trim_cr(line);
        fields.clear();
        size_t begin = 0;
        while (true) {
            auto end = line.find(',', begin);
            fields.push_back(line.substr(begin, end == std::string::npos ? end : end-begin));
            if (end == std::string::npos) break;
            begin = end+1;
        }
        if (fields.size() != columns) throw std::invalid_argument("CSV column count mismatch");
        return true;
    }
private:
    static void trim_cr(std::string& line) { if (!line.empty() && line.back() == '\r') line.pop_back(); }
    std::ifstream input_;
};

struct Counters {
    u64 queries=0, accesses=0, hits=0, misses=0, fetched_bytes=0;
    u64 modeled_scanned_vectors=0, evictions=0, peak_resident_payload_bytes=0;
    u64 cache_decision_wall_ns=0, cache_decision_cpu_ns=0;
    u64 peak_policy_metadata_bytes=0, peak_total_cache_bytes=0;
    double modeled_fetch_cost_ms=0;

    explicit Counters(u64 metadata=0)
        : peak_policy_metadata_bytes(metadata), peak_total_cache_bytes(metadata) {}

    void record(u64 bytes, u64 vectors, bool hit, u64 victims, u64 resident,
                u64 total_resident, u64 decision_ns, u64 decision_cpu_ns, double fetch_cost) {
        ++accesses;
        modeled_scanned_vectors += vectors;
        peak_resident_payload_bytes = std::max(peak_resident_payload_bytes, resident);
        peak_total_cache_bytes = std::max(peak_total_cache_bytes, total_resident);
        // Empty partitions count as probes, but do not consult or populate the cache.
        if (!bytes) return;
        if (hit) ++hits;
        else { ++misses; fetched_bytes += bytes; modeled_fetch_cost_ms += fetch_cost; }
        evictions += victims;
        cache_decision_wall_ns += decision_ns;
        cache_decision_cpu_ns += decision_cpu_ns;
    }
    json output() const {
        return {{"queries",queries},{"accesses",accesses},{"hits",hits},{"misses",misses},
            {"fetched_bytes",fetched_bytes},{"modeled_scanned_vectors",modeled_scanned_vectors},
            {"modeled_distance_evaluations",modeled_scanned_vectors},
            {"probe_selection_cpu_ns",nullptr},{"probe_selection_status","not_executed_frozen_h1_trace"},
            {"evictions",evictions},{"peak_resident_payload_bytes",peak_resident_payload_bytes},
            {"peak_policy_metadata_bytes",peak_policy_metadata_bytes},{"peak_total_cache_bytes",peak_total_cache_bytes},
            {"modeled_fetch_cost_ms",modeled_fetch_cost_ms},{"cache_decision_wall_ns",cache_decision_wall_ns},
            {"cache_decision_cpu_ns",cache_decision_cpu_ns}};
    }
};
} // namespace

json replay(const fs::path& config_path, const fs::path& index_path, const fs::path& trace_path) {
    const auto config_bytes = read_bytes(config_path);
    const auto config = json::parse(config_bytes);
    const auto policy = config.at("policy").get<std::string>();
    const bool tinylfu = policy == "tinylfu_lru";
    const bool gds = policy == "gds";
    const bool learned=policy=="history_prediction" || policy=="ivf_prediction";
    if (policy != "lru" && !tinylfu && !gds && !learned) throw std::invalid_argument("Unsupported replay policy");
    const bool total_memory = config.contains("total_budget_bytes");
    if (total_memory == config.contains("payload_budget_bytes"))
        throw std::invalid_argument("Specify exactly one total or payload budget");
    const std::string budget_key = total_memory ? "total_budget_bytes" : "payload_budget_bytes";
    const auto budget = unsigned_setting(config.at(budget_key));
    const auto warmup = unsigned_setting(config.at("warmup_query_events"));
    const double latency = config.at("request_latency_ms").get<double>();
    const double bandwidth = config.at("bandwidth_MiB_per_second").get<double>();
    if (!std::isfinite(latency) || latency < 0 || !std::isfinite(bandwidth) || bandwidth <= 0)
        throw std::invalid_argument("Invalid fetch-cost parameters");

    const auto index = manifest(index_path);
    const auto metric_name=index.at("settings").at("metric").get<std::string>();
    const auto metric=vector_cache_harness::parse_distance_metric(metric_name);
    if (index.at("kind") != "index")
        throw std::invalid_argument("Unsupported replay index");
    const auto prepared_path = index_path.parent_path()/index.at("settings").at("prepared_manifest").get<std::string>();
    const auto prepared = manifest(prepared_path);
    const auto trace = manifest(trace_path);
    if (prepared.at("settings").at("metric")!=metric_name || trace.at("settings").at("metric")!=metric_name || prepared.at("kind") != "prepared" || prepared.at("artifact_id") != index.at("parents").at("prepared") ||
        trace.at("kind") != "h1_workload_trace" || trace.at("parents").at("index") != index.at("artifact_id") ||
        trace.at("parents").at("prepared") != prepared.at("artifact_id"))
        throw std::invalid_argument("Replay artifact identity mismatch");

    const auto shape = prepared.at("files").at("database").at("shape").get<std::vector<u64>>();
    if (shape.size()!=2 || shape[1]==0 || shape[1]>(std::numeric_limits<u64>::max()-8)/4)
        throw std::invalid_argument("Database shape invalid");
    const u64 row_bytes = 4*shape[1]+8;
    const u64 partitions = unsigned_setting(index.at("settings").at("partitions"));
    if (!partitions || partitions > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Partition count invalid");
    const auto offsets = array<u64>(index_path.parent_path(), index.at("files").at("offsets"), "<u8");
    if (offsets.size()!=partitions+1 || offsets.front()!=0 || offsets.back()!=shape[0] ||
        !std::is_sorted(offsets.begin(),offsets.end()))
        throw std::invalid_argument("Partition offsets invalid");
    std::vector<u64> counts(partitions), payloads(partitions);
    for (size_t p=0; p<partitions; ++p) {
        counts[p]=offsets[p+1]-offsets[p];
        if (counts[p] > std::numeric_limits<u64>::max()/row_bytes)
            throw std::invalid_argument("Partition payload overflow");
        payloads[p]=counts[p]*row_bytes;
    }
    const auto nprobes = unsigned_setting(trace.at("settings").at("nprobes"));
    if (!nprobes || nprobes>partitions) throw std::invalid_argument("Trace probe count invalid");
    const auto expected_rows = unsigned_setting(trace.at("settings").at("row_count"));
    const auto& files = trace.at("files");
    Csv events(trace_path.parent_path()/files.at("events").at("path").get<std::string>(),
               "query_event_id,query_vector_id,split");
    Csv accesses(trace_path.parent_path()/files.at("accesses").at("path").get<std::string>(),
                 "query_event_id,partition_id,probe_rank,centroid_distance,payload_bytes,vector_count");
    using vector_cache_harness::cache::BudgetMode;
    using vector_cache_harness::cache::LruCache;
    using vector_cache_harness::cache::TinyLfuCache;
    using vector_cache_harness::cache::GdsCache;
    using vector_cache_harness::cache::PredictionCache;
    using namespace vector_cache_harness;
    const auto partition_count = static_cast<std::uint32_t>(partitions);
    const auto mode = total_memory ? BudgetMode::TotalMemory : BudgetMode::PayloadOnly;
    std::uint32_t sketch_width=0;
    u64 sample_multiplier=0, sample_size=0, mean_payload_ceil=0;
    if (tinylfu) {
        const auto width = unsigned_setting(config.at("sketch_width"));
        if (width < 16 || width > std::numeric_limits<std::uint32_t>::max() || (width & (width-1)))
            throw std::invalid_argument("TinyLFU sketch width must be a power of two >=16");
        sketch_width = static_cast<std::uint32_t>(width);
        sample_multiplier = unsigned_setting(config.at("sample_multiplier"));
        if (!sample_multiplier) throw std::invalid_argument("TinyLFU sample multiplier must be positive");
        const auto required = TinyLfuCache::metadata_bytes_for(partition_count, sketch_width);
        if (total_memory && budget < required) throw std::invalid_argument("Budget below TinyLFU metadata");
        const auto capacity = total_memory ? budget-required : budget;
        if (shape[0] > std::numeric_limits<u64>::max()/row_bytes)
            throw std::invalid_argument("Total index payload overflow");
        const auto total_payload = shape[0]*row_bytes;
        // Mean includes empty partitions and rounds upward to a whole byte.
        mean_payload_ceil = total_payload/partitions + (total_payload%partitions != 0);
        // An entirely empty index has no updates; resolve one sample unit without dividing by zero.
        const auto units = mean_payload_ceil ? std::max<u64>(1,capacity/mean_payload_ceil) : 1;
        if (sample_multiplier > std::numeric_limits<u64>::max()/units)
            throw std::invalid_argument("TinyLFU sample size overflow");
        sample_size = sample_multiplier*units;
    }
    std::unique_ptr<FeatureEngine> feature_engine;
    std::unique_ptr<LogisticModel> model;
    std::unique_ptr<TreeModel> tree_model;
    const auto model_family=config.value("model_family",std::string("logistic_regression"));
    const bool trees=learned && model_family=="hist_gradient_boosting";
    if(learned && !trees && model_family!="logistic_regression") throw std::invalid_argument("Unsupported model family");
    u64 model_metadata=0;
    u64 extra_metadata=0;
    std::string feature_hash,model_hash;
    if (learned) {
        const auto feature_bytes=read_bytes(config.at("feature_config_path").get<std::string>());
        const auto fc=json::parse(feature_bytes);
        FeatureConfig cfg;
        cfg.profile_query_events=unsigned_setting(fc.at("profile_query_events"));
        cfg.windows=fc.at("windows").get<std::array<std::size_t,3>>();
        cfg.activity_window=unsigned_setting(fc.at("activity_window"));
        cfg.previous_accesses=unsigned_setting(fc.at("previous_accesses"));
        cfg.partner_capacity=unsigned_setting(fc.at("partner_capacity"));
        cfg.spatial_neighbors=unsigned_setting(fc.at("spatial_neighbors"));
        cfg.epsilon=fc.at("epsilon").get<double>();
        feature_hash=sha256(feature_bytes);
        const fs::path model_path=config.at("model_path").get<std::string>();
        if(trees) tree_model=std::make_unique<TreeModel>(model_path,index.at("artifact_id").get<std::string>(),feature_hash);
        else model=std::make_unique<LogisticModel>(model_path,index.at("artifact_id").get<std::string>(),feature_hash);
        model_metadata=trees?tree_model->metadata_bytes():model->metadata_bytes();
        model_hash=sha256(read_bytes(model_path));
        const auto feature_count=trees?tree_model->feature_count():model->feature_count();
        if (policy=="history_prediction" ? feature_count!=8 : (feature_count!=12 && feature_count!=15))
            throw std::invalid_argument("Policy/model feature mismatch");
        const auto centers=array<float>(index_path.parent_path(),index.at("files").at("centroids"),"<f4");
        feature_engine=std::make_unique<FeatureEngine>(payloads,centers,shape[1],cfg,policy=="history_prediction",metric,feature_count==12);
        extra_metadata=feature_engine->metadata_bytes()+model_metadata+sizeof(feature_engine)+sizeof(model)+sizeof(tree_model);
        if(total_memory && budget<extra_metadata) throw std::invalid_argument("Budget below feature/model metadata");
    }
    const auto cache_budget=total_memory?budget-extra_metadata:budget;
    // Variant dispatch is replay glue; each policy accounts for its own allocated storage.
    using Cache = std::variant<LruCache,TinyLfuCache,GdsCache,PredictionCache>;
    Cache cache = learned
        ? Cache(std::in_place_type<PredictionCache>,cache_budget,partition_count,config.at("aging_half_life_queries").get<double>(),mode)
        : tinylfu
        ? Cache(std::in_place_type<TinyLfuCache>,budget,partition_count,sketch_width,sample_size,mode)
        : gds ? Cache(std::in_place_type<GdsCache>,budget,partition_count,latency,bandwidth,mode)
              : Cache(std::in_place_type<LruCache>,budget,partition_count,mode);
    const auto metadata = std::visit([](const auto& c) { return c.metadata_bytes(); },cache)+extra_metadata;
    json splits = json::object();
    Counters cold(metadata), warm(metadata);
    std::string split;
    std::set<std::string> visited_splits;
    u64 previous_event=0, rows=0, split_position=0;
    bool has_event=false;
    std::vector<std::string> event, access;
    const auto calibration=calibrate_timing_bracket();
    const bool audit=config.value("audit_decisions",false);
    json decisions=json::array();
    std::vector<Probe> query_probes(nprobes);
    while (events.next(event,3)) {
        const auto event_id = integer(event[0]);
        (void)integer(event[1]);
        if (has_event && event_id<=previous_event) throw std::invalid_argument("Query events must increase");
        previous_event=event_id; has_event=true;
        if (event[2]!="train" && event[2]!="validation") throw std::invalid_argument("Pilot replay only accepts train/validation");
        if (event[2]!=split) {
            if (!split.empty()) splits[split]={{"cold",cold.output()},{"warm",warm.output()}};
            if (!visited_splits.insert(event[2]).second) throw std::invalid_argument("Trace returns to an earlier split");
            split=event[2]; split_position=0; cold=Counters(metadata); warm=Counters(metadata); std::visit([](auto& c) { c.reset(); },cache);
            if(feature_engine) feature_engine->reset();
        }
        ++split_position; ++cold.queries;
        const bool warmed = split_position>warmup;
        if (warmed) {
            if (warm.queries == 0) {
                // Include state at the measurement boundary, before the first access evicts anything.
                warm.peak_resident_payload_bytes = std::visit([](const auto& c) { return c.resident_payload_bytes(); },cache);
                warm.peak_total_cache_bytes = std::visit([](const auto& c) { return c.total_resident_bytes(); },cache)+extra_metadata;
            }
            ++warm.queries;
        }
        std::set<u64> seen;
        double previous_distance=-1;
        u64 previous_partition=0;
        for (u64 rank=1; rank<=nprobes; ++rank) {
            if (!accesses.next(access,6)) throw std::invalid_argument("Missing trace accesses");
            ++rows;
            const auto p=integer(access[1]);
            if (integer(access[0])!=event_id || integer(access[2])!=rank || p>=partitions || !seen.insert(p).second)
                throw std::invalid_argument("Trace event/probe coverage mismatch");
            size_t consumed=0;
            const auto distance=std::stod(access[3],&consumed);
            if (consumed!=access[3].size() || !std::isfinite(distance) || distance<0 ||
                distance<previous_distance || (rank>1 && distance==previous_distance && p<previous_partition))
                throw std::invalid_argument("Trace centroid order invalid");
            previous_distance=distance; previous_partition=p;
            const auto bytes=integer(access[4]), vectors=integer(access[5]);
            if (bytes!=payloads[p] || vectors!=counts[p]) throw std::invalid_argument("Trace payload/count mismatch");
            query_probes[rank-1]={static_cast<std::uint32_t>(p),static_cast<std::uint32_t>(rank),distance};
        }
        std::span<const FeatureRow> feature_rows;
        u64 feature_cpu=0,feature_wall=0;
        if(learned) {
            const auto cs=thread_cpu_ns(); const auto ws=std::chrono::steady_clock::now();
            feature_rows=feature_engine->process_query(query_probes);
            const auto we=std::chrono::steady_clock::now(); const auto ce=thread_cpu_ns();
            feature_cpu=ce-cs; feature_wall=std::chrono::duration_cast<std::chrono::nanoseconds>(we-ws).count();
            cold.cache_decision_cpu_ns+=feature_cpu; cold.cache_decision_wall_ns+=feature_wall;
            if(warmed) { warm.cache_decision_cpu_ns+=feature_cpu; warm.cache_decision_wall_ns+=feature_wall; }
        }
        std::size_t feature_row=0;
        for(const auto& probe:query_probes) {
            const auto p=probe.partition_id;
            const auto bytes=payloads[p],vectors=counts[p];
            const double cost=latency+(static_cast<double>(bytes)/1048576.0/bandwidth)*1000.0;
            bool hit=false;
            u64 victims=0, decision_ns=0, decision_cpu_ns=0;
            double probability=0;
            if (bytes) {
                const auto cpu_start=thread_cpu_ns();
                const auto start=std::chrono::steady_clock::now();
                if(learned) {
                    if(feature_row>=feature_rows.size() || feature_rows[feature_row].partition_id!=p) throw std::runtime_error("Feature/access order mismatch");
                    const auto& values=feature_rows[feature_row++].values;
                    probability=trees?tree_model->probability(values):model->probability(values);
                }
                const auto result=std::visit([&](auto& c) {
                    if constexpr(std::is_same_v<std::decay_t<decltype(c)>,PredictionCache>)
                        return c.access(p,bytes,probability,cost,split_position);
                    else return c.access(p,bytes);
                },cache);
                const auto end=std::chrono::steady_clock::now();
                const auto cpu_end=thread_cpu_ns();
                decision_cpu_ns=cpu_end-cpu_start;
                decision_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
                hit=result.hit; victims=result.evicted.size();
                if(audit) decisions.push_back({{"query_event_id",event_id},{"partition_id",p},{"split",split},
                    {"probability",probability},{"hit",hit},{"admitted",result.admitted},
                    {"evicted",std::vector<std::uint32_t>(result.evicted.begin(),result.evicted.end())},
                    {"resident_payload_bytes",std::visit([](const auto& c){return c.resident_payload_bytes();},cache)}});
            }
            const auto resident=std::visit([](const auto& c) { return c.resident_payload_bytes(); },cache);
            const auto total_resident=std::visit([](const auto& c) { return c.total_resident_bytes(); },cache)+extra_metadata;
            cold.record(bytes,vectors,hit,victims,resident,total_resident,decision_ns,decision_cpu_ns,cost);
            if (warmed) warm.record(bytes,vectors,hit,victims,resident,total_resident,decision_ns,decision_cpu_ns,cost);
        }
    }
    if (!has_event || accesses.next(access,6) || rows!=expected_rows)
        throw std::invalid_argument("Trace row coverage mismatch");
    splits[split]={{"cold",cold.output()},{"warm",warm.output()}};
    if (trace.at("settings").contains("split_events")) {
        const auto& expected=trace.at("settings").at("split_events");
        if (!expected.is_array() || expected.size()!=2) throw std::invalid_argument("Split event counts invalid");
        for (size_t i=0; i<2; ++i) {
            const std::string name=i==0 ? "train" : "validation";
            const u64 observed=splits.contains(name) ? splits[name]["cold"]["queries"].get<u64>() : 0;
            if (observed!=unsigned_setting(expected[i])) throw std::invalid_argument("Split event count mismatch");
        }
    }
    json result={{"status","complete"},{"metric_definitions_version","h1_metrics_v2"},
        {"dimensions",shape[1]},
        {"cost_model",{{"request_latency_ms",latency},{"bandwidth_MiB_per_second",bandwidth},
            {"request_unit","one_nonempty_partition_miss"},{"scope","hypothetical_serial_fetch"}}},
        {"timing",{{"cpu_clock","CLOCK_THREAD_CPUTIME_ID"},{"wall_clock","std::chrono::steady_clock"},
            {"scope","nonempty_policy_access_including_variant_dispatch"},
            {"timer_overhead","raw_uncorrected"},{"cpu_timer_includes_wall_clock_reads",true},
            {"calibration_samples",TimingCalibration::samples},
            {"empty_bracket_median_cpu_ns",calibration.cpu_ns},
            {"empty_bracket_median_wall_ns",calibration.wall_ns},
            {"exclusions",json::array({"artifact_loading_and_validation","csv_parsing","metric_aggregation",
                "policy_construction_and_split_reset","probe_selection","physical_vector_search","storage_io"})}}},
        {"scope",total_memory ? "total_memory_"+policy+"_replay" : "payload_budget_diagnostic_not_total_memory_comparison"},
        {"policy",policy},{"metadata_accounted",total_memory},{budget_key,budget},
        {"accounting_convention","allocated_cpp_storage_excludes_allocator_internals"},
        {"policy_metadata_bytes",metadata},{"payload_capacity_bytes",std::visit([](const auto& c) { return c.payload_capacity_bytes(); },cache)},
        {"warmup_query_events",warmup},{"index_id",index.at("artifact_id")},{"trace_id",trace.at("artifact_id")},
        {"config_sha256",sha256(config_bytes)},{"splits",splits}};
    if (tinylfu) {
        result["sketch_width"]=sketch_width;
        result["sample_multiplier"]=sample_multiplier;
        result["sample_size"]=sample_size;
        result["mean_partition_payload_bytes_ceil"]=mean_payload_ceil;
        result["estimator_version"]="cms4_u8_sat15_periodic_halving_v1";
    }
    if (gds) {
        result["priority_version"]="gds_cost_per_byte_v1";
        result["tie_break"]="partition_id_ascending";
    }
    if(learned) {
        result["feature_config_sha256"]=feature_hash; result["model_sha256"]=model_hash;
        result["feature_metadata_bytes"]=feature_engine->metadata_bytes();
        result["model_metadata_bytes"]=model_metadata;
        result["model_family"]=model_family;
        result["extra_policy_metadata_bytes"]=extra_metadata;
        result["aging_half_life_queries"]=config.at("aging_half_life_queries");
        result["timing"]["scope"]="query_feature_generation_and_history_update_plus_nonempty_model_inference_and_cache_access";
        result["priority_version"]="predicted_fetch_savings_per_byte_exponential_aging_v1";
    }
    if(audit) result["decisions"]=std::move(decisions);
    return result;
}
