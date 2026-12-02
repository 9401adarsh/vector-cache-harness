#include "vector_cache_harness/h2_evolving.hpp"
#include "vector_cache_harness/cache/lru.hpp"
#include "vector_cache_harness/cache/tiny_lfu.hpp"
#include "vector_cache_harness/h2_scan.hpp"
#include "vector_cache_harness/h2_selector.hpp"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace vector_cache_harness::h2 {
namespace {
using u64 = std::uint64_t;
using u32 = std::uint32_t;
void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}
u64 cpu() {
    timespec time{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time)) throw std::runtime_error("CPU clock failed");
    return u64(time.tv_sec) * 1000000000ULL + u64(time.tv_nsec);
}
std::vector<u64> ids(const std::vector<Neighbor>& neighbors) {
    std::vector<u64> result;
    result.reserve(neighbors.size());
    for (const auto& neighbor : neighbors) result.push_back(neighbor.id);
    return result;
}
struct Run {
    std::string id, policy, strategy_name;
    SelectConfig selector_config{};
    std::unique_ptr<cache::LruCache> lru;
    std::unique_ptr<cache::TinyLfuCache> tiny;
    u64 metadata = 0, peak = 0, sample_size = 0;
    u32 sketch_width = 0;
    json queries = json::array();
    bool contains(u32 p) const { return lru ? lru->contains(p) : tiny->contains(p); }
    u64 resident_bytes() const { return lru ? lru->resident_payload_bytes() : tiny->resident_payload_bytes(); }
    u64 capacity() const { return lru ? lru->payload_capacity_bytes() : tiny->payload_capacity_bytes(); }
    cache::AccessResult access(u32 p, u64 bytes) { return lru ? lru->access(p, bytes) : tiny->access(p, bytes); }
};
// These copied decisions are offline evaluation orchestration. The online
// selector itself returns a borrowed, already charged workspace span.
struct Decision {
    std::vector<u32> selected, before;
    u64 payload_before = 0, selector_cpu = 0;
};
std::vector<u32> snapshot(const Run& run, std::size_t partitions) {
    std::vector<u32> result;
    for (std::size_t p = 0; p < partitions; ++p)
        if (run.contains(static_cast<u32>(p))) result.push_back(static_cast<u32>(p));
    return result;
}
std::string number(double value) {
    std::ostringstream out;
    out << std::setprecision(15) << value;
    return out.str();
}
}

json run_evolving(const json& config, const EvolvingInput& input, double scan_ns_per_vector) {
    const auto partitions = input.offsets.size() - 1;
    const auto k = config.at("k").get<std::size_t>();
    require(partitions > 0 && partitions <= UINT32_MAX && k == 10, "Invalid evolving shape/top-k");
    require(std::isfinite(scan_ns_per_vector) && scan_ns_per_vector >= 0, "Invalid scan calibration");
    std::vector<u64> counts(partitions), payloads(partitions);
    for (std::size_t p = 0; p < partitions; ++p) {
        counts[p] = input.offsets[p + 1] - input.offsets[p];
        payloads[p] = counts[p] * (4 * input.dimensions + 8);
    }
    std::unordered_map<u64, std::size_t> query_rows, reference_rows;
    for (std::size_t i = 0; i < input.query_ids.size(); ++i) query_rows.emplace(input.query_ids[i], i);
    for (std::size_t i = 0; i < input.reference_query_ids.size(); ++i) reference_rows.emplace(input.reference_query_ids[i], i);
    const auto query_vector = [&](u64 id) {
        return input.queries.subspan(query_rows.at(id) * input.dimensions, input.dimensions);
    };
    const auto validation_count = static_cast<std::size_t>(std::count_if(input.events.begin(), input.events.end(),
        [](const auto& event) { return event.split == "validation"; }));
    const auto warmup = config.at("warmup_query_events").get<std::size_t>();
    require(validation_count > warmup, "No warmed validation queries");
    const auto checks = config.at("all_partition_checks").get<std::size_t>();
    require(checks > 0 && checks <= validation_count, "Invalid exact-check count");
    std::set<std::size_t> exact_positions;
    for (std::size_t i = 0; i < checks; ++i)
        exact_positions.insert(1 + (checks == 1 ? 0 : i * (validation_count - 1) / (checks - 1)));

    ProbeSelector selector(partitions);
    std::vector<std::uint8_t> resident(partitions);
    std::vector<double> distances(partitions);
    const u64 workspace = selector.metadata_bytes() + sizeof(resident) + resident.capacity() * sizeof(std::uint8_t)
        + sizeof(distances) + distances.capacity() * sizeof(double);
    const auto budget = config.at("total_budget_bytes").get<u64>();
    require(budget >= workspace, "Budget below selector workspace");
    std::vector<Run> runs;
    std::set<std::string> run_ids;
    for (const auto& policy_value : config.at("cache_policies")) {
        const auto policy = policy_value.get<std::string>();
        require(policy == "lru" || policy == "tinylfu_lru", "Unsupported evolving cache policy");
        for (const auto& settings : config.at("selectors")) {
            Run run;
            run.policy = policy;
            run.strategy_name = settings.at("strategy").get<std::string>();
            auto& choice = run.selector_config;
            if (run.strategy_name == "nearest") choice.strategy = Strategy::Nearest;
            else if (run.strategy_name == "geometric") choice.strategy = Strategy::Geometric;
            else if (run.strategy_name == "cost_aware") choice.strategy = Strategy::CostAware;
            else throw std::invalid_argument("Unknown evolving selector");
            choice.probes = settings.at("probes").get<std::size_t>();
            choice.alpha = settings.at("alpha").get<double>();
            choice.lambda = settings.at("lambda").get<double>();
            choice.latency_ms = config.at("request_latency_ms").get<double>();
            choice.bandwidth_mib_s = config.at("bandwidth_MiB_per_second").get<double>();
            choice.scan_ns_per_vector = scan_ns_per_vector;
            require(choice.probes > 0 && choice.probes <= partitions, "Invalid evolving probe count");
            run.id = policy + "/" + run.strategy_name + ":m" + std::to_string(choice.probes)
                + ":a" + number(choice.alpha) + ":l" + number(choice.lambda);
            require(run_ids.insert(run.id).second, "Duplicate evolving run");
            if (policy == "lru") {
                run.lru = std::make_unique<cache::LruCache>(budget - workspace, static_cast<u32>(partitions));
                run.metadata = workspace + run.lru->metadata_bytes();
            } else {
                const auto width = config.at("sketch_width").get<u32>();
                const auto multiplier = config.at("sample_multiplier").get<u64>();
                const auto required = cache::TinyLfuCache::metadata_bytes_for(static_cast<u32>(partitions), width);
                require(budget - workspace >= required, "Budget below TinyLFU metadata");
                const auto capacity = budget - workspace - required;
                const auto total_payload = std::accumulate(payloads.begin(), payloads.end(), u64{0});
                const auto mean_payload_ceil = total_payload / partitions + (total_payload % partitions != 0);
                const auto units = mean_payload_ceil ? std::max<u64>(1, capacity / mean_payload_ceil) : 1;
                require(multiplier > 0 && multiplier <= std::numeric_limits<u64>::max() / units,
                    "Invalid TinyLFU sample size");
                run.sample_size = multiplier * units;
                run.sketch_width = width;
                run.tiny = std::make_unique<cache::TinyLfuCache>(budget - workspace, static_cast<u32>(partitions),
                    width, run.sample_size);
                run.metadata = workspace + run.tiny->metadata_bytes();
            }
            require(run.capacity() + run.metadata == budget, "Evolving metadata accounting mismatch");
            require(run.resident_bytes() == 0, "Evolving run must start empty");
            runs.push_back(std::move(run));
        }
    }
    require(!runs.empty(), "No evolving runs");
    // Every requested lambda-zero control must have an explicit nearest run.
    std::vector<std::pair<std::size_t, std::size_t>> controls;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const auto& control = runs[i];
        if (control.selector_config.strategy != Strategy::CostAware || control.selector_config.lambda != 0) continue;
        auto match = std::find_if(runs.begin(), runs.end(), [&](const auto& candidate) {
            return candidate.policy == control.policy && candidate.selector_config.strategy == Strategy::Nearest
                && candidate.selector_config.probes == control.selector_config.probes;
        });
        require(match != runs.end(), "Lambda-zero control requires matching nearest run");
        controls.emplace_back(i, static_cast<std::size_t>(match - runs.begin()));
    }
    std::vector<u32> all(partitions);
    std::iota(all.begin(), all.end(), u32{0});
    json measurements = json::array();
    u64 physical_cpu = 0, physical_vectors = 0;
    std::size_t position = 0;
    for (const auto& event : input.events) {
        if (event.split != "validation") continue; // Training is calibration-only. Never source-probe replay.
        ++position;
        require(reference_rows.contains(event.qid), "Missing validation ground truth");
        const auto centroid_start = cpu();
        centroid_distances(input.centroids, input.dimensions, query_vector(event.qid), distances, input.metric);
        if(input.metric==DistanceMetric::Cosine) for(std::size_t p=0;p<partitions;++p)
            if(!counts[p]) distances[p]=std::numeric_limits<double>::infinity();
        const auto centroid_cpu = cpu() - centroid_start;
        std::vector<Decision> decisions;
        decisions.reserve(runs.size());
        std::vector<std::uint8_t> needed(partitions);
        for (const auto& run : runs) {
            Decision decision;
            decision.payload_before = run.resident_bytes();
            decision.before = snapshot(run, partitions);
            const auto select_start = cpu();
            for (std::size_t p = 0; p < partitions; ++p) resident[p] = run.contains(static_cast<u32>(p));
            const auto selected = selector.select(distances, payloads, counts, resident, run.selector_config);
            decision.selector_cpu = cpu() - select_start;
            decision.selected.assign(selected.begin(), selected.end());
            for (auto p : selected) needed[p] = 1;
            decisions.push_back(std::move(decision));
        }
        for (const auto& [zero, nearest] : controls) {
            require(decisions[zero].selected == decisions[nearest].selected
                && decisions[zero].before == decisions[nearest].before,
                "Lambda-zero selection/cache trajectory differs from nearest");
        }
        const bool verify_all = exact_positions.contains(position);
        if (verify_all) std::fill(needed.begin(), needed.end(), std::uint8_t{1});
        // Ground truth and actual scan tables are accessed only after every run selected its probes.
        const auto reference_offset = reference_rows.at(event.qid) * k;
        const std::vector<u64> truth(input.reference_neighbors.begin() + reference_offset,
            input.reference_neighbors.begin() + reference_offset + k);
        std::vector<std::vector<Neighbor>> tables(partitions);
        u64 table_vectors = 0;
        const auto scan_start = cpu();
        for (std::size_t p = 0; p < partitions; ++p) {
            if (!needed[p]) continue;
            tables[p] = scan_partition(input.database, input.row_ids,
                input.members.subspan(input.offsets[p], counts[p]), input.dimensions, query_vector(event.qid), k, input.metric);
            table_vectors += counts[p];
        }
        const auto table_cpu = cpu() - scan_start;
        physical_cpu += table_cpu;
        physical_vectors += table_vectors;
        if (verify_all) require(ids(merge_topk(tables, all, k)) == truth,
            "Evolving all-partition scan differs from exact reference");
        measurements.push_back({{"query_event_id", event.id}, {"query_vector_id", event.qid},
            {"split_query_index", position}, {"centroid_cpu_ns", centroid_cpu},
            {"table_build_cpu_ns", table_cpu}, {"table_vector_comparisons", table_vectors},
            {"all_partitions_exact", verify_all ? json(true) : json(nullptr)}});
        for (std::size_t i = 0; i < runs.size(); ++i) {
            auto& run = runs[i];
            const auto& decision = decisions[i];
            const auto merge_start = cpu();
            const auto found = merge_topk(tables, decision.selected, k);
            const auto merge_cpu = cpu() - merge_start;
            const auto returned = ids(found);
            std::size_t matches = 0;
            for (auto id : returned) matches += std::find(truth.begin(), truth.end(), id) != truth.end();
            u64 hits = 0, misses = 0, bytes = 0, vectors = 0, entries = 0, admissions = 0, update_cpu = 0;
            u64 query_peak = run.resident_bytes();
            std::vector<u32> evicted;
            for (auto p : decision.selected) {
                vectors += counts[p];
                entries += tables[p].size();
                if (!payloads[p]) continue;
                // The selected partition's result is complete before cache insertion can evict
                // another partition. Later selected partitions are NOT pinned at arrival.
                const auto update_start = cpu();
                const auto access = run.access(p, payloads[p]);
                update_cpu += cpu() - update_start;
                if (access.hit) ++hits;
                else { ++misses; bytes += payloads[p]; }
                admissions += access.admitted;
                evicted.insert(evicted.end(), access.evicted.begin(), access.evicted.end());
                query_peak = std::max(query_peak, run.resident_bytes());
                run.peak = std::max(run.peak, run.resident_bytes());
                require(run.resident_bytes() <= run.capacity(), "Evolving cache exceeded budget inside query");
            }
            const auto after = snapshot(run, partitions);
            const auto after_bytes = run.resident_bytes();
            double hhi = 0;
            if (after_bytes) for (auto p : after) {
                const double fraction = double(payloads[p]) / double(after_bytes);
                hhi += fraction * fraction;
            }
            run.queries.push_back({{"query_event_id", event.id}, {"query_vector_id", event.qid},
                {"split_query_index", position}, {"warm", position > warmup},
                {"pre_snapshot", decision.before}, {"post_snapshot", after},
                {"payload_before_bytes", decision.payload_before}, {"payload_after_bytes", after_bytes},
                {"selected_partitions", decision.selected}, {"returned_ids", returned},
                {"recall_at_k", double(matches) / double(k)}, {"hits", hits}, {"misses", misses},
                {"fetched_bytes", bytes}, {"vector_comparisons", vectors},
                {"local_topk_entries_merged", entries}, {"admissions", admissions},
                {"evicted_partitions", evicted}, {"peak_resident_payload_bytes", query_peak},
                {"probe_selection_cpu_ns", centroid_cpu + decision.selector_cpu},
                {"selector_only_cpu_ns", decision.selector_cpu}, {"merge_cpu_ns", merge_cpu},
                {"cache_update_cpu_ns", update_cpu},
                {"modeled_fetch_cost_ms", run.selector_config.latency_ms * misses
                    + double(bytes) / 1048576 / run.selector_config.bandwidth_mib_s * 1000},
                {"modeled_scan_cost_ms", double(vectors) * scan_ns_per_vector / 1e6},
                {"residency_hhi", hhi}, {"resident_partitions", after.size()}});
        }
        for (const auto& [zero, nearest] : controls) {
            const auto& a = runs[zero].queries.back();
            const auto& b = runs[nearest].queries.back();
            for (const char* field : {"post_snapshot", "returned_ids", "hits", "misses", "fetched_bytes",
                    "admissions", "evicted_partitions", "payload_after_bytes", "peak_resident_payload_bytes"})
                require(a.at(field) == b.at(field), "Lambda-zero serial cache/result trajectory differs from nearest");
        }
        if (position == 1 || position % 100 == 0 || position == validation_count)
            std::cout << "evolving validation query " << position << "/" << validation_count << '\n';
    }
    require(position == validation_count, "Missing evolving validation queries");
    json outputs = json::array();
    for (auto& run : runs) outputs.push_back({{"run_id", run.id}, {"cache_policy", run.policy},
        {"strategy", run.strategy_name}, {"requested_probes", run.selector_config.probes},
        {"alpha", run.selector_config.alpha}, {"lambda", run.selector_config.lambda},
        {"sample_size", run.sample_size}, {"sketch_width", run.sketch_width},
        {"total_budget_bytes", budget}, {"policy_metadata_bytes", run.metadata},
        {"cache_metadata_bytes", run.metadata - workspace}, {"payload_capacity_bytes", run.capacity()},
        {"peak_resident_payload_bytes", run.peak}, {"queries", std::move(run.queries)}});
    return {{"status", "complete"}, {"mode", "evolving"}, {"final_test_used", false},
        {"scope", "h2_independent_evolving_cache_validation"}, {"validation_queries", validation_count},
        {"warmup_query_events", warmup}, {"selector_workspace_bytes", workspace},
        {"all_partition_checks", exact_positions.size()}, {"lambda_zero_trajectory_checks", controls.size()},
        {"query_measurements", std::move(measurements)}, {"runs", std::move(outputs)},
        {"physical_table_build_cpu_ns", physical_cpu}, {"physical_table_vector_comparisons", physical_vectors},
        {"cache_initial_state", "empty_at_validation_start_training_used_only_for_scan_calibration"},
        {"access_semantics", "centroid_order_serial_unpinned_actual_misses_include_intraquery_eviction"},
        {"accounting_convention", "allocated_cpp_storage_excludes_allocator_internals"},
        {"timing", {{"clock", "CLOCK_THREAD_CPUTIME_ID"}, {"timer_overhead", "raw_uncorrected"},
            {"selector_scope", "centroid_distances_plus_residency_inspection_ranking_and_choice"},
            {"cache_scope", "per_run_serial_selected_access_updates"},
            {"scan_scope", "private_union_result_table_build_measured_separately"},
            {"exclusions", "artifact_loading_validation_json_groundtruth_disk_io"}}}};
}
}
