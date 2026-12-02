#include "vector_cache_harness/features.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <set>

namespace {
using u64=std::uint64_t;
constexpr auto none=std::numeric_limits<std::uint32_t>::max();
const std::array<const char*,15> names={"unseen","log_recency","log_prior_count","log_count_short","log_count_medium","log_count_long","log_payload_bytes","log_canonical_fetch_ms","probe_rank","mean_previous_rank","relative_centroid_distance","mean_previous_distance","coaccess_mean","coaccess_max","spatial_activity"};
std::size_t product(std::size_t a,std::size_t b) {
    if(b && a>std::numeric_limits<std::size_t>::max()/b) throw std::overflow_error("Feature allocation overflow");
    return a*b;
}
u64 cpu_ns() {
    timespec t{};
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) throw std::runtime_error("Feature CPU clock failed");
    return u64(t.tv_sec)*1000000000ULL+u64(t.tv_nsec);
}
u64 integer(const std::string& value) {
    u64 result=0;
    auto [end,error]=std::from_chars(value.data(),value.data()+value.size(),result);
    if(error!=std::errc{} || end!=value.data()+value.size() || value.empty()) throw std::invalid_argument("Invalid CSV integer");
    return result;
}
u64 setting(const json& value) {
    if(!value.is_number_unsigned()) throw std::invalid_argument("Feature setting must be unsigned integer");
    return value.get<u64>();
}
class Csv {
    std::ifstream input_;
public:
    Csv(const fs::path& path,const std::string& header):input_(path) {
        std::string line;
        if(!std::getline(input_,line)) throw std::invalid_argument("Cannot read feature source CSV");
        if(!line.empty() && line.back()=='\r') line.pop_back();
        if(line!=header) throw std::invalid_argument("CSV header mismatch");
    }
    bool next(std::vector<std::string>& fields,std::size_t columns) {
        std::string line;
        if(!std::getline(input_,line)) {
            if(!input_.eof()) throw std::runtime_error("CSV read failure");
            return false;
        }
        if(!line.empty() && line.back()=='\r') line.pop_back();
        fields.clear();
        std::size_t begin=0;
        while(true) {
            const auto end=line.find(',',begin);
            fields.push_back(line.substr(begin,end==std::string::npos?end:end-begin));
            if(end==std::string::npos) break;
            begin=end+1;
        }
        if(fields.size()!=columns) throw std::invalid_argument("CSV column count mismatch");
        return true;
    }
};
}

namespace vector_cache_harness {
FeatureEngine::FeatureEngine(std::vector<u64> payloads,const std::vector<float>& centroids,
                             std::size_t dimensions,FeatureConfig config,bool history_only,DistanceMetric metric,bool geometry_only)
    :config_(config),history_only_(history_only),geometry_only_(geometry_only),partitions_(payloads.size()),history_length_(0),payloads_(std::move(payloads)) {
    if(!partitions_ || partitions_>=none || !dimensions || centroids.size()!=product(partitions_,dimensions))
        throw std::invalid_argument("Invalid feature index shape");
    if(!config_.profile_query_events || config_.profile_query_events==std::numeric_limits<u64>::max() ||
       !config_.previous_accesses || !config_.partner_capacity || !config_.spatial_neighbors ||
       !std::isfinite(config_.epsilon) || config_.epsilon<=0 || !config_.activity_window)
        throw std::invalid_argument("Invalid feature configuration");
    if(!std::is_sorted(config_.windows.begin(),config_.windows.end()) || !config_.windows.front())
        throw std::invalid_argument("Feature windows must be positive and ordered");
    history_length_=(history_only_ || geometry_only_)?config_.windows.back():std::max(config_.windows.back(),config_.activity_window);
    if(history_length_>1000) throw std::invalid_argument("Feature query history is bounded to 1000 queries");
    total_.resize(partitions_); last_.resize(partitions_); counts_.resize(product(partitions_,(history_only_ || geometry_only_)?3:4));
    history_.resize(product(partitions_,history_length_)); current_.resize(partitions_);
    output_.resize(partitions_);
    if(!history_only_) {
    ranks_.resize(product(partitions_,config_.previous_accesses)); gaps_.resize(ranks_.size());
    }
    if(!history_only_ && !geometry_only_) {
    partners_.resize(product(partitions_,config_.partner_capacity));
    if(config_.partner_capacity>std::numeric_limits<std::size_t>::max()-partitions_) throw std::overflow_error("Partner scratch overflow");
    partner_scratch_.resize(config_.partner_capacity+partitions_);
    neighbors_.resize(product(partitions_,config_.spatial_neighbors),none);
    for(float coordinate:centroids) if(!std::isfinite(coordinate)) throw std::invalid_argument("Nonfinite centroid");
    std::vector<std::uint8_t> eligible(partitions_,1);
    if(metric==DistanceMetric::Cosine) for(std::size_t p=0;p<partitions_;++p)
        eligible[p]=validate_unit_vector(std::span<const float>(centroids.data()+p*dimensions,dimensions),true);
    std::vector<std::pair<double,std::uint32_t>> distances;
    distances.reserve(partitions_);
    for(std::size_t p=0;p<partitions_;++p) {
        if(!payloads_[p] || !eligible[p]) continue;
        distances.clear();
        for(std::size_t j=0;j<partitions_;++j) {
            if(j==p || !payloads_[j] || !eligible[j]) continue;
            double distance=0;
            if(metric==DistanceMetric::Cosine) distance=ordered_cosine_distance(
                std::span<const float>(centroids.data()+p*dimensions,dimensions),
                std::span<const float>(centroids.data()+j*dimensions,dimensions));
            else for(std::size_t d=0;d<dimensions;++d) {
                const auto delta=double(centroids[p*dimensions+d])-double(centroids[j*dimensions+d]);
                distance+=delta*delta;
            }
            if(!std::isfinite(distance)) throw std::overflow_error("Spatial centroid distance overflow");
            distances.emplace_back(distance,static_cast<std::uint32_t>(j));
        }
        std::sort(distances.begin(),distances.end());
        for(std::size_t j=0;j<std::min(config_.spatial_neighbors,distances.size());++j)
            neighbors_[p*config_.spatial_neighbors+j]=distances[j].second;
    }
    }
    reset();
}
void FeatureEngine::reset() {
    completed_=0;
    std::fill(total_.begin(),total_.end(),0); std::fill(last_.begin(),last_.end(),0);
    std::fill(counts_.begin(),counts_.end(),0); std::fill(history_.begin(),history_.end(),0);
    std::fill(current_.begin(),current_.end(),0); std::fill(ranks_.begin(),ranks_.end(),0);
    std::fill(gaps_.begin(),gaps_.end(),0); std::fill(partners_.begin(),partners_.end(),Partner{none,0});
}
double FeatureEngine::activity(std::uint32_t id) const {
    return completed_ ? double(counts_[3*partitions_+id])/std::min<u64>(completed_,config_.activity_window):0;
}
std::span<const FeatureRow> FeatureEngine::process_query(std::span<const Probe> probes) {
    if(probes.empty() || probes.size()>partitions_ || completed_>=config_.profile_query_events)
        throw std::invalid_argument("Invalid query count/probe count for feature profile");
    std::fill(current_.begin(),current_.end(),0);
    double previous=-1;
    std::uint32_t previous_id=0;
    for(std::size_t i=0;i<probes.size();++i) {
        const auto& probe=probes[i];
        if(probe.partition_id>=partitions_ || probe.rank!=i+1 || current_[probe.partition_id] ||
           !std::isfinite(probe.distance) || probe.distance<0 || probe.distance<previous ||
           (i && probe.distance==previous && probe.partition_id<previous_id))
            throw std::invalid_argument("Invalid ordered feature probes");
        current_[probe.partition_id]=1;
        previous=probe.distance; previous_id=probe.partition_id;
    }
    const auto position=completed_+1;
    const auto range=std::max(probes.back().distance-probes.front().distance,config_.epsilon);
    std::size_t emitted=0;
    for(const auto& probe:probes) {
        const auto p=probe.partition_id;
        if(!payloads_[p]) { current_[p]=0; continue; }
        auto& row=output_[emitted++]; row.partition_id=p;
        auto& f=row.values;
        f.fill(0);
        const auto seen=total_[p]!=0;
        f[0]=!seen; f[1]=std::log1p(double(seen?position-last_[p]:config_.profile_query_events+1));
        f[2]=std::log1p(double(total_[p]));
        for(std::size_t w=0;w<3;++w) f[3+w]=std::log1p(double(counts_[w*partitions_+p]));
        f[6]=std::log1p(double(payloads_[p]));
        f[7]=std::log1p(1+(double(payloads_[p])/1048576.0/100)*1000);
        if(history_only_) continue;
        f[8]=double(probe.rank-1)/std::max<std::size_t>(probes.size()-1,1);
        f[10]=(probe.distance-probes.front().distance)/range;
        f[9]=f[11]=0;
        const auto available=std::min<u64>(total_[p],config_.previous_accesses);
        for(std::size_t h=0;h<available;++h) {
            f[9]+=ranks_[p*config_.previous_accesses+h]; f[11]+=gaps_[p*config_.previous_accesses+h];
        }
        if(available) { f[9]/=available; f[11]/=available; }
        if(geometry_only_) continue;
        f[12]=f[13]=0;
        std::size_t partner_count=0;
        for(std::size_t j=0;j<config_.partner_capacity;++j) {
            const auto partner=partners_[p*config_.partner_capacity+j].id;
            if(partner==none) continue;
            const auto rate=activity(partner);
            f[12]+=rate; f[13]=std::max(f[13],rate); ++partner_count;
        }
        if(partner_count) f[12]/=partner_count;
        f[14]=0; std::size_t neighbor_count=0;
        for(std::size_t j=0;j<config_.spatial_neighbors;++j) {
            const auto neighbor=neighbors_[p*config_.spatial_neighbors+j];
            if(neighbor!=none) { f[14]+=activity(neighbor); ++neighbor_count; }
        }
        if(neighbor_count) f[14]/=neighbor_count;
    }
    // Every feature is frozen. Now update partners, own-access summaries, and query windows.
    for(std::size_t r=0;r<emitted;++r) {
        const auto p=output_[r].partition_id;
        if(!history_only_) {
        const auto slot=p*config_.previous_accesses+total_[p]%config_.previous_accesses;
        ranks_[slot]=output_[r].values[8]; gaps_[slot]=output_[r].values[10];
        }
        if(!history_only_ && !geometry_only_) {
        std::size_t candidates=0;
        for(std::size_t j=0;j<config_.partner_capacity;++j) {
            auto partner=partners_[p*config_.partner_capacity+j];
            if(partner.id!=none && !current_[partner.id]) partner_scratch_[candidates++]=partner;
        }
        for(std::size_t j=0;j<partitions_;++j)
            if(j!=p && current_[j]) partner_scratch_[candidates++]={static_cast<std::uint32_t>(j),position};
        std::sort(partner_scratch_.begin(),partner_scratch_.begin()+candidates,[](const Partner& a,const Partner& b) {
            return a.last!=b.last?a.last>b.last:a.id>b.id;
        });
        for(std::size_t j=0;j<config_.partner_capacity;++j)
            partners_[p*config_.partner_capacity+j]=j<candidates?partner_scratch_[j]:Partner{none,0};
        }
        ++total_[p]; last_[p]=position;
    }
    for(std::size_t w=0;w<((history_only_ || geometry_only_)?3:4);++w) {
        const auto window=w<3?config_.windows[w]:config_.activity_window;
        for(std::size_t p=0;p<partitions_;++p) {
            auto& count=counts_[w*partitions_+p];
            if(completed_>=window) count-=history_[((completed_-window)%history_length_)*partitions_+p];
            count+=current_[p];
        }
    }
    std::copy(current_.begin(),current_.end(),history_.begin()+(completed_%history_length_)*partitions_);
    ++completed_;
    return {output_.data(),emitted};
}
u64 FeatureEngine::metadata_bytes() const {
    // Every reserved vector slot counts; allocator headers excluded, matching cache policies.
    return sizeof(*this)+(payloads_.capacity()+total_.capacity()+last_.capacity())*sizeof(u64)+
        (counts_.capacity()+neighbors_.capacity())*sizeof(std::uint32_t)+
        (history_.capacity()+current_.capacity())*sizeof(std::uint8_t)+
        (ranks_.capacity()+gaps_.capacity())*sizeof(double)+
        (partners_.capacity()+partner_scratch_.capacity())*sizeof(Partner)+output_.capacity()*sizeof(FeatureRow);
}
}

json export_features(const fs::path& config_path,const fs::path& index_path,
                     const fs::path& trace_path,const fs::path& output_dir) {
    using namespace vector_cache_harness;
    const auto config_bytes=read_bytes(config_path);
    const auto config=json::parse(config_bytes);
    FeatureConfig cfg;
    cfg.profile_query_events=setting(config.at("profile_query_events"));
    if(config.at("windows").size()!=3) throw std::invalid_argument("Expected three history windows");
    for(std::size_t w=0;w<3;++w) cfg.windows[w]=setting(config.at("windows").at(w));
    cfg.activity_window=setting(config.at("activity_window")); cfg.previous_accesses=setting(config.at("previous_accesses"));
    cfg.partner_capacity=setting(config.at("partner_capacity")); cfg.spatial_neighbors=setting(config.at("spatial_neighbors"));
    cfg.epsilon=config.at("epsilon").get<double>();
    const auto index=manifest(index_path),trace=manifest(trace_path);
    const auto prepared_path=index_path.parent_path()/index.at("settings").at("prepared_manifest").get<std::string>();
    const auto prepared=manifest(prepared_path);
    const auto metric_name=index.at("settings").at("metric").get<std::string>();
    const auto metric=vector_cache_harness::parse_distance_metric(metric_name);
    if(index.at("kind")!="index" || prepared.at("kind")!="prepared" ||
       prepared.at("settings").at("metric")!=metric_name || prepared.at("artifact_id")!=index.at("parents").at("prepared") ||
       trace.at("kind")!="h1_workload_trace" || trace.at("parents").at("index")!=index.at("artifact_id") ||
       trace.at("parents").at("prepared")!=prepared.at("artifact_id") || trace.at("settings").at("metric")!=metric_name)
        throw std::invalid_argument("Feature artifact identity/metric mismatch");
    const auto shape=prepared.at("files").at("database").at("shape").get<std::vector<u64>>();
    if(shape.size()!=2 || !shape[1] || shape[1]>(std::numeric_limits<u64>::max()-8)/4) throw std::invalid_argument("Invalid database shape");
    const auto partitions=setting(index.at("settings").at("partitions"));
    if(!partitions || partitions>=none) throw std::invalid_argument("Invalid feature partition count");
    const auto offsets=array<u64>(index_path.parent_path(),index.at("files").at("offsets"),"<u8");
    if(offsets.size()!=partitions+1 || offsets.front()!=0 || offsets.back()!=shape[0] || !std::is_sorted(offsets.begin(),offsets.end()))
        throw std::invalid_argument("Invalid feature index offsets");
    const auto centers=array<float>(index_path.parent_path(),index.at("files").at("centroids"),"<f4");
    std::vector<u64> payloads(partitions),counts(partitions);
    for(std::size_t p=0;p<partitions;++p) {
        counts[p]=offsets[p+1]-offsets[p];
        if(counts[p]>std::numeric_limits<u64>::max()/(4*shape[1]+8)) throw std::overflow_error("Partition payload overflow");
        payloads[p]=counts[p]*(4*shape[1]+8);
    }
    FeatureEngine engine(payloads,centers,shape[1],cfg,false,metric);
    const auto nprobes=setting(trace.at("settings").at("nprobes"));
    if(!nprobes || nprobes>partitions) throw std::invalid_argument("Invalid trace probe count");
    Csv events(trace_path.parent_path()/trace.at("files").at("events").at("path").get<std::string>(),"query_event_id,query_vector_id,split");
    Csv accesses(trace_path.parent_path()/trace.at("files").at("accesses").at("path").get<std::string>(),"query_event_id,partition_id,probe_rank,centroid_distance,payload_bytes,vector_count");
    if(fs::exists(output_dir) || !fs::create_directories(output_dir)) throw std::invalid_argument("Feature output must be a new directory");
    std::ofstream csv(output_dir/"features.csv");
    csv << "query_event_id,partition_id,split,split_query_index";
    for(const auto name:names) csv << ',' << name;
    csv << '\n' << std::setprecision(17);
    std::vector<Probe> probes(nprobes);
    std::vector<std::string> event,access;
    std::string split;
    std::set<std::string> visited;
    u64 previous_event=0,input_rows=0,output_rows=0,feature_cpu=0;
    bool have_event=false;
    std::array<u64,2> split_events{};
    while(events.next(event,3)) {
        const auto event_id=integer(event[0]); (void)integer(event[1]);
        if(have_event && event_id<=previous_event) throw std::invalid_argument("Feature events must increase");
        if(event[2]!="train" && event[2]!="validation") throw std::invalid_argument("Pilot features require train/validation only");
        previous_event=event_id; have_event=true;
        if(event[2]!=split) {
            if(!visited.insert(event[2]).second) throw std::invalid_argument("Feature trace returns to prior split");
            split=event[2]; engine.reset();
        }
        ++split_events[split=="train"?0:1];
        for(std::size_t r=0;r<nprobes;++r) {
            if(!accesses.next(access,6)) throw std::invalid_argument("Missing trace access");
            const auto p=integer(access[1]);
            if(integer(access[0])!=event_id || p>=partitions || integer(access[2])!=r+1 || integer(access[4])!=payloads[p] || integer(access[5])!=counts[p])
                throw std::invalid_argument("Feature access coverage/count mismatch");
            std::size_t consumed=0;
            const auto distance=std::stod(access[3],&consumed);
            if(consumed!=access[3].size()) throw std::invalid_argument("Invalid feature distance");
            probes[r]={static_cast<std::uint32_t>(p),static_cast<std::uint32_t>(r+1),distance}; ++input_rows;
        }
        const auto started=cpu_ns();
        const auto rows=engine.process_query(probes);
        feature_cpu+=cpu_ns()-started;
        for(const auto& row:rows) {
            csv << event_id << ',' << row.partition_id << ',' << split << ',' << engine.query_position();
            for(double value:row.values) csv << ',' << value;
            csv << '\n'; ++output_rows;
        }
    }
    if(!have_event || accesses.next(access,6) || input_rows!=setting(trace.at("settings").at("row_count"))) throw std::invalid_argument("Feature trace row count mismatch");
    if(trace.at("settings").contains("split_events")) {
        const auto& expected=trace.at("settings").at("split_events");
        if(expected.size()!=2 || setting(expected[0])!=split_events[0] || setting(expected[1])!=split_events[1]) throw std::invalid_argument("Feature split coverage mismatch");
    }
    csv.close(); if(!csv) throw std::runtime_error("Feature CSV write failure");
    json result={{"status","complete"},{"feature_schema","h1_features_v1"},{"feature_names",names},
        {"config_sha256",sha256(config_bytes)},{"index_id",index.at("artifact_id")},{"trace_id",trace.at("artifact_id")},
        {"prepared_id",prepared.at("artifact_id")},{"rows",output_rows},{"feature_cpu_ns",feature_cpu},
        {"metadata_bytes",engine.metadata_bytes()},{"metadata_scope","feature_engine_reserved_storage_excludes_export_io_and_allocator_internals"},
        {"split_events",split_events},{"config",config}};
    std::ofstream summary(output_dir/"features.json"); summary << result.dump(2) << '\n';
    summary.close(); if(!summary) throw std::runtime_error("Feature summary write failure");
    return result;
}
