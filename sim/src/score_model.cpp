#include "vector_cache_harness/artifact_io.hpp"
#include <array>
#include <charconv>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

namespace {
const std::vector<std::string> names={"unseen","log_recency","log_prior_count","log_count_short","log_count_medium","log_count_long","log_payload_bytes","log_canonical_fetch_ms","probe_rank","mean_previous_rank","relative_centroid_distance","mean_previous_distance","coaccess_mean","coaccess_max","spatial_activity"};
const std::vector<std::string> metadata_names={"query_event_id","partition_id","split","split_query_index"};
void require(bool ok,const char* message) { if (!ok) throw std::invalid_argument(message); }
std::vector<std::string> fields(std::string line) {
    if (!line.empty() && line.back()=='\r') line.pop_back();
    std::vector<std::string> out;
    std::size_t begin=0;
    while (true) {
        const auto end=line.find(',',begin);
        out.push_back(line.substr(begin,end==std::string::npos ? end : end-begin));
        if (end==std::string::npos) return out;
        begin=end+1;
    }
}
void integer(const std::string& value) {
    std::uint64_t parsed=0;
    const auto [end,error]=std::from_chars(value.data(),value.data()+value.size(),parsed);
    require(!value.empty() && error==std::errc{} && end==value.data()+value.size(),"Invalid row identity");
}
double number(const std::string& value) {
    std::size_t consumed=0;
    const auto result=std::stod(value,&consumed);
    require(consumed==value.size() && std::isfinite(result),"Nonfinite or invalid feature");
    return result;
}
std::vector<double> parameters(const json& model,const char* key,std::size_t count) {
    auto result=model.at(key).get<std::vector<double>>();
    require(result.size()==count,"Model parameter lengths differ");
    for (const auto value:result) require(std::isfinite(value),"Nonfinite model parameter");
    return result;
}
std::uint64_t cpu_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)!=0) throw std::runtime_error("Thread CPU clock unavailable");
    return std::uint64_t(t.tv_sec)*1000000000ULL+std::uint64_t(t.tv_nsec);
}
struct Row {
    std::array<std::string,4> metadata;
    std::array<double,15> values;
};
}

int main(int argc,char** argv) {
    try {
        require(argc==7,"Usage: harness-score --model MODEL --features FEATURES.csv --output NEWDIR");
        std::map<std::string,fs::path> args;
        for (int i=1;i<argc;i+=2) {
            const std::string key=argv[i];
            require(key=="--model" || key=="--features" || key=="--output","Unknown scorer option");
            require(args.emplace(key,argv[i+1]).second,"Duplicate scorer option");
        }
        require(!fs::exists(args.at("--output")),"Output must be new");
        const auto model_bytes=read_bytes(args.at("--model"));
        const auto feature_bytes=read_bytes(args.at("--features"));
        const auto info_bytes=read_bytes(args.at("--features").parent_path()/"features.json");
        const auto model=json::parse(model_bytes), info=json::parse(info_bytes);
        require(model.at("schema_version")==1 && model.at("feature_schema")=="h1_features_v1","Unsupported model schema");
        require(info.at("status")=="complete" && info.at("feature_schema")=="h1_features_v1","Incomplete or incompatible features");
        require(info.at("feature_names")==json(names),"Unexpected feature schema columns");
        const auto selected=model.at("feature_names").get<std::vector<std::string>>();
        const auto count=selected.size();
        require(count==8 || count==12 || count==15,"Expected history or history-plus-IVF model");
        require(selected==std::vector<std::string>(names.begin(),names.begin()+count),"Model feature order differs from schema");
        const auto transforms=model.at("transforms").get<std::vector<std::string>>();
        require(transforms==std::vector<std::string>(count,"already_applied"),"Feature transforms must already be applied");
        const auto& training=model.at("training_provenance");
        require(training.at("index_id")==info.at("index_id") && training.at("feature_config_sha256")==info.at("config_sha256"),"Model feature/index provenance mismatch");
        const auto means=parameters(model,"means",count), scales=parameters(model,"scales",count), weights=parameters(model,"weights",count);
        for (const auto scale:scales) require(scale>0,"Model scales must be positive");
        const auto intercept=model.at("intercept").get<double>();
        require(std::isfinite(intercept),"Nonfinite intercept");
        std::istringstream input(std::string(feature_bytes.begin(),feature_bytes.end()));
        std::string line;
        require(bool(std::getline(input,line)),"Missing feature header");
        auto header=metadata_names; header.insert(header.end(),names.begin(),names.end());
        require(fields(line)==header,"Unexpected feature CSV header; labels are not accepted");
        std::vector<Row> rows;
        while (std::getline(input,line)) {
            const auto columns=fields(line);
            require(columns.size()==header.size(),"Feature CSV column count differs");
            Row row;
            for (std::size_t i=0;i<4;++i) row.metadata[i]=columns[i];
            integer(columns[0]); integer(columns[1]); integer(columns[3]);
            require(columns[2]=="train" || columns[2]=="validation" || columns[2]=="test","Unknown split");
            for (std::size_t i=0;i<names.size();++i) row.values[i]=number(columns[i+4]);
            rows.push_back(std::move(row));
        }
        require(rows.size()==info.at("rows").get<std::size_t>(),"Feature row count differs");
        const auto binary_sha=sha256(read_bytes(fs::canonical(argv[0])));
        std::vector<double> predictions(rows.size());
        const auto start=cpu_ns();
        for (std::size_t r=0;r<rows.size();++r) {
            double z=intercept;
            for (std::size_t i=0;i<count;++i) z+=weights[i]*((rows[r].values[i]-means[i])/scales[i]);
            if (!std::isfinite(z)) throw std::overflow_error("Nonfinite inference logit");
            if (z>=0) predictions[r]=1.0/(1.0+std::exp(-z));
            else { const auto e=std::exp(z); predictions[r]=e/(1.0+e); }
        }
        const auto elapsed=cpu_ns()-start;
        require(fs::create_directories(args.at("--output")),"Cannot create output directory");
        std::ofstream output(args.at("--output")/"predictions.csv");
        output << "query_event_id,partition_id,split,split_query_index,probability\n" << std::setprecision(17);
        for (std::size_t r=0;r<rows.size();++r) {
            for (const auto& value:rows[r].metadata) output << value << ',';
            output << predictions[r] << '\n';
        }
        output.close();
        if (!output) throw std::runtime_error("Cannot write predictions");
        const json summary={{"status","complete"},{"schema_version",1},{"feature_schema","h1_features_v1"},
            {"scope","standalone_model_inference_not_cache_policy"},{"model_sha256",sha256(model_bytes)},
            {"features_sha256",sha256(feature_bytes)},{"feature_manifest_sha256",sha256(info_bytes)},
            {"index_id",info.at("index_id")},{"trace_id",info.at("trace_id")},{"rows",rows.size()},
            {"binary_sha256",binary_sha},{"inference_cpu_ns",elapsed},
            {"timing",{{"clock","CLOCK_THREAD_CPUTIME_ID"},{"timer_overhead","raw_uncorrected"},
                {"scope","batch_float64_scaling_dot_product_stable_sigmoid"},
                {"excludes","parsing_validation_allocation_hashing_serialization_cache_decisions"}}}};
        std::ofstream result(args.at("--output")/"scores.json");
        result << summary.dump(2) << '\n'; result.close();
        if (!result) throw std::runtime_error("Cannot write score metadata");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; return 2;
    }
}
