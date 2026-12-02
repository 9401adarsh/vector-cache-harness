#include "vector_cache_harness/artifact_io.hpp"
#include "vector_cache_harness/replay.hpp"
#include "vector_cache_harness/features.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
json inspect(const fs::path& path) {
    auto m=manifest(path);
    const auto metric=vector_cache_harness::parse_distance_metric(m.at("settings").at("metric").get<std::string>());
    if(m.at("kind")!="index") throw std::invalid_argument("Unsupported index");
    auto prepared_path=path.parent_path()/m.at("settings").at("prepared_manifest").get<std::string>();
    auto p=manifest(prepared_path);
    if(p.at("settings").at("metric")!=m.at("settings").at("metric") || p.at("artifact_id")!=m.at("parents").at("prepared")) throw std::invalid_argument("Prepared parent mismatch");
    const auto& f=p.at("files"); const auto& g=m.at("files");
    const auto shape=f.at("database").at("shape").get<std::vector<size_t>>();
    if(shape.size()!=2 || shape[1]==0) throw std::invalid_argument("Database shape invalid");
    size_t n=shape[0],d=shape[1],np=m.at("settings").at("partitions").get<size_t>();
    if(g.at("centroids").at("shape")!=json::array({np,d})) throw std::invalid_argument("Centroid shape mismatch");
    auto x=array<float>(prepared_path.parent_path(),f.at("database"),"<f4");
    auto ids=array<uint64_t>(prepared_path.parent_path(),f.at("database_ids"),"<u8");
    auto c=array<float>(path.parent_path(),g.at("centroids"),"<f4");
    auto offsets=array<uint64_t>(path.parent_path(),g.at("offsets"),"<u8");
    auto members=array<uint64_t>(path.parent_path(),g.at("members"),"<u8");
    if(ids.size()!=n || members.size()!=n || offsets.size()!=np+1 || offsets.front()!=0 || offsets.back()!=n || !std::is_sorted(offsets.begin(),offsets.end()))
        throw std::invalid_argument("Partition structure invalid");
    auto sorted=members; std::sort(sorted.begin(),sorted.end());
    for(size_t i=0;i<n;++i) if(sorted[i]!=i) throw std::invalid_argument("Membership is not a permutation");
    auto sorted_ids=ids; std::sort(sorted_ids.begin(),sorted_ids.end());
    if(std::adjacent_find(sorted_ids.begin(),sorted_ids.end())!=sorted_ids.end()) throw std::invalid_argument("Duplicate row IDs");
    for(float v:x) if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite database");
    for(float v:c) if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite centroid");
    if(metric==vector_cache_harness::DistanceMetric::Cosine) {
        for(size_t row=0;row<n;++row) vector_cache_harness::validate_unit_vector(std::span<const float>(x.data()+row*d,d));
        for(size_t row=0;row<np;++row) vector_cache_harness::validate_unit_vector(std::span<const float>(c.data()+row*d,d),true);
    }
    json result={{"rows",n},{"dimensions",d},{"row_ids",ids},{"database",json::array()},
                 {"centroids",json::array()},{"members",json::array()},{"payload_bytes",json::array()}};
    for(size_t i=0;i<n;++i) result["database"].push_back(std::vector<float>(x.begin()+i*d,x.begin()+(i+1)*d));
    for(size_t i=0;i<np;++i) {
        result["centroids"].push_back(std::vector<float>(c.begin()+i*d,c.begin()+(i+1)*d));
        result["members"].push_back(std::vector<uint64_t>(members.begin()+offsets[i],members.begin()+offsets[i+1]));
        result["payload_bytes"].push_back((offsets[i+1]-offsets[i])*(4*d+8));
    }
    return result;
}
int main(int argc,char** argv) {
    try {
        if(argc==4 && std::string(argv[1])=="inspect-index" && std::string(argv[2])=="--index") {
            std::cout << inspect(argv[3]).dump() << '\n';
            return 0;
        }
        if(argc!=10 || (std::string(argv[1])!="replay" && std::string(argv[1])!="export-features"))
            throw std::invalid_argument("Usage: harness-runtime replay --config CONFIG --index MANIFEST --trace MANIFEST --output NEW_DIRECTORY");
        std::map<std::string,fs::path> options;
        for(int i=2;i<argc;i+=2) {
            std::string key=argv[i];
            if(key!="--config" && key!="--index" && key!="--trace" && key!="--output")
                throw std::invalid_argument("Unknown option: "+key);
            if(!options.emplace(key,argv[i+1]).second) throw std::invalid_argument("Duplicate option: "+key);
        }
        const auto output=options.at("--output");
        if(fs::exists(output)) throw std::invalid_argument("Output already exists: "+output.string());
        if(std::string(argv[1])=="export-features") {
            std::cout << export_features(options.at("--config"),options.at("--index"),options.at("--trace"),output).dump() << '\n';
            return 0;
        }
        auto result=replay(options.at("--config"),options.at("--index"),options.at("--trace"));
        fs::create_directories(output);
        std::ofstream metrics(output/"metrics.json");
        metrics << result.dump(2) << '\n';
        metrics.close();
        if(!metrics) throw std::runtime_error("Failed to write metrics");
        fs::copy_file(options.at("--config"),output/"config.json");
        std::cout << (output/"metrics.json").string() << '\n';
        return 0;
    } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 2; }
}
