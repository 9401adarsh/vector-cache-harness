#include "vector_cache_harness/tree_model.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <fstream>
#include <iostream>
#include <stdexcept>

// Count live requested allocation bytes, excluding allocator-private storage by contract.
namespace {
struct alignas(std::max_align_t) AllocationHeader { std::size_t bytes; bool counted; };
bool tracking=false;
std::size_t live_bytes=0,allocation_calls=0;
}
void* operator new(std::size_t size) {
    if(size>std::numeric_limits<std::size_t>::max()-sizeof(AllocationHeader)) throw std::bad_alloc();
    auto* header=static_cast<AllocationHeader*>(std::malloc(sizeof(AllocationHeader)+size));
    if(!header) throw std::bad_alloc();
    header->bytes=size;header->counted=tracking;
    if(tracking) { live_bytes+=size;++allocation_calls; }
    return header+1;
}
void operator delete(void* value) noexcept {
    if(!value) return;
    auto* header=static_cast<AllocationHeader*>(value)-1;
    if(header->counted) live_bytes-=header->bytes;
    std::free(header);
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void* value) noexcept { ::operator delete(value); }
void operator delete(void* value,std::size_t) noexcept { ::operator delete(value); }
void operator delete[](void* value,std::size_t) noexcept { ::operator delete(value); }

using namespace vector_cache_harness;
void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
json leaf(double value) { return {{"value",value},{"feature_idx",0},{"num_threshold",0.0},{"left",0},{"right",0},{"is_leaf",true}}; }
json branch(std::size_t feature,double threshold,std::size_t left,std::size_t right) {
    return {{"value",0.0},{"feature_idx",feature},{"num_threshold",threshold},{"left",left},{"right",right},{"is_leaf",false}};
}
int main() {
    const std::vector<std::string> names={"unseen","log_recency","log_prior_count","log_count_short","log_count_medium","log_count_long","log_payload_bytes","log_canonical_fetch_ms","probe_rank","mean_previous_rank","relative_centroid_distance","mean_previous_distance","coaccess_mean","coaccess_max","spatial_activity"};
    const auto directory=fs::temp_directory_path()/("h1-tree-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(directory);
    const auto path=directory/"model.json";
    const auto write=[&](const json& value) { std::ofstream stream(path);stream<<value.dump(); };
    for(const std::size_t count:{8,15}) {
        json model={{"schema_version",1},{"model_family","hist_gradient_boosting"},{"feature_schema","h1_features_v1"},
            {"feature_names",std::vector<std::string>(names.begin(),names.begin()+count)},
            {"transforms",std::vector<std::string>(count,"already_applied")},{"baseline_logit",0.25},
            {"training_provenance",{{"index_id","index"},{"feature_config_sha256","config"}}},
            {"trees",json::array({{{"nodes",json::array({branch(count-1,1.5,1,2),leaf(-1.0),leaf(2.0)})}},
                                  {{"nodes",json::array({leaf(0.75)})}}})}};
        write(model);
        tracking=true;
        TreeModel tree(path,"index","config");
        tracking=false;
        check(tree.metadata_bytes()==sizeof(tree)+live_bytes,"Metadata must equal actual retained allocations plus object");
        check(tree.feature_count()==count,"Wrong feature count");
        check(tree.metadata_bytes()>sizeof(tree),"Flat tree arrays must be charged");
        const auto metadata=tree.metadata_bytes();
        std::array<double,15> x{};x[count-1]=1.5;
        check(tree.probability(x)==0.5,"Equality must branch left and sum baseline plus both trees");
        x[count-1]=std::nextafter(1.5,2.0);
        check(std::abs(tree.probability(x)-0.9525741268224334)<1e-15,"Nextafter threshold must branch right");
        x[count-1]=std::nextafter(1.5,0.0);
        check(tree.probability(x)==0.5,"Below threshold must branch left");
        const auto calls=allocation_calls;
        tracking=true;
        for(int i=0;i<100;++i) tree.probability(x);
        tracking=false;
        check(allocation_calls==calls,"Tree inference allocates storage");
        check(tree.metadata_bytes()==metadata,"Inference must not grow model storage");
        auto extreme=model;extreme["baseline_logit"]=-10000.0;write(extreme);
        check(TreeModel(path,"index","config").probability(x)==0,"Negative extreme must be stable");
        extreme["baseline_logit"]=10000.0;write(extreme);
        check(TreeModel(path,"index","config").probability(x)==1,"Positive extreme must be stable");
        // Invalid topology must not become a silent alternative model or infinite traversal.
        const auto rejects=[&](json invalid) {
            write(invalid);
            try { TreeModel rejected(path,"index","config"); }
            catch(const std::invalid_argument&) { return true; }
            return false;
        };
        auto cycle=model;cycle["trees"][0]["nodes"][0]["left"]=0;
        check(rejects(cycle),"Cycle must be rejected");
        auto unreachable=model;unreachable["trees"][0]["nodes"].push_back(leaf(9));
        check(rejects(unreachable),"Unreachable node must be rejected");
        auto outside=model;outside["trees"][0]["nodes"][0]["right"]=3;
        check(rejects(outside),"Child outside tree must be rejected");
        auto bad_feature=model;bad_feature["trees"][0]["nodes"][0]["feature_idx"]=count;
        check(rejects(bad_feature),"Unknown split feature must be rejected");
        auto categorical=model;categorical["trees"][0]["nodes"][0]["is_categorical"]=true;
        check(rejects(categorical),"Categorical branch must not be treated as numeric");
    }
    fs::remove_all(directory);
    std::cout<<"Tree model working slice passed\n";
}
