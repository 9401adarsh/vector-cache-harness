#include "vector_cache_harness/model.hpp"
#include "vector_cache_harness/features.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace vector_cache_harness;
void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
int main() {
    FeatureConfig cfg;
    cfg.profile_query_events=20;cfg.windows={1,2,3};cfg.activity_window=5;
    cfg.previous_accesses=2;cfg.partner_capacity=2;cfg.spatial_neighbors=2;
    const std::vector<std::uint64_t> sizes={24,36,0,48};
    const std::vector<float> centers={0,1,2,3};
    FeatureEngine full(sizes,centers,1,cfg), history(sizes,centers,1,cfg,true);
    FeatureEngine geometry(sizes,centers,1,cfg,false,DistanceMetric::SquaredL2,true);
    check(history.metadata_bytes()<geometry.metadata_bytes() && geometry.metadata_bytes()<full.metadata_bytes(),
          "Geometry must reserve rank/distance history but omit coaccess/spatial state");
    const auto geometry_reserved=geometry.metadata_bytes();
    check(history.metadata_bytes()<full.metadata_bytes(),"History mode must reserve less storage");
    const auto reserved=history.metadata_bytes();
    for(int round=0;round<2;++round) {
        for(int q=0;q<12;++q) {
            std::vector<Probe> probes={{std::uint32_t(q%2),1,0},{2,2,1},{3,3,2}};
            const auto a=full.process_query(probes), b=history.process_query(probes), c=geometry.process_query(probes);
            check(a.size()==b.size(),"History mode must preserve nonempty membership");
            for(std::size_t r=0;r<a.size();++r) {
                check(a[r].partition_id==b[r].partition_id,"History mode row order differs");
                for(std::size_t f=0;f<8;++f) check(a[r].values[f]==b[r].values[f],"History-only value differs");
                for(std::size_t f=8;f<15;++f) check(b[r].values[f]==0,"Unused features must be zero");
                check(a[r].partition_id==c[r].partition_id,"Geometry row order differs");
                for(std::size_t f=0;f<12;++f) check(a[r].values[f]==c[r].values[f],"Geometry prefix differs");
                for(std::size_t f=12;f<15;++f) check(c[r].values[f]==0,"Excluded activity features must be zero");
            }
            check(history.metadata_bytes()==reserved,"History storage grows during access");
            check(geometry.metadata_bytes()==geometry_reserved,"Geometry storage grows during access");
        }
        full.reset();history.reset();geometry.reset();
    }
    const std::vector<std::string> names={"unseen","log_recency","log_prior_count","log_count_short","log_count_medium","log_count_long","log_payload_bytes","log_canonical_fetch_ms","probe_rank","mean_previous_rank","relative_centroid_distance","mean_previous_distance","coaccess_mean","coaccess_max","spatial_activity"};
    const auto temporary=fs::temp_directory_path()/("h1-model-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(temporary);
    for(const std::size_t count:{8,12,15}) {
        std::vector<double> means(count,1),scales(count,2),weights(count,0);
        weights[0]=2;weights[count-1]=-1;
        json value={{"schema_version",1},{"feature_schema","h1_features_v1"},
            {"feature_names",std::vector<std::string>(names.begin(),names.begin()+count)},
            {"transforms",std::vector<std::string>(count,"already_applied")},
            {"means",means},{"scales",scales},{"weights",weights},{"intercept",0.5},
            {"training_provenance",{{"index_id","index"},{"feature_config_sha256","config"}}}};
        const auto path=temporary/("model-"+std::to_string(count)+".json");
        {std::ofstream file(path);file<<value.dump();}
        LogisticModel model(path,"index","config");
        check(model.feature_count()==count,"Wrong feature count");
        check(model.metadata_bytes()==sizeof(model),"Model metadata excludes object storage");
        std::array<double,15> row;row.fill(1);
        check(std::abs(model.probability(row)-0.6224593312018546)<1e-12,"Ordinary logit differs");
        row[0]=10001;check(model.probability(row)==1,"Positive extreme unstable");
        row[0]=-10001;check(model.probability(row)==0,"Negative extreme unstable");
        row[0]=3;row[count-1]=5;
        check(std::abs(model.probability(row)-0.6224593312018546)<1e-12,"Scaling or weights differ");
    }
    fs::remove_all(temporary);
    std::cout<<"Model and history-only feature working slice passed\n";
}
