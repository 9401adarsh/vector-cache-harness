#include "vector_cache_harness/h2_scan.hpp"
#include "vector_cache_harness/h2_selector.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace vector_cache_harness;
using namespace vector_cache_harness::h2;
namespace {void check(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}}
int main(){
    const std::vector<float> q{1,0};
    const std::vector<float> centers{1,0, 0,1, 0,0, -1,0};
    auto distances=centroid_distances(centers,2,q,DistanceMetric::Cosine);
    check(distances[0]==0 && distances[1]==1 && std::isinf(distances[2]) && distances[3]==2,"Cosine units or zero-center exclusion");
    auto l2=centroid_distances(centers,2,q);
    check(l2[1]==2 && l2[3]==4,"L2 default changed");
    ProbeSelector selector(4);
    const std::vector<std::uint64_t> payload{16,16,0,16},count{1,1,0,1};
    const std::vector<std::uint8_t> resident(4);
    SelectConfig cfg{Strategy::Nearest,3};
    auto chosen=selector.select(distances,payload,count,resident,cfg);
    check(std::vector<std::uint32_t>(chosen.begin(),chosen.end())==std::vector<std::uint32_t>{0,1,3},"Excluded centroid was probed");
    cfg.strategy=Strategy::CostAware;cfg.lambda=1;
    chosen=selector.select(distances,payload,count,resident,cfg);
    check(std::vector<std::uint32_t>(chosen.begin(),chosen.end())==std::vector<std::uint32_t>{0,1,3},"Cost pool retained excluded centroid");
    const std::vector<float> db{0,1, 1,0, 0,-1, 1,0, -1,0};
    const std::vector<std::uint64_t> row_ids{9,8,3,2,1};
    const std::vector<std::uint64_t> first{0,1,4},second{2,3};
    std::vector<std::vector<Neighbor>> tables{scan_partition(db,row_ids,first,2,q,5,DistanceMetric::Cosine),scan_partition(db,row_ids,second,2,q,5,DistanceMetric::Cosine)};
    const std::vector<std::uint32_t> selected{0,1};
    auto merged=merge_topk(tables,selected,5);
    const std::vector<std::uint64_t> want{2,8,3,9,1};
    const std::vector<double> scores{0,0,1,1,2};
    for(std::size_t i=0;i<5;++i)check(merged[i].id==want[i] && merged[i].distance==scores[i],"Cosine exact merge/tie mismatch");
    // Stored float32 normalization can put a self-dot slightly above one: clamp, do not emit negative distance.
    const std::vector<float> diagonal{float(std::sqrt(.5)),float(std::sqrt(.5))};
    auto self=centroid_distances(diagonal,2,diagonal,DistanceMetric::Cosine);
    check(self[0]>=0 && self[0]<1e-6,"Cosine self-distance rounding");
    std::cout<<"Cosine units, eligibility, exact scans, tie order and L2 preservation pass\n";
}
