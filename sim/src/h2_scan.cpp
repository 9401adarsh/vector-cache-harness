#include "vector_cache_harness/h2_scan.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vector_cache_harness::h2 {
namespace {
void validate_query(std::size_t dimensions,std::span<const float> query,DistanceMetric metric) {
    if(!dimensions || query.size()!=dimensions) throw std::invalid_argument("Scan query dimension mismatch");
    for(const auto value:query)
        if(!std::isfinite(value)) throw std::invalid_argument("Nonfinite scan query");
    if(metric==DistanceMetric::Cosine) validate_unit_vector(query);
}
// Ordered scalar accumulation over float32 inputs promoted before subtraction.
// Build this source with -ffp-contract=off and without fast-math for reproducible rounding.
double squared_l2(const float* vector,std::span<const float> query) {
    double distance=0;
    for(std::size_t d=0;d<query.size();++d) {
        if(!std::isfinite(vector[d])) throw std::invalid_argument("Nonfinite scanned vector");
        const double delta=double(vector[d])-double(query[d]);
        distance+=delta*delta;
    }
    if(!std::isfinite(distance)) throw std::overflow_error("Squared-L2 distance overflow");
    return distance;
}
bool nearer(const Neighbor& a,const Neighbor& b) {
    return a.distance<b.distance || (a.distance==b.distance && a.id<b.id);
}
// A max-heap keeps the worst retained neighbor at the front. Every candidate is evaluated.
void retain(std::vector<Neighbor>& heap,const Neighbor candidate,std::size_t k) {
    if(heap.size()<k) {
        heap.push_back(candidate);
        std::push_heap(heap.begin(),heap.end(),nearer);
    } else if(nearer(candidate,heap.front())) {
        std::pop_heap(heap.begin(),heap.end(),nearer);
        heap.back()=candidate;
        std::push_heap(heap.begin(),heap.end(),nearer);
    }
}
}
std::vector<double> centroid_distances(std::span<const float> centers,std::size_t dimensions,
                                      std::span<const float> query,DistanceMetric metric) {
    validate_query(dimensions,query,metric);
    if(centers.size()%dimensions) throw std::invalid_argument("Centroid matrix shape mismatch");
    std::vector<double> distances(centers.size()/dimensions);
    centroid_distances(centers,dimensions,query,distances,metric);
    return distances;
}
void centroid_distances(std::span<const float> centers,std::size_t dimensions,
                        std::span<const float> query,std::span<double> output,DistanceMetric metric) {
    validate_query(dimensions,query,metric);
    if(centers.size()%dimensions || output.size()!=centers.size()/dimensions)
        throw std::invalid_argument("Centroid/output matrix shape mismatch");
    for(std::size_t row=0;row<output.size();++row) {
        auto center=centers.subspan(row*dimensions,dimensions);
        if(metric==DistanceMetric::Cosine) {
            output[row]=validate_unit_vector(center,true)?ordered_cosine_distance(center,query):std::numeric_limits<double>::infinity();
        } else output[row]=squared_l2(center.data(),query);
    }
}
std::vector<Neighbor> scan_partition(std::span<const float> database,
    std::span<const std::uint64_t> row_ids,std::span<const std::uint64_t> member_rows,
    std::size_t dimensions,std::span<const float> query,std::size_t k,DistanceMetric metric) {
    validate_query(dimensions,query,metric);
    if(!k) throw std::invalid_argument("Scan k must be positive");
    if(database.size()%dimensions || row_ids.size()!=database.size()/dimensions)
        throw std::invalid_argument("Database/row-ID shape mismatch");
    std::vector<Neighbor> heap;
    heap.reserve(std::min(k,member_rows.size()));
    for(const auto row:member_rows) {
        if(row>=row_ids.size()) throw std::out_of_range("Partition member outside database");
        auto vector=database.subspan(std::size_t(row)*dimensions,dimensions);
        double distance;
        if(metric==DistanceMetric::Cosine) {
            validate_unit_vector(vector);
            distance=ordered_cosine_distance(vector,query);
        } else distance=squared_l2(vector.data(),query);
        retain(heap,{distance,row_ids[row]},k);
    }
    std::sort(heap.begin(),heap.end(),nearer);
    return heap;
}
std::vector<Neighbor> merge_topk(const std::vector<std::vector<Neighbor>>& tables,
    std::span<const std::uint32_t> selected,std::size_t k) {
    if(!k) throw std::invalid_argument("Merge k must be positive");
    // Count only up to k to avoid overflow while reserving a bounded result heap.
    std::size_t capacity=0;
    for(std::size_t i=0;i<selected.size();++i) {
        const auto p=selected[i];
        if(p>=tables.size()) throw std::out_of_range("Selected partition outside result tables");
        if(std::find(selected.begin(),selected.begin()+i,p)!=selected.begin()+i)
            throw std::invalid_argument("Selected partition repeated");
        capacity+=std::min(k-capacity,tables[p].size());
    }
    std::vector<Neighbor> heap; heap.reserve(capacity);
    for(const auto p:selected) {
        for(const auto& neighbor:tables[p]) {
            if(!std::isfinite(neighbor.distance) || neighbor.distance<0)
                throw std::invalid_argument("Invalid neighbor distance");
            retain(heap,neighbor,k);
        }
    }
    std::sort(heap.begin(),heap.end(),nearer);
    return heap;
}
} // namespace vector_cache_harness::h2
