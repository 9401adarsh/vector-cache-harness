#include "vector_cache_harness/h2_selector.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace vector_cache_harness::h2 {
ProbeSelector::ProbeSelector(std::size_t partitions) {
    if(!partitions || partitions>std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Selector partition count outside uint32 range");
    ranked_.resize(partitions);candidates_.resize(partitions);selected_.resize(partitions);
    costs_.resize(partitions);scores_.resize(partitions);
}
std::span<const std::uint32_t> ProbeSelector::select(std::span<const double> distances,
    std::span<const std::uint64_t> payloads,std::span<const std::uint64_t> counts,
    std::span<const std::uint8_t> resident,const SelectConfig& config) {
    const auto size=ranked_.size(),m=config.probes;
    if(distances.size()!=size || payloads.size()!=size || counts.size()!=size || resident.size()!=size || !m || m>size)
        throw std::invalid_argument("Selector input shape/probe count mismatch");
    if(!std::isfinite(config.lambda) || config.lambda<0 || !std::isfinite(config.alpha) || config.alpha<1 ||
       !std::isfinite(config.latency_ms) || config.latency_ms<0 || !std::isfinite(config.bandwidth_mib_s) || config.bandwidth_mib_s<=0 ||
       !std::isfinite(config.scan_ns_per_vector) || config.scan_ns_per_vector<0)
        throw std::invalid_argument("Invalid selector cost/geometric configuration");
    std::size_t active=0;
    for(std::size_t p=0;p<size;++p) {
        if(std::isnan(distances[p]) || distances[p]<0 || resident[p]>1)
            throw std::invalid_argument("Selector requires nonnegative distances or excluded +infinity and binary residency");
        active+=std::isfinite(distances[p]);
    }
    if(m>active) throw std::invalid_argument("Probe count exceeds eligible centroid count");
    const auto centroid_order=[&](std::uint32_t a,std::uint32_t b) {
        return distances[a]!=distances[b]?distances[a]<distances[b]:a<b;
    };
    std::iota(ranked_.begin(),ranked_.end(),std::uint32_t{0});
    std::sort(ranked_.begin(),ranked_.end(),centroid_order);
    if(config.strategy==Strategy::Nearest || (config.strategy==Strategy::CostAware && config.lambda==0)) {
        std::copy_n(ranked_.begin(),m,selected_.begin());
        return {selected_.data(),m};
    }
    if(config.strategy==Strategy::Geometric) {
        // Overflow to infinity means the finite distances all satisfy the cutoff.
        const auto cutoff=config.alpha*distances[ranked_[0]];
        std::size_t chosen=0;
        for(std::size_t i=0;i<m && distances[ranked_[i]]<=cutoff;++i) selected_[chosen++]=ranked_[i];
        return {selected_.data(),chosen};
    }
    if(config.strategy!=Strategy::CostAware) throw std::invalid_argument("Unknown selector strategy");
    // Saturate before multiplying; this is min(K,max(4*m,32)).
    const auto pool=m>active/4?active:std::min(active,std::max(std::size_t{32},4*m));
    double low_cost=std::numeric_limits<double>::infinity(),high_cost=0;
    for(std::size_t i=0;i<pool;++i) {
        const auto p=ranked_[i];
        double cost=0;
        if(payloads[p]) {
            cost=double(counts[p])*config.scan_ns_per_vector/1e6;
            if(!resident[p]) cost+=config.latency_ms+double(payloads[p])/1048576.0/config.bandwidth_mib_s*1000.0;
        }
        if(!std::isfinite(cost)) throw std::overflow_error("Selector cost overflow");
        costs_[p]=cost;
        low_cost=std::min(low_cost,cost);high_cost=std::max(high_cost,cost);
    }
    const auto low_distance=distances[ranked_[0]],high_distance=distances[ranked_[pool-1]];
    const auto distance_range=high_distance-low_distance,cost_range=high_cost-low_cost;
    for(std::size_t i=0;i<pool;++i) {
        const auto p=ranked_[i];
        const auto geometric=distance_range? (distances[p]-low_distance)/distance_range:0;
        const auto cost=cost_range? (costs_[p]-low_cost)/cost_range:0;
        scores_[p]=geometric+config.lambda*cost;
        candidates_[i]=p;
    }
    // The nearest centroid is mandatory, even when its modeled cost is highest.
    selected_[0]=ranked_[0];
    std::sort(candidates_.begin()+1,candidates_.begin()+pool,[&](std::uint32_t a,std::uint32_t b) {
        return scores_[a]!=scores_[b]?scores_[a]<scores_[b]:centroid_order(a,b);
    });
    std::copy_n(candidates_.begin()+1,m-1,selected_.begin()+1);
    std::sort(selected_.begin(),selected_.begin()+m,centroid_order);
    return {selected_.data(),m};
}
std::uint64_t ProbeSelector::metadata_bytes() const {
    return sizeof(*this)+std::uint64_t(ranked_.capacity()+candidates_.capacity()+selected_.capacity())*sizeof(std::uint32_t)
        +std::uint64_t(costs_.capacity()+scores_.capacity())*sizeof(double);
}
}
