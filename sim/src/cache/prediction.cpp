#include "vector_cache_harness/cache/prediction.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vector_cache_harness::cache {
std::uint64_t PredictionCache::metadata_bytes_for(std::uint32_t count) {
    // Object padding, all dense entries, and the complete preview/report array count.
    // Allocator-private headers and size-class rounding follow the shared exclusion.
    return sizeof(PredictionCache)+std::uint64_t(count)*(sizeof(Entry)+sizeof(std::uint32_t));
}
PredictionCache::PredictionCache(std::uint64_t budget,std::uint32_t count,double half_life,BudgetMode mode)
    :payload_capacity_bytes_(budget),partition_count_(count),half_life_(half_life) {
    if(!count || !std::isfinite(half_life) || half_life<=0)
        throw std::invalid_argument("Prediction cache needs partitions and a finite positive half-life");
    const auto metadata=metadata_bytes_for(count);
    if(mode==BudgetMode::TotalMemory) {
        if(budget<metadata) throw std::invalid_argument("Budget cannot hold prediction cache metadata");
        payload_capacity_bytes_-=metadata;
    }
    if(std::uint64_t(count)>std::numeric_limits<std::size_t>::max()/sizeof(Entry))
        throw std::overflow_error("Prediction cache arrays exceed addressable size");
    entries_=std::make_unique<Entry[]>(count);
    eviction_ids_=std::make_unique<std::uint32_t[]>(count);
}
int PredictionCache::compare(const Entry& a,const Entry& b) const {
    // Zero probability/cost is exactly zero forever, represented by negative infinity.
    const bool a_zero=std::isinf(a.log_score), b_zero=std::isinf(b.log_score);
    if(a_zero || b_zero) return a_zero==b_zero ? 0 : (a_zero?-1:1);
    // Common -current_query/half_life cancels. Subtract INTEGER timestamps first;
    // adding absolute timestamps to log scores would lose score bits at large clocks.
    const long double elapsed=a.last_query>=b.last_query
        ? static_cast<long double>(a.last_query-b.last_query)
        : -static_cast<long double>(b.last_query-a.last_query);
    const auto difference=(a.log_score-b.log_score)+elapsed/static_cast<long double>(half_life_);
    return difference<0 ? -1 : difference>0 ? 1 : 0;
}
AccessResult PredictionCache::access(std::uint32_t id,std::uint64_t bytes,double probability,
                                    double fetch_cost_ms,std::uint64_t query_position) {
    if(id>=partition_count_) throw std::out_of_range("Partition ID outside prediction cache index");
    if(!std::isfinite(probability) || probability<0 || probability>1 ||
       !std::isfinite(fetch_cost_ms) || fetch_cost_ms<0)
        throw std::invalid_argument("Prediction probability/cost outside finite valid range");
    if(query_position<latest_query_) throw std::invalid_argument("Prediction query positions must not decrease");
    latest_query_=query_position;
    if(!bytes || bytes>payload_capacity_bytes_) return {false,false,{}};
    const auto log_score=probability==0 || fetch_cost_ms==0
        ? -std::numeric_limits<long double>::infinity()
        : std::log2(static_cast<long double>(probability))+std::log2(static_cast<long double>(fetch_cost_ms))-
          std::log2(static_cast<long double>(bytes));
    const Entry candidate{bytes,query_position,log_score};
    auto& entry=entries_[id];
    if(entry.bytes) {
        if(entry.bytes!=bytes) throw std::invalid_argument("Partition payload changed within index snapshot");
        entry=candidate;
        return {true,false,{}};
    }
    std::size_t victims=0;
    if(bytes>payload_capacity_bytes_-resident_payload_bytes_) {
        std::size_t residents=0;
        for(std::uint32_t p=0;p<partition_count_;++p)
            if(entries_[p].bytes) eviction_ids_[residents++]=p;
        std::sort(eviction_ids_.get(),eviction_ids_.get()+residents,[this](auto a,auto b) {
            const auto order=compare(entries_[a],entries_[b]);
            if(order) return order<0;
            if(entries_[a].last_query!=entries_[b].last_query)
                return entries_[a].last_query<entries_[b].last_query;
            return a<b;
        });
        auto remaining=resident_payload_bytes_;
        while(bytes>payload_capacity_bytes_-remaining) {
            const auto victim=eviction_ids_[victims];
            // Incoming candidate is removed first on any retention-priority tie.
            if(compare(candidate,entries_[victim])<=0) return {false,false,{}};
            remaining-=entries_[victim].bytes;
            ++victims;
        }
        // Admission succeeded: commit exactly the previewed minimum-priority prefix.
        for(std::size_t i=0;i<victims;++i) entries_[eviction_ids_[i]]=Entry{};
        resident_payload_bytes_=remaining;
    }
    entry=candidate;
    resident_payload_bytes_+=bytes;
    return {false,true,{eviction_ids_.get(),victims}};
}
void PredictionCache::reset() {
    std::fill_n(entries_.get(),partition_count_,Entry{});
    resident_payload_bytes_=0;
    latest_query_=0;
}
std::uint64_t PredictionCache::resident_payload_bytes() const { return resident_payload_bytes_; }
std::uint64_t PredictionCache::metadata_bytes() const { return metadata_bytes_for(partition_count_); }
std::uint64_t PredictionCache::payload_capacity_bytes() const { return payload_capacity_bytes_; }
std::uint64_t PredictionCache::total_resident_bytes() const {
    if(resident_payload_bytes_>std::numeric_limits<std::uint64_t>::max()-metadata_bytes())
        throw std::overflow_error("Payload-only diagnostic total exceeds uint64");
    return resident_payload_bytes_+metadata_bytes();
}
} // namespace vector_cache_harness::cache
