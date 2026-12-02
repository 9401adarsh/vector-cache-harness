#pragma once
#include "vector_cache_harness/cache/lru.hpp"

namespace vector_cache_harness::cache {
// Frozen probability input; no labels or predictor calls occur in this policy.
// Miss preview sorts fixed scratch IDs; rejected candidates never mutate residents.
class PredictionCache {
public:
    PredictionCache(std::uint64_t budget_bytes,std::uint32_t partition_count,
                    double half_life=100,BudgetMode mode=BudgetMode::TotalMemory);
    AccessResult access(std::uint32_t partition_id,std::uint64_t payload_bytes,
                        double probability,double fetch_cost_ms,std::uint64_t query_position);
    void reset();
    std::uint64_t resident_payload_bytes() const;
    std::uint64_t metadata_bytes() const;
    std::uint64_t payload_capacity_bytes() const;
    std::uint64_t total_resident_bytes() const;
    static std::uint64_t metadata_bytes_for(std::uint32_t partition_count);
private:
    struct Entry {
        std::uint64_t bytes=0;
        std::uint64_t last_query=0;
        long double log_score=0;
    };
    // Compare aged retention priorities without constructing tiny raw probabilities.
    int compare(const Entry& a,const Entry& b) const;
    std::uint64_t payload_capacity_bytes_;
    std::uint64_t resident_payload_bytes_=0;
    std::uint64_t latest_query_=0;
    std::uint32_t partition_count_;
    double half_life_;
    std::unique_ptr<Entry[]> entries_;
    std::unique_ptr<std::uint32_t[]> eviction_ids_;
};
} // namespace vector_cache_harness::cache
