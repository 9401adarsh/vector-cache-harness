#pragma once

#include "vector_cache_harness/cache/lru.hpp"
#include <cstdint>
#include <limits>
#include <memory>

namespace vector_cache_harness::cache {

// GreedyDual-Size with modeled fetch milliseconds per payload byte.
// Dense IDs, fixed payload sizes, indexed min-heap; no allocations during access/reset.
class GdsCache {
public:
    GdsCache(std::uint64_t budget_bytes, std::uint32_t partition_count,
             double latency_ms, double bandwidth_MiB_per_second,
             BudgetMode mode = BudgetMode::TotalMemory);
    AccessResult access(std::uint32_t partition_id, std::uint64_t payload_bytes);
    void reset();
    std::uint64_t metadata_bytes() const;
    std::uint64_t payload_capacity_bytes() const;
    std::uint64_t resident_payload_bytes() const;
    std::uint64_t total_resident_bytes() const;
    static std::uint64_t metadata_bytes_for(std::uint32_t partition_count);
    double aging_offset() const;
    double priority(std::uint32_t partition_id) const;

private:
    static constexpr auto none = std::numeric_limits<std::uint32_t>::max();
    struct Entry {
        std::uint64_t bytes = 0;
        double priority = 0;
        std::uint32_t heap_index = none;
    };
    bool less(std::uint32_t a, std::uint32_t b) const;
    void exchange(std::uint32_t a, std::uint32_t b);
    void sift_up(std::uint32_t index);
    void sift_down(std::uint32_t index);
    std::uint32_t remove_min();
    double cost_per_byte(std::uint64_t bytes) const;

    std::unique_ptr<Entry[]> entries_;
    std::unique_ptr<std::uint32_t[]> heap_;
    std::unique_ptr<std::uint32_t[]> eviction_ids_;
    std::uint64_t payload_capacity_bytes_;
    std::uint64_t resident_payload_bytes_ = 0;
    std::uint32_t partition_count_;
    std::uint32_t heap_size_ = 0;
    double latency_ms_;
    double bandwidth_MiB_per_second_;
    double aging_offset_ = 0;
};

} // namespace vector_cache_harness::cache
