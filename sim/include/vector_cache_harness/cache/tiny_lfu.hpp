#pragma once

#include "vector_cache_harness/cache/lru.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace vector_cache_harness::cache {

// Study-specific TinyLFU admission over LRU: no doorkeeper or admission window.
// Four independent hash rows, uint8 storage with counters capped at 15.
// The current nonempty access counts before its admission comparison.
class TinyLfuCache {
public:
    TinyLfuCache(std::uint64_t budget_bytes, std::uint32_t partition_count,
                 std::uint32_t sketch_width, std::uint64_t sample_size,
                 BudgetMode mode = BudgetMode::TotalMemory);
    AccessResult access(std::uint32_t partition_id, std::uint64_t payload_bytes);
    void reset();
    bool contains(std::uint32_t partition_id) const;
    std::uint64_t metadata_bytes() const;
    std::uint64_t payload_capacity_bytes() const;
    std::uint64_t resident_payload_bytes() const;
    std::uint64_t total_resident_bytes() const;
    static std::uint64_t metadata_bytes_for(std::uint32_t partition_count,
                                          std::uint32_t sketch_width);
    std::uint8_t frequency(std::uint32_t partition_id) const;
    std::uint64_t age_count() const;

private:
    static std::uint64_t lru_budget(std::uint64_t budget, std::uint32_t count,
                                   std::uint32_t width, std::uint64_t sample_size,
                                   BudgetMode mode);
    static bool admit(void* context, std::uint32_t candidate,
                      std::span<const std::uint32_t> victims);
    std::size_t slot(std::uint32_t id, std::uint32_t row) const;
    void observe(std::uint32_t id);

    LruCache lru_;
    std::unique_ptr<std::uint8_t[]> counters_;
    std::uint32_t partition_count_;
    std::uint32_t width_;
    std::uint64_t sample_size_;
    std::uint64_t observed_ = 0;
    std::uint64_t age_count_ = 0;
};

} // namespace vector_cache_harness::cache
