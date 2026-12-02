#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <span>

namespace vector_cache_harness::cache {

enum class BudgetMode { TotalMemory, PayloadOnly };

struct AccessResult {
    bool hit;
    bool admitted; // True only for a new insertion.
    // Borrowed eviction IDs in policy eviction order; valid until the next access/reset.
    std::span<const std::uint32_t> evicted;
};

// Dense partition IDs [0, partition_count), with fixed payload sizes per index.
// Fixed arrays make access allocation-free. All reserved slots count, even unused ones.
class LruCache {
public:
    LruCache(std::uint64_t budget_bytes, std::uint32_t partition_count,
             BudgetMode mode = BudgetMode::TotalMemory);
    LruCache(const LruCache&) = delete;
    LruCache& operator=(const LruCache&) = delete;
    LruCache(LruCache&&) = delete;
    LruCache& operator=(LruCache&&) = delete;

    // Called only when a miss needs eviction, before changing residents or recency.
    using Admission = bool (*)(void*, std::uint32_t, std::span<const std::uint32_t>);
    AccessResult access(std::uint32_t partition_id, std::uint64_t payload_bytes,
                        Admission admit = nullptr, void* context = nullptr);
    void reset();
    bool contains(std::uint32_t partition_id) const;
    std::uint64_t resident_payload_bytes() const;
    std::uint64_t metadata_bytes() const;
    std::uint64_t payload_capacity_bytes() const;
    std::uint64_t total_resident_bytes() const;
    static std::uint64_t metadata_bytes_for(std::uint32_t partition_count);

private:
    static constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
    struct Entry {
        std::uint64_t payload_bytes = 0; // Zero means not resident; empty partitions bypass.
        std::uint32_t previous = none;
        std::uint32_t next = none;
    };
    void unlink(std::uint32_t id);
    void make_most_recent(std::uint32_t id);

    std::uint64_t payload_capacity_bytes_;
    std::uint64_t resident_payload_bytes_ = 0;
    std::uint32_t partition_count_;
    std::uint32_t newest_ = none;
    std::uint32_t oldest_ = none;
    std::unique_ptr<Entry[]> entries_;
    std::unique_ptr<std::uint32_t[]> eviction_ids_;
};

} // namespace vector_cache_harness::cache
