#include "vector_cache_harness/cache/lru.hpp"

#include <algorithm>
#include <stdexcept>

namespace vector_cache_harness::cache {

std::uint64_t LruCache::metadata_bytes_for(std::uint32_t count) {
    // Includes object/array padding and every reserved slot. No container spare capacity.
    // Allocator-private headers/size-class rounding are outside this portable convention.
    return sizeof(LruCache) + std::uint64_t(count) * (sizeof(Entry) + sizeof(std::uint32_t));
}

LruCache::LruCache(std::uint64_t budget, std::uint32_t count, BudgetMode mode)
    : payload_capacity_bytes_(budget), partition_count_(count) {
    if (!count) throw std::invalid_argument("LRU needs a nonzero partition count");
    const auto metadata = metadata_bytes_for(count);
    if (mode == BudgetMode::TotalMemory) {
        if (budget < metadata) throw std::invalid_argument("Budget cannot hold LRU metadata");
        payload_capacity_bytes_ -= metadata;
    }
    // Arrays are allocated once. Access and reset never grow storage.
    entries_ = std::make_unique<Entry[]>(count);
    eviction_ids_ = std::make_unique<std::uint32_t[]>(count);
}

void LruCache::unlink(std::uint32_t id) {
    const auto& entry = entries_[id];
    if (entry.previous != none) entries_[entry.previous].next = entry.next;
    else newest_ = entry.next;
    if (entry.next != none) entries_[entry.next].previous = entry.previous;
    else oldest_ = entry.previous;
}

void LruCache::make_most_recent(std::uint32_t id) {
    auto& entry = entries_[id];
    entry.previous = none;
    entry.next = newest_;
    if (newest_ != none) entries_[newest_].previous = id;
    else oldest_ = id;
    newest_ = id;
}

AccessResult LruCache::access(std::uint32_t id, std::uint64_t bytes, Admission admit, void* context) {
    if (id >= partition_count_) throw std::out_of_range("Partition ID outside LRU index");
    auto& entry = entries_[id];
    if (entry.payload_bytes != 0) {
        unlink(id);
        make_most_recent(id);
        return {true, false, {}};
    }
    if (!bytes || bytes > payload_capacity_bytes_) return {false, false, {}};

    std::size_t victims = 0;
    if (admit) {
        // Preview only: rejection must not disturb cache contents or LRU order.
        auto remaining = resident_payload_bytes_;
        auto victim = oldest_;
        while (bytes > payload_capacity_bytes_ - remaining) {
            eviction_ids_[victims++] = victim;
            remaining -= entries_[victim].payload_bytes;
            victim = entries_[victim].previous;
        }
        if (victims && !admit(context, id, {eviction_ids_.get(), victims}))
            return {false, false, {}};
    }
    victims = 0;
    // Subtraction avoids overflow even for uint64-sized diagnostic allowances.
    while (bytes > payload_capacity_bytes_ - resident_payload_bytes_) {
        const auto victim = oldest_;
        eviction_ids_[victims++] = victim;
        resident_payload_bytes_ -= entries_[victim].payload_bytes;
        unlink(victim);
        entries_[victim] = Entry{};
    }
    entry.payload_bytes = bytes;
    make_most_recent(id);
    resident_payload_bytes_ += bytes;
    return {false, true, {eviction_ids_.get(), victims}};
}

bool LruCache::contains(std::uint32_t id) const {
    if(id>=partition_count_) throw std::out_of_range("Partition ID outside LRU index");
    return entries_[id].payload_bytes!=0;
}

void LruCache::reset() {
    std::fill_n(entries_.get(), partition_count_, Entry{});
    resident_payload_bytes_ = 0;
    newest_ = oldest_ = none;
}

std::uint64_t LruCache::resident_payload_bytes() const { return resident_payload_bytes_; }
std::uint64_t LruCache::metadata_bytes() const { return metadata_bytes_for(partition_count_); }
std::uint64_t LruCache::payload_capacity_bytes() const { return payload_capacity_bytes_; }
std::uint64_t LruCache::total_resident_bytes() const {
    if (resident_payload_bytes_ > std::numeric_limits<std::uint64_t>::max() - metadata_bytes())
        throw std::overflow_error("Payload-only diagnostic total exceeds uint64");
    return resident_payload_bytes_ + metadata_bytes();
}

} // namespace vector_cache_harness::cache
