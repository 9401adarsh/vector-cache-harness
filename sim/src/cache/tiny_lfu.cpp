#include "vector_cache_harness/cache/tiny_lfu.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace vector_cache_harness::cache {
namespace {
std::uint64_t sketch_bytes(std::uint32_t width) {
    if (width < 16 || (width & (width - 1)) != 0)
        throw std::invalid_argument("TinyLFU width must be a power of two >= 16");
    const auto bytes = std::uint64_t{4} * width;
    if (bytes > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("TinyLFU sketch exceeds addressable size");
    return bytes;
}
}

std::uint64_t TinyLfuCache::metadata_bytes_for(std::uint32_t count, std::uint32_t width) {
    // sizeof includes the embedded LRU object once. Arrays and sketch are exact allocations.
    // Allocator-private headers and size-class rounding follow the shared LRU exclusion.
    return sizeof(TinyLfuCache) + LruCache::metadata_bytes_for(count) - sizeof(LruCache)
           + sketch_bytes(width);
}

std::uint64_t TinyLfuCache::lru_budget(std::uint64_t budget, std::uint32_t count,
                                     std::uint32_t width, std::uint64_t sample,
                                     BudgetMode mode) {
    if (!sample) throw std::invalid_argument("TinyLFU sample size must be positive");
    const auto metadata = metadata_bytes_for(count, width);
    if (mode == BudgetMode::PayloadOnly) return budget;
    if (budget < metadata) throw std::invalid_argument("Budget cannot hold TinyLFU metadata");
    // Embedded LRU subtracts its own metadata; remove only the additional TinyLFU storage here.
    return budget - (metadata - LruCache::metadata_bytes_for(count));
}

TinyLfuCache::TinyLfuCache(std::uint64_t budget, std::uint32_t count,
                         std::uint32_t width, std::uint64_t sample, BudgetMode mode)
    : lru_(lru_budget(budget, count, width, sample, mode), count, mode),
      counters_(std::make_unique<std::uint8_t[]>(static_cast<std::size_t>(sketch_bytes(width)))),
      partition_count_(count), width_(width), sample_size_(sample) {}

std::size_t TinyLfuCache::slot(std::uint32_t id, std::uint32_t row) const {
    // Fixed row salts plus the SplitMix64 finalizer; all arithmetic is modulo 2^64.
    // This independent layout is intentionally simpler than Caffeine's packed sketch.
    constexpr std::uint64_t seeds[4] = {
        0x9e3779b97f4a7c15ULL, 0xd1b54a32d192ed03ULL,
        0x94d049bb133111ebULL, 0x8538ecb5bd456ea3ULL
    };
    auto hash = std::uint64_t{id} ^ seeds[row];
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
    hash ^= hash >> 31;
    return std::size_t{row} * width_ + (hash & (width_ - 1));
}

std::uint8_t TinyLfuCache::frequency(std::uint32_t id) const {
    if (id >= partition_count_) throw std::out_of_range("Partition ID outside TinyLFU index");
    std::uint8_t estimate = 15;
    for (std::uint32_t row = 0; row < 4; ++row)
        estimate = std::min(estimate, counters_[slot(id, row)]);
    return estimate;
}

void TinyLfuCache::observe(std::uint32_t id) {
    // Age BEFORE counting request sample_size+1; even saturated/rejected accesses advance time.
    if (observed_ == sample_size_) {
        const auto count = std::size_t{4} * width_;
        for (std::size_t i = 0; i < count; ++i) counters_[i] /= 2;
        observed_ = 0;
        ++age_count_;
    }
    for (std::uint32_t row = 0; row < 4; ++row) {
        auto& counter = counters_[slot(id, row)];
        if (counter < 15) ++counter;
    }
    ++observed_;
}

bool TinyLfuCache::admit(void* context, std::uint32_t candidate,
                       std::span<const std::uint32_t> victims) {
    const auto& policy = *static_cast<const TinyLfuCache*>(context);
    std::uint64_t victim_frequency = 0;
    for (const auto victim : victims) victim_frequency += policy.frequency(victim);
    return policy.frequency(candidate) > victim_frequency; // Ties preserve residents.
}

AccessResult TinyLfuCache::access(std::uint32_t id, std::uint64_t bytes) {
    if (id >= partition_count_) throw std::out_of_range("Partition ID outside TinyLFU index");
    if (bytes != 0) observe(id);
    return lru_.access(id, bytes, &TinyLfuCache::admit, this);
}

bool TinyLfuCache::contains(std::uint32_t id) const { return lru_.contains(id); }

void TinyLfuCache::reset() {
    lru_.reset();
    std::fill_n(counters_.get(), std::size_t{4} * width_, std::uint8_t{0});
    observed_ = age_count_ = 0;
}

std::uint64_t TinyLfuCache::metadata_bytes() const {
    return metadata_bytes_for(partition_count_, width_);
}
std::uint64_t TinyLfuCache::payload_capacity_bytes() const { return lru_.payload_capacity_bytes(); }
std::uint64_t TinyLfuCache::resident_payload_bytes() const { return lru_.resident_payload_bytes(); }
std::uint64_t TinyLfuCache::total_resident_bytes() const {
    if (resident_payload_bytes() > std::numeric_limits<std::uint64_t>::max() - metadata_bytes())
        throw std::overflow_error("Payload-only diagnostic total exceeds uint64");
    return metadata_bytes() + resident_payload_bytes();
}
std::uint64_t TinyLfuCache::age_count() const { return age_count_; }

} // namespace vector_cache_harness::cache
