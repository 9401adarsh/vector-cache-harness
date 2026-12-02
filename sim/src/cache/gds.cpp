#include "vector_cache_harness/cache/gds.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vector_cache_harness::cache {

std::uint64_t GdsCache::metadata_bytes_for(std::uint32_t count) {
    // Count actual object/entry padding and all reserved slots, including eviction scratch.
    // Allocator headers/size-class rounding are excluded by the shared accounting convention.
    return sizeof(GdsCache) + std::uint64_t{count} * (sizeof(Entry) + 2*sizeof(std::uint32_t));
}

GdsCache::GdsCache(std::uint64_t budget, std::uint32_t count, double latency,
                   double bandwidth, BudgetMode mode)
    : payload_capacity_bytes_(budget), partition_count_(count),
      latency_ms_(latency), bandwidth_MiB_per_second_(bandwidth) {
    if (!count) throw std::invalid_argument("GDS needs a nonzero partition count");
    if (!std::isfinite(latency) || latency < 0 || !std::isfinite(bandwidth) || bandwidth <= 0)
        throw std::invalid_argument("GDS needs finite nonnegative latency and positive bandwidth");
    const auto metadata=metadata_bytes_for(count);
    if (mode == BudgetMode::TotalMemory) {
        if (budget < metadata) throw std::invalid_argument("Budget cannot hold GDS metadata");
        payload_capacity_bytes_ -= metadata;
    }
    if (std::uint64_t{count} > std::numeric_limits<std::size_t>::max()/sizeof(Entry))
        throw std::overflow_error("GDS entries exceed addressable size");
    entries_=std::make_unique<Entry[]>(count);
    heap_=std::make_unique<std::uint32_t[]>(count);
    eviction_ids_=std::make_unique<std::uint32_t[]>(count);
}

bool GdsCache::less(std::uint32_t a, std::uint32_t b) const {
    if (entries_[a].priority != entries_[b].priority)
        return entries_[a].priority < entries_[b].priority;
    return a < b; // Deterministic ties, independent of insertion/heap order.
}

void GdsCache::exchange(std::uint32_t a, std::uint32_t b) {
    std::swap(heap_[a],heap_[b]);
    entries_[heap_[a]].heap_index=a;
    entries_[heap_[b]].heap_index=b;
}

void GdsCache::sift_up(std::uint32_t index) {
    while (index) {
        const auto parent=(index-1)/2;
        if (!less(heap_[index],heap_[parent])) break;
        exchange(index,parent);
        index=parent;
    }
}

void GdsCache::sift_down(std::uint32_t index) {
    while (true) {
        const auto left=std::uint64_t{index}*2+1;
        if (left >= heap_size_) break;
        auto child=static_cast<std::uint32_t>(left);
        if (left+1 < heap_size_ && less(heap_[child+1],heap_[child])) ++child;
        if (!less(heap_[child],heap_[index])) break;
        exchange(index,child);
        index=child;
    }
}

std::uint32_t GdsCache::remove_min() {
    const auto id=heap_[0];
    --heap_size_;
    if (heap_size_) {
        heap_[0]=heap_[heap_size_];
        entries_[heap_[0]].heap_index=0;
        sift_down(0);
    }
    return id;
}

double GdsCache::cost_per_byte(std::uint64_t bytes) const {
    const auto cost=latency_ms_+(double(bytes)/1048576.0/bandwidth_MiB_per_second_)*1000;
    if (!std::isfinite(cost)) throw std::overflow_error("GDS modeled fetch cost is not finite");
    return cost/double(bytes);
}

AccessResult GdsCache::access(std::uint32_t id, std::uint64_t bytes) {
    if (id >= partition_count_) throw std::out_of_range("Partition ID outside GDS index");
    auto& entry=entries_[id];
    if (entry.bytes) {
        const auto next=aging_offset_+cost_per_byte(entry.bytes);
        if (!std::isfinite(next)) throw std::overflow_error("GDS priority is not finite");
        entry.priority=next;
        // L never decreases, so refreshing a fixed-size resident can only raise its priority.
        sift_down(entry.heap_index);
        return {true,false,{}};
    }
    if (!bytes || bytes > payload_capacity_bytes_) return {false,false,{}};
    const auto value=cost_per_byte(bytes);
    std::size_t victims=0;
    while (bytes > payload_capacity_bytes_-resident_payload_bytes_) {
        const auto victim=remove_min();
        eviction_ids_[victims++]=victim;
        aging_offset_=entries_[victim].priority;
        resident_payload_bytes_-=entries_[victim].bytes;
        entries_[victim]=Entry{};
    }
    const auto next=aging_offset_+value;
    if (!std::isfinite(next)) throw std::overflow_error("GDS priority is not finite");
    entry={bytes,next,heap_size_};
    heap_[heap_size_++]=id;
    sift_up(entry.heap_index);
    resident_payload_bytes_+=bytes;
    return {false,true,{eviction_ids_.get(),victims}};
}

void GdsCache::reset() {
    std::fill_n(entries_.get(),partition_count_,Entry{});
    heap_size_=0;
    resident_payload_bytes_=0;
    aging_offset_=0;
}

std::uint64_t GdsCache::metadata_bytes() const { return metadata_bytes_for(partition_count_); }
std::uint64_t GdsCache::payload_capacity_bytes() const { return payload_capacity_bytes_; }
std::uint64_t GdsCache::resident_payload_bytes() const { return resident_payload_bytes_; }
std::uint64_t GdsCache::total_resident_bytes() const {
    if (resident_payload_bytes_ > std::numeric_limits<std::uint64_t>::max()-metadata_bytes())
        throw std::overflow_error("Payload-only diagnostic total exceeds uint64");
    return resident_payload_bytes_+metadata_bytes();
}
double GdsCache::aging_offset() const { return aging_offset_; }
double GdsCache::priority(std::uint32_t id) const {
    if (id >= partition_count_) throw std::out_of_range("Partition ID outside GDS index");
    if (!entries_[id].bytes) throw std::logic_error("GDS priority requires a resident partition");
    return entries_[id].priority;
}

} // namespace vector_cache_harness::cache
