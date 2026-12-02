#include "vector_cache_harness/cache/lru.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using vector_cache_harness::cache::AccessResult;
using vector_cache_harness::cache::LruCache;
using vector_cache_harness::cache::BudgetMode;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_access(const AccessResult& result, const std::string& step,
                  bool hit, bool admitted,
                  const std::vector<std::uint32_t>& evicted) {
    require(result.hit == hit, step + ": wrong hit flag");
    require(result.admitted == admitted, step + ": wrong admission flag");
    require(std::vector<std::uint32_t>(result.evicted.begin(), result.evicted.end()) == evicted, step + ": wrong eviction list");
}

void check_bytes(const LruCache& cache, std::uint64_t expected,
                 const std::string& step) {
    require(cache.resident_payload_bytes() == expected,
            step + ": wrong resident payload bytes");
}

void run_hand_trace() {
    // Payload-only teaching fixture; metadata accounting is separate Task 5 work.
    // IDs A=0, B=1, C=2, D=3 have sizes 24, 36, 24, 61 bytes.
    LruCache cache(60, 4, BudgetMode::PayloadOnly);
    check_bytes(cache, 0, "empty cache");

    check_access(cache.access(0, 24), "load A", false, true, {});
    check_bytes(cache, 24, "load A");
    check_access(cache.access(1, 36), "load B", false, true, {});
    check_bytes(cache, 60, "load B");

    // Touching A changes eviction order from A,B to B,A.
    // admitted means newly inserted on this event, so hits are not admissions.
    check_access(cache.access(0, 24), "touch A", true, false, {});
    check_bytes(cache, 60, "touch A");
    check_access(cache.access(2, 24), "load C", false, true, {1});
    check_bytes(cache, 48, "load C");

    // An entry larger than the budget must bypass without evicting residents.
    check_access(cache.access(3, 61), "bypass oversized D", false, false, {});
    check_bytes(cache, 48, "bypass oversized D");
    check_access(cache.access(0, 24), "A survives bypass", true, false, {});
    check_bytes(cache, 48, "A survives bypass");
    check_access(cache.access(2, 24), "C survives bypass", true, false, {});
    check_bytes(cache, 48, "C survives bypass");

    cache.reset();
    check_bytes(cache, 0, "reset");
    check_access(cache.access(0, 24), "A after reset", false, true, {});
    check_bytes(cache, 24, "A after reset");
}
void run_capacity_traces() {
    LruCache cache(60, 4, BudgetMode::PayloadOnly);
    cache.access(0, 20);
    cache.access(1, 20);
    cache.access(2, 20);
    cache.access(0, 20); // B and C are now the two oldest.
    check_access(cache.access(3, 40), "evict enough victims", false, true, {1, 2});
    check_bytes(cache, 60, "two evictions");
    check_access(cache.access(0, 20), "A survives two evictions", true, false, {});

    LruCache zero(0, 1, BudgetMode::PayloadOnly);
    check_access(zero.access(0, 1), "zero budget miss", false, false, {});
    check_bytes(zero, 0, "zero budget");

    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    LruCache large(maximum, 2, BudgetMode::PayloadOnly);
    large.access(0, maximum - 10);
    check_access(large.access(1, 20), "capacity arithmetic cannot wrap", false, true, {0});
    check_bytes(large, 20, "large byte sizes");
}
void run_total_memory_trace() {
    const auto metadata = LruCache::metadata_bytes_for(4);
    LruCache cache(metadata + 60, 4);
    require(cache.metadata_bytes() == metadata, "all reserved policy memory charged");
    require(cache.total_resident_bytes() == metadata, "empty cache retains metadata");
    require(cache.payload_capacity_bytes() == 60, "metadata reduces payload allowance");
    cache.access(0, 24);
    cache.access(1, 36);
    require(cache.total_resident_bytes() == metadata + 60, "exact total capacity");
    cache.access(0, 24);
    check_access(cache.access(2, 24), "total-budget eviction", false, true, {1});
    require(cache.total_resident_bytes() == metadata + 48, "post-eviction total");
    check_access(cache.access(3, 61), "metadata makes entry oversized", false, false, {});
    check_access(cache.access(0, 24), "oversized bypass retains A", true, false, {});
    // Repeat churn: no growing map buckets, list nodes, or eviction-report allocations.
    for (int i=0; i<100; ++i) {
        cache.access(1, 36);
        cache.access(2, 24);
        cache.access(0, 24);
        require(cache.metadata_bytes() == metadata, "metadata constant during churn");
        require(cache.total_resident_bytes() <= metadata + 60, "total remains bounded");
    }
    cache.reset();
    require(cache.total_resident_bytes() == metadata, "reset retains reserved metadata");
    check_access(cache.access(0, 24), "reset clears residency", false, true, {});
    LruCache zero(metadata, 4);
    check_access(zero.access(0, 1), "metadata-only budget", false, false, {});
    require(zero.total_resident_bytes() == metadata, "zero payload still charges metadata");
}
bool reject_candidate(void*, std::uint32_t candidate, std::span<const std::uint32_t> victims) {
    require(candidate == 3 && victims.size() == 2 && victims[0] == 1 && victims[1] == 2,
            "admission sees minimal oldest-first prefix");
    return false;
}
void run_admission_trace() {
    LruCache cache(60, 4, BudgetMode::PayloadOnly);
    cache.access(0,20); cache.access(1,20); cache.access(2,20); cache.access(0,20);
    check_access(cache.access(3,40,reject_candidate,nullptr), "reject before mutation",false,false,{});
    check_bytes(cache,60,"rejection preserves payload");
    check_access(cache.access(3,40),"rejection preserves LRU order",false,true,{1,2});
}
}  // namespace

int main() {
    try {
        run_hand_trace();
        run_capacity_traces();
        run_total_memory_trace();
        run_admission_trace();
        std::cout << "LRU working slice passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "LRU working slice failed: " << error.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "LRU working slice failed: unknown exception\n";
        return 1;
    }
}
