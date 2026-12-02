#include "vector_cache_harness/cache/tiny_lfu.hpp"
#include <iostream>
#include <stdexcept>

using namespace vector_cache_harness::cache;
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    // Reject ties without losing residency; rejected requests must still teach the sketch.
    TinyLfuCache ties(10, 8, 1024, 1000, BudgetMode::PayloadOnly);
    check(ties.access(0, 10).admitted, "free space admits");
    auto r = ties.access(1, 10);
    check(!r.hit && !r.admitted && r.evicted.empty(), "frequency tie rejects");
    r = ties.access(1, 10);
    check(r.admitted && r.evicted.size() == 1 && r.evicted[0] == 0,
          "rejected candidate learns and replaces older resident");
    check(ties.access(1, 10).hit, "admitted candidate becomes a hit");

    // A two-victim candidate must beat the sum, not merely the first victim.
    TinyLfuCache multiple(10, 8, 1024, 1000, BudgetMode::PayloadOnly);
    multiple.access(0, 5); multiple.access(1, 5);
    check(!multiple.access(2, 10).admitted, "one request cannot replace two victims");
    check(!multiple.access(2, 10).admitted, "sum tie rejects");
    r = multiple.access(2, 10);
    check(r.admitted && r.evicted.size() == 2 && r.evicted[0] == 0 && r.evicted[1] == 1,
          "strictly greater frequency evicts minimal oldest-first prefix");
    check(multiple.resident_payload_bytes() == 10, "multi-victim bytes conserved");

    // Aging happens before access sample_size+1, including oversized requests.
    TinyLfuCache aging(10, 8, 1024, 4, BudgetMode::PayloadOnly);
    for (int i=0; i<4; ++i) aging.access(0, 11);
    check(aging.frequency(0) == 4 && aging.age_count() == 0, "initial sample intact");
    aging.access(1, 11);
    check(aging.frequency(0) == 2 && aging.frequency(1) == 1 && aging.age_count() == 1,
          "halve before current request increments");
    aging.access(2, 0);
    check(aging.frequency(2) == 0, "empty partition does not train sketch");
    for (int i=0; i<3; ++i) aging.access(1, 11);
    check(aging.age_count() == 1, "empty request does not advance age clock");
    aging.access(1, 11);
    check(aging.age_count() == 2 && aging.frequency(1) == 3, "second aging boundary");

    TinyLfuCache saturation(10, 8, 1024, 1000, BudgetMode::PayloadOnly);
    for (int i=0; i<25; ++i) saturation.access(0, 10);
    check(saturation.frequency(0) == 15, "counter saturates rather than wrapping");
    r = saturation.access(1, 11);
    check(!r.admitted && r.evicted.empty() && saturation.resident_payload_bytes() == 10,
          "oversized bypass preserves residents");
    check(saturation.frequency(1) == 1, "oversized request trains sketch");
    saturation.reset();
    check(saturation.frequency(0) == 0 && saturation.resident_payload_bytes() == 0,
          "reset clears sketch and residents");
    check(saturation.access(1, 10).admitted, "reset restores free space admission");
    aging.reset();
    for (int i=0; i<4; ++i) aging.access(0, 11);
    check(aging.age_count() == 0 && aging.frequency(0) == 4, "reset restores aging clock");

    const auto metadata = TinyLfuCache::metadata_bytes_for(8, 1024);
    TinyLfuCache bounded(metadata + 10, 8, 1024, 1000);
    check(bounded.payload_capacity_bytes() == 10 && bounded.total_resident_bytes() == metadata,
          "reserved policy metadata subtracts from total budget");
    bounded.access(0, 10);
    check(bounded.total_resident_bytes() == metadata + 10, "resident total includes metadata");
    r = bounded.access(1, 11);
    check(!r.admitted && bounded.total_resident_bytes() == metadata + 10,
          "total budget enforced with oversized bypass");
    TinyLfuCache metadata_only(metadata, 8, 1024, 1000);
    check(!metadata_only.access(0, 1).admitted && metadata_only.resident_payload_bytes() == 0,
          "metadata-only budget has zero payload capacity");
    std::cout << "TinyLFU working slice passed\n";
}
