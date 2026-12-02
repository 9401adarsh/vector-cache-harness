#include "vector_cache_harness/cache/gds.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace vector_cache_harness::cache;
constexpr std::uint64_t M = 1048576;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void near(double actual, double expected, const char* message) {
    check(std::abs(actual - expected) < 1e-10, message);
}

int main() {
    // c(M)=2 ms and c(2M)=3 ms: size-normalized priorities 2/M and 1.5/M.
    GdsCache cache(4*M, 8, 1, 1000, BudgetMode::PayloadOnly);
    cache.access(0, M); cache.access(1, 2*M); cache.access(2, M);
    near(cache.priority(0)*M, 2, "latency plus transfer cost per byte");
    near(cache.priority(1)*M, 1.5, "unequal sizes change retention priority");
    auto r = cache.access(3, 2*M);
    check(r.admitted && r.evicted.size()==1 && r.evicted[0]==1, "lowest priority evicted");
    near(cache.aging_offset()*M, 1.5, "eviction advances L");
    near(cache.priority(3)*M, 3, "new candidate uses post-eviction L");
    r=cache.access(0, M);
    check(r.hit && !r.admitted && r.evicted.empty(), "resident access is a hit");
    near(cache.priority(0)*M, 3.5, "hit refresh uses current L");
    r=cache.access(4, 2*M);
    check(r.evicted.size()==2 && r.evicted[0]==2 && r.evicted[1]==3,
          "multiple victims follow minimum priority, respecting hit refresh");
    near(cache.aging_offset()*M, 3, "L advances for every victim");
    near(cache.priority(4)*M, 4.5, "candidate uses final L after multiple victims");
    check(cache.resident_payload_bytes()==3*M, "multi-eviction bytes conserved");
    r=cache.access(5, 5*M);
    check(!r.admitted && r.evicted.empty(), "oversized candidate bypasses");
    cache.access(6, 0);
    near(cache.aging_offset()*M, 3, "oversized and empty bypass do not age");
    check(cache.resident_payload_bytes()==3*M, "bypass preserves residents");
    cache.reset();
    check(cache.resident_payload_bytes()==0 && cache.aging_offset()==0, "reset clears residency and L");
    check(cache.access(0,M).admitted, "reset clears membership");
    near(cache.priority(0)*M, 2, "reset restarts priorities");

    GdsCache ties(2*M, 8, 1, 1000, BudgetMode::PayloadOnly);
    ties.access(2,M); ties.access(1,M);
    r=ties.access(3,M);
    check(r.evicted.size()==1 && r.evicted[0]==1, "priority ties use smaller partition ID");

    const auto metadata=GdsCache::metadata_bytes_for(8);
    GdsCache bounded(metadata+M,8,1,1000);
    check(bounded.payload_capacity_bytes()==M && bounded.total_resident_bytes()==metadata,
          "all reserved metadata reduces payload budget");
    bounded.access(0,M);
    check(bounded.total_resident_bytes()==metadata+M, "total includes resident payload");
    check(!bounded.access(1,M+1).admitted, "oversize uses effective payload capacity");
    GdsCache metadata_only(metadata,8,1,1000);
    check(!metadata_only.access(0,1).admitted, "metadata-only budget cannot admit payload");

    // Scan-based oracle checks indexed-heap ordering through long membership churn.
    constexpr std::uint32_t N=13;
    GdsCache heap(23,N,1,1000,BudgetMode::PayloadOnly);
    std::array<bool,N> resident{};
    std::array<double,N> priorities{};
    std::uint64_t used=0;
    double L=0;
    std::uint32_t random=12345;
    for (int event=0; event<600; ++event) {
        random=random*1664525U+1013904223U;
        const auto id=random%N;
        const std::uint64_t bytes=1+id%7;
        const bool hit=resident[id];
        std::vector<std::uint32_t> expected_victims;
        if (!hit) {
            while (bytes>23-used) {
                std::uint32_t victim=N;
                for (std::uint32_t j=0;j<N;++j)
                    if (resident[j] && (victim==N || priorities[j]<priorities[victim])) victim=j;
                expected_victims.push_back(victim);
                used-=1+victim%7;
                resident[victim]=false;
                L=priorities[victim];
            }
            resident[id]=true;
            used+=bytes;
        }
        priorities[id]=L+(1+(double(bytes)/1048576.0/1000)*1000)/bytes;
        r=heap.access(id,bytes);
        check(r.hit==hit && r.admitted==!hit, "heap membership agrees with scan oracle");
        check(std::vector<std::uint32_t>(r.evicted.begin(),r.evicted.end())==expected_victims,
              "heap victims agree with independent minimum scan");
        check(heap.resident_payload_bytes()==used, "heap payload accounting agrees with oracle");
        near(heap.aging_offset(),L,"heap aging agrees with oracle");
    }
    std::cout << "GDS working slice passed\n";
}
