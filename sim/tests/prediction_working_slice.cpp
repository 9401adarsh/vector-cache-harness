#include "vector_cache_harness/cache/prediction.hpp"
#include <iostream>
#include <stdexcept>
#include <limits>
using namespace vector_cache_harness::cache;
void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
int main() {
 PredictionCache rollback(10,8,100,BudgetMode::PayloadOnly);
 rollback.access(0,4,1,4,1); // priority 1
 rollback.access(1,6,1,24,1); // priority 4
 auto r=rollback.access(2,8,1,16,1); // priority 2: remove 0 tentatively, then reject candidate
 check(!r.hit && !r.admitted && r.evicted.empty(),"candidate rejection rolls back all victims");
 check(rollback.resident_payload_bytes()==10,"rollback preserves bytes");
 check(rollback.access(0,4,1,4,1).hit && rollback.access(1,6,1,24,1).hit,"rollback preserves both residents");
 r=rollback.access(2,8,1,40,1);
 check(r.admitted && r.evicted.size()==2 && r.evicted[0]==0 && r.evicted[1]==1,"unequal-size admission commits minimal victims");
 check(rollback.resident_payload_bytes()==8,"multi-victim payload conserved");
 r=rollback.access(3,11,1,1000,2);
 check(!r.admitted && r.evicted.empty() && rollback.resident_payload_bytes()==8,"oversized bypass preserves cache");
 r=rollback.access(4,0,1,1,2);
 check(!r.admitted && r.evicted.empty(),"empty partition bypasses");

 PredictionCache aging(1,4,100,BudgetMode::PayloadOnly);
 aging.access(0,1,1,1,1);
 r=aging.access(1,1,0.5,1,101);
 check(!r.admitted,"equal aged score rejects candidate first");
 r=aging.access(1,1,0.5,1,102);
 check(r.admitted && r.evicted[0]==0,"aging lowers untouched resident priority");
 check(aging.access(1,1,0.125,1,103).hit,"hit refreshes prediction");
 check(aging.access(2,1,0.25,1,103).admitted,"hit refresh can lower priority");

 PredictionCache ties(2,5,100,BudgetMode::PayloadOnly);
 ties.access(2,1,1,1,1);
 ties.access(1,1,0.5,1,101); // older p2 has decayed to equal priority
 r=ties.access(3,1,1,1,101);
 check(r.evicted.size()==1 && r.evicted[0]==2,"equal residents evict older last-query first");
 ties.reset(); ties.access(2,1,1,1,1); ties.access(1,1,1,1,1);
 r=ties.access(3,1,1,2,1);
 check(r.evicted.size()==1 && r.evicted[0]==1,"same-query resident ties evict smaller ID");
 ties.reset();
 check(ties.resident_payload_bytes()==0 && ties.access(1,1,1,1,1).admitted,"reset clears membership and clock");

 PredictionCache zeros(1,4,100,BudgetMode::PayloadOnly);
 zeros.access(0,1,0,1,1);
 check(!zeros.access(1,1,1,0,200).admitted,"all zero priorities tie regardless of age");
 check(zeros.access(1,1,std::numeric_limits<double>::denorm_min(),std::numeric_limits<double>::denorm_min(),201).admitted,
       "positive tiny priority beats zero without product underflow");
 PredictionCache extremes(1,4,100,BudgetMode::PayloadOnly);
 extremes.access(0,1,1,1,1);
 check(extremes.access(1,1,0.5,1,std::numeric_limits<std::uint64_t>::max()).admitted,"large query clock preserves aging comparison");
 check(!extremes.access(2,1,0.25,1,std::numeric_limits<std::uint64_t>::max()).admitted,"large same-query clock preserves score ordering");
 const auto metadata=PredictionCache::metadata_bytes_for(8);
 PredictionCache bounded(metadata+10,8);
 check(bounded.payload_capacity_bytes()==10 && bounded.total_resident_bytes()==metadata,"reserved metadata reduces payload capacity");
 bounded.access(0,10,1,1,1);
 check(bounded.total_resident_bytes()==metadata+10,"total memory includes payload");
 PredictionCache metadata_only(metadata,8);
 check(!metadata_only.access(0,1,1,1,1).admitted,"metadata-only cache cannot admit");
 std::cout << "Prediction cache working slice passed\n";
}
