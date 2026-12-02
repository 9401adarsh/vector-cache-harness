#include "vector_cache_harness/h2_scan.hpp"
#include <algorithm>
#include <cstdlib>
#include <new>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
using namespace vector_cache_harness::h2;
static bool audit_allocations=false;
static std::size_t allocation_count=0;
void* operator new(std::size_t size) {
 if(audit_allocations) ++allocation_count;
 if(void* p=std::malloc(size?size:1)) return p;
 throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void* pointer) noexcept { ::operator delete(pointer); }

void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
void equal(const std::vector<Neighbor>& a,const std::vector<Neighbor>& b) {
 check(a.size()==b.size(),"top-k result length differs");
 for(std::size_t i=0;i<a.size();++i)
  check(a[i].id==b[i].id && a[i].distance==b[i].distance,"distance/original-ID order differs");
}
int main() {
 const std::vector<float> data={-1,0, 1,0, 0,2, 0,-2, 3,4, -3,-4, 0,0, 5,0, 0,5, -5,0, 0,-5, 2,2, -2,2, 2,-2, -2,-2};
 const std::vector<std::uint64_t> ids={90,10,80,20,70,30,1000,60,40,50,5,45,35,25,15};
 const std::vector<float> query={0,0};
 const std::vector<std::vector<std::uint64_t>> members={{0,2,4,6,8,10,12,14},{},{1,3},{5,7,9,11,13}};
 std::vector<std::vector<Neighbor>> tables;
 for(const auto& rows:members) tables.push_back(scan_partition(data,ids,rows,2,query));
 check(tables[1].empty(),"empty partition must return no neighbors");
 std::vector<Neighbor> brute;
 for(std::size_t row=0;row<ids.size();++row) {
  const double x=data[row*2],y=data[row*2+1];
  brute.push_back({x*x+y*y,ids[row]});
 }
 std::sort(brute.begin(),brute.end(),[](const Neighbor& a,const Neighbor& b){return a.distance<b.distance || (a.distance==b.distance && a.id<b.id);});
 brute.resize(10);
 const std::array<std::uint32_t,4> all={3,1,0,2};
 equal(merge_topk(tables,all),brute);
 check(brute[1].id==10 && brute[2].id==90,"distance ties must use original IDs");
 const std::array<std::uint32_t,2> partial={0,2};
 std::vector<std::uint64_t> partial_rows=members[0];partial_rows.insert(partial_rows.end(),members[2].begin(),members[2].end());
 equal(merge_topk(tables,partial,4),scan_partition(data,ids,partial_rows,2,query,4));
 check(merge_topk(tables,std::span<const std::uint32_t>{}).empty(),"no selected partitions returns empty");
 const std::vector<float> centers={0,0,3,4,-3,-4};
 const auto distances=centroid_distances(centers,2,query);
 check(distances==std::vector<double>({0,25,25}),"centroid distances must use squared L2");
 std::array<double,3> destination={-1,-1,-1};
 audit_allocations=true;
 centroid_distances(centers,2,query,destination);
 audit_allocations=false;
 check(allocation_count==0,"centroid fill must not allocate temporary storage");
 check(std::equal(destination.begin(),destination.end(),distances.begin()),"centroid fill differs from vector wrapper");
 // Each partition has more than k rows: bounded local truncation must preserve global top-k.
 std::vector<float> large;std::vector<std::uint64_t> original,left,right;
 for(std::uint64_t i=0;i<80;++i) {
  large.push_back(float(int(i)-40)); original.push_back(1000-i);
  (i%2?left:right).push_back(i);
 }
 const std::array<float,1> shifted={0.5f};
 std::vector<std::vector<Neighbor>> truncated={scan_partition(large,original,left,1,shifted,3),scan_partition(large,original,right,1,shifted,3)};
 std::vector<std::uint64_t> every(80);std::iota(every.begin(),every.end(),0);
 const std::array<std::uint32_t,2> both={0,1};
 equal(merge_topk(truncated,both,3),scan_partition(large,original,every,1,shifted,3));
 // Float32 accumulation would lose the final unit; distance accumulation must be float64.
 const std::vector<float> precise={4096,1};const std::array<std::uint64_t,1> one={0};
 check(scan_partition(precise,one,one,2,query)[0].distance==16777217.0,"distance kernel lost float64 precision");
 std::cout << "H2 scan working slice passed\n";
}
