#include "vector_cache_harness/h2_selector.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <new>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace { bool tracking=false;std::size_t calls=0,bytes=0; }
void* operator new(std::size_t size) {
    if(tracking) {++calls;bytes+=size;}
    if(auto* p=std::malloc(size?size:1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept {std::free(p);}
void* operator new[](std::size_t size) {return ::operator new(size);}
void operator delete[](void* p) noexcept {::operator delete(p);}
void operator delete(void* p,std::size_t) noexcept {::operator delete(p);}
void operator delete[](void* p,std::size_t) noexcept {::operator delete(p);}
using namespace vector_cache_harness::h2;
void check(bool ok,const char* message) {if(!ok) throw std::runtime_error(message);}
void equal(std::span<const std::uint32_t> actual,std::initializer_list<std::uint32_t> expected,const char* message) {
    check(std::equal(actual.begin(),actual.end(),expected.begin(),expected.end()),message);
}
int main() {
    tracking=true;
    ProbeSelector selector(5);
    tracking=false;
    check(selector.metadata_bytes()==sizeof(selector)+bytes,"Metadata must charge actual allocated workspace");
    std::vector<double> d={0,1,2,3,4};
    std::vector<std::uint64_t> payloads(5,1048576),counts(5,100);
    std::vector<std::uint8_t> resident={0,0,1,1,1};
    SelectConfig config{Strategy::CostAware,2};config.lambda=2;
    equal(selector.select(d,payloads,counts,resident,config),{0,2},"Cached candidate must substitute while retaining nearest");
    config.lambda=0;
    equal(selector.select(d,payloads,counts,resident,config),{0,1},"Zero lambda must select exact nearest");
    config.strategy=Strategy::Geometric;config.probes=4;config.alpha=2;
    d={0,0,1,2,3};
    equal(selector.select(d,payloads,counts,resident,config),{0,1},"Zero nearest distance retains exact-zero probes only");
    d={2,3,4,5,6};
    equal(selector.select(d,payloads,counts,resident,config),{0,1,2},"Geometric cutoff is inclusive");
    config.strategy=Strategy::CostAware;config.probes=3;config.lambda=10;
    d={1,1,1,1,1};resident={0,0,0,0,0};
    equal(selector.select(d,payloads,counts,resident,config),{0,1,2},"Zero normalization ranges retain ID tie order");
    resident={0,0,1,1,1};
    equal(selector.select(d,payloads,counts,resident,config),{0,2,3},"Nearest remains even when every alternative is cheaper");
    config.probes=2;config.scan_ns_per_vector=1000000;
    d={0,1,2,3,4};resident={0,1,1,1,1};counts={100,100,0,100,100};payloads[2]=0;
    equal(selector.select(d,payloads,counts,resident,config),{0,2},"Empty candidate costs zero; resident scans still cost work");

    constexpr std::size_t K=64;
    ProbeSelector many(K);
    std::vector<double> distances(K);
    std::vector<std::uint64_t> sizes(K,12),vectors(K,1);
    std::vector<std::uint8_t> cached(K,0);
    std::vector<std::uint32_t> expected(K);std::iota(expected.begin(),expected.end(),0);
    std::uint32_t state=19;
    for(int trial=0;trial<100;++trial) {
        for(std::size_t p=0;p<K;++p) {state=state*1664525U+1013904223U;distances[p]=state%7;cached[p]=state%2;}
        std::sort(expected.begin(),expected.end(),[&](auto a,auto b) {return distances[a]!=distances[b]?distances[a]<distances[b]:a<b;});
        for(const auto strategy:{Strategy::Nearest,Strategy::CostAware}) {
            SelectConfig c{strategy,std::size_t(1+trial%64)};
            const auto before=calls;
            tracking=true;
            const auto output=many.select(distances,sizes,vectors,cached,c);
            tracking=false;
            check(calls==before,"Selector must not allocate during selection");
            check(std::equal(output.begin(),output.end(),expected.begin(),expected.begin()+c.probes),"Random zero-lambda ordering differs from nearest");
        }
    }
    // Candidate window is bounded at nearest 32 for m=2; cheaper distant entries stay excluded.
    for(std::size_t i=0;i<K;++i) {distances[i]=i;cached[i]=i>=32;}
    SelectConfig limited{Strategy::CostAware,2};limited.lambda=100;
    equal(many.select(distances,sizes,vectors,cached,limited),{0,1},"Candidate window must exclude distant cache hits");
    // Out-of-pool extremes must not change either normalization range.
    for(std::size_t i=0;i<K;++i) {distances[i]=i;sizes[i]=1048576;cached[i]=0;}
    cached[2]=1;sizes[63]=1000000000000000ULL;
    limited.lambda=0.1;
    equal(many.select(distances,sizes,vectors,cached,limited),{0,2},"Cost normalization must use current candidates only");
    sizes[63]=1048576;distances[63]=10000;limited.lambda=0.02;
    equal(many.select(distances,sizes,vectors,cached,limited),{0,1},"Distance normalization must use current candidates only");
    const auto allocation_count=calls;
    tracking=true;
    many.select(distances,sizes,vectors,cached,limited);
    limited.strategy=Strategy::Geometric;
    many.select(distances,sizes,vectors,cached,limited);
    tracking=false;
    check(calls==allocation_count,"Nonzero-cost and geometric selection must not allocate");
    std::cout<<"H2 selector working slice passed\n";
}
