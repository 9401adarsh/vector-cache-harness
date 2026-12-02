#include "vector_cache_harness/cache/lru.hpp"
#include "vector_cache_harness/cache/tiny_lfu.hpp"
#include "vector_cache_harness/cache/gds.hpp"
#include <cstdlib>
#include <new>
#include <iostream>
static bool tracking=false;
static std::size_t requested=0, calls=0;
void* operator new(std::size_t n) {
    if (tracking) { requested+=n; ++calls; }
    if (auto p=std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
int main() {
    using vector_cache_harness::cache::LruCache;
    tracking=true;
    LruCache c(26000000,64);
    tracking=false;
    const auto allocated=requested, initial_calls=calls;
    if(c.metadata_bytes()!=sizeof(c)+allocated) return 1;
    tracking=true;
    for(unsigned i=0;i<1000;++i) c.access(i%64,1000000);
    c.reset();
    tracking=false;
    if(requested!=allocated || calls!=initial_calls) return 2;
    std::cout << "LRU metadata=" << c.metadata_bytes() << " object=" << sizeof(c)
              << " allocated_arrays=" << allocated << " allocation_calls=" << calls
              << " extra_access_reset_allocations=0\n";
    requested=calls=0;
    tracking=true;
    vector_cache_harness::cache::TinyLfuCache tiny(26000000,64,64,30);
    tracking=false;
    const auto tiny_allocated=requested, tiny_calls=calls;
    if(tiny.metadata_bytes()!=sizeof(tiny)+tiny_allocated) return 3;
    tracking=true;
    for(unsigned i=0;i<1000;++i) tiny.access(i%64,1000000);
    tiny.reset();
    tracking=false;
    if(requested!=tiny_allocated || calls!=tiny_calls) return 4;
    std::cout << "TinyLFU metadata=" << tiny.metadata_bytes() << " object=" << sizeof(tiny)
              << " allocated_arrays=" << tiny_allocated << " allocation_calls=" << tiny_calls
              << " extra_access_reset_allocations=0\n";
    requested=calls=0;
    tracking=true;
    vector_cache_harness::cache::GdsCache gds(26000000,64,1,100);
    tracking=false;
    const auto gds_allocated=requested, gds_calls=calls;
    if(gds.metadata_bytes()!=sizeof(gds)+gds_allocated) return 5;
    tracking=true;
    for(unsigned i=0;i<1000;++i) gds.access(i%64,1000000);
    gds.reset();
    tracking=false;
    if(requested!=gds_allocated || calls!=gds_calls) return 6;
    std::cout << "GDS metadata=" << gds.metadata_bytes() << " object=" << sizeof(gds)
              << " allocated_arrays=" << gds_allocated << " allocation_calls=" << gds_calls
              << " extra_access_reset_allocations=0\n";
}
