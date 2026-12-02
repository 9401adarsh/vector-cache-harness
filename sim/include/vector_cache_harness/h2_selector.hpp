#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vector_cache_harness::h2 {
enum class Strategy { Nearest, Geometric, CostAware };
struct SelectConfig {
    Strategy strategy;
    std::size_t probes;
    double lambda=0,alpha=1,latency_ms=1,bandwidth_mib_s=100,scan_ns_per_vector=0;
};
// One common fixed workspace for all strategies. The returned span is borrowed
// until the next select call; selection allocates no storage.
class ProbeSelector {
public:
    explicit ProbeSelector(std::size_t partitions);
    std::span<const std::uint32_t> select(std::span<const double> distances,
        std::span<const std::uint64_t> payloads,std::span<const std::uint64_t> counts,
        std::span<const std::uint8_t> resident,const SelectConfig& config);
    std::uint64_t metadata_bytes() const;
private:
    std::vector<std::uint32_t> ranked_,candidates_,selected_;
    std::vector<double> costs_,scores_;
};
}
