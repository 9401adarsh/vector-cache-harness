#pragma once
#include "vector_cache_harness/artifact_io.hpp"
#include "vector_cache_harness/distance.hpp"
#include <array>
#include <span>

namespace vector_cache_harness {
struct FeatureConfig {
    std::uint64_t profile_query_events=2000;
    std::array<std::size_t,3> windows{10,100,1000};
    std::size_t activity_window=100, previous_accesses=4, partner_capacity=16, spatial_neighbors=8;
    double epsilon=1e-12;
};
struct Probe { std::uint32_t partition_id; std::uint32_t rank; double distance; };
struct FeatureRow { std::uint32_t partition_id; std::array<double,15> values; };
// All returned rows describe pre-query history; state updates atomically at query boundary.
// The borrowed output remains valid until the next process_query/reset.
class FeatureEngine {
public:
    FeatureEngine(std::vector<std::uint64_t> payloads, const std::vector<float>& centroids,
                  std::size_t dimensions, FeatureConfig config, bool history_only=false,
                  DistanceMetric metric=DistanceMetric::SquaredL2, bool geometry_only=false);
    std::span<const FeatureRow> process_query(std::span<const Probe> probes);
    void reset();
    std::uint64_t metadata_bytes() const;
    std::uint64_t query_position() const { return completed_; }
private:
    struct Partner { std::uint32_t id; std::uint64_t last; };
    FeatureConfig config_;
    bool history_only_, geometry_only_;
    std::size_t partitions_, history_length_;
    std::uint64_t completed_=0;
    std::vector<std::uint64_t> payloads_, total_, last_;
    std::vector<std::uint32_t> counts_, neighbors_;
    std::vector<std::uint8_t> history_, current_;
    std::vector<double> ranks_, gaps_;
    std::vector<Partner> partners_, partner_scratch_;
    std::vector<FeatureRow> output_;
    double activity(std::uint32_t id) const;
};
}
json export_features(const fs::path& config_path,const fs::path& index_path,
                     const fs::path& trace_path,const fs::path& output_dir);
