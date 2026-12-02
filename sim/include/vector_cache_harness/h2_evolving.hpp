#pragma once
#include "vector_cache_harness/artifact_io.hpp"
#include "vector_cache_harness/distance.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vector_cache_harness::h2 {
struct EvolvingEvent {
    std::uint64_t id, qid;
    std::string split;
    // Source probes are checked by the loader, but never drive evolving caches.
    std::vector<std::uint32_t> probes;
};
struct EvolvingInput {
    std::span<const float> database, queries, centroids;
    std::span<const std::uint64_t> row_ids, query_ids, offsets, members;
    std::span<const std::uint64_t> reference_query_ids, reference_neighbors;
    std::span<const EvolvingEvent> events;
    std::size_t dimensions;
    DistanceMetric metric=DistanceMetric::SquaredL2;
};
// Selection receives only geometry, sizes and each run's own pre-query residency.
// Result tables and exact reference remain private to evaluation.
json run_evolving(const json& config, const EvolvingInput& input, double scan_ns_per_vector);
}
