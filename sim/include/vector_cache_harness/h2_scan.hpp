#pragma once
#include "vector_cache_harness/distance.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vector_cache_harness::h2 {
struct Neighbor { double distance; std::uint64_t id; };
// Allocation-free fill; output must contain exactly one slot per centroid.
void centroid_distances(std::span<const float> centers,std::size_t dimensions,
                        std::span<const float> query,std::span<double> output,DistanceMetric metric=DistanceMetric::SquaredL2);
std::vector<double> centroid_distances(std::span<const float> centers,std::size_t dimensions,
                                       std::span<const float> query,DistanceMetric metric=DistanceMetric::SquaredL2);
// member_rows indexes database rows; returned IDs come from row_ids, never row positions.
// The index loader establishes unique original IDs and disjoint partition membership.
std::vector<Neighbor> scan_partition(std::span<const float> database,
    std::span<const std::uint64_t> row_ids,std::span<const std::uint64_t> member_rows,
    std::size_t dimensions,std::span<const float> query,std::size_t k=10,DistanceMetric metric=DistanceMetric::SquaredL2);
std::vector<Neighbor> merge_topk(const std::vector<std::vector<Neighbor>>& tables,
    std::span<const std::uint32_t> selected,std::size_t k=10);
} // namespace vector_cache_harness::h2
