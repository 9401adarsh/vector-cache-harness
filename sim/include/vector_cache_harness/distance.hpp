#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>

namespace vector_cache_harness {
enum class DistanceMetric { SquaredL2, Cosine };
inline DistanceMetric parse_distance_metric(std::string_view name) {
    if(name=="squared_l2") return DistanceMetric::SquaredL2;
    if(name=="cosine") return DistanceMetric::Cosine;
    throw std::invalid_argument("Unsupported distance metric");
}
// Inputs are stored float32 unit vectors. Norm checks use ordered binary64 sums.
// Returns false only for an explicitly allowed all-zero centroid.
inline bool validate_unit_vector(std::span<const float> vector,bool allow_zero=false) {
    double norm=0;
    for(float value:vector) {
        if(!std::isfinite(value)) throw std::invalid_argument("Nonfinite cosine vector");
        norm+=double(value)*double(value);
    }
    if(norm==0 && allow_zero) return false;
    if(norm==0 || !std::isfinite(norm) || std::abs(norm-1.0)>1e-5)
        throw std::invalid_argument("Cosine requires nonzero unit-normalized vectors");
    return true;
}
// No fused multiply-add: callers compile with -ffp-contract=off.
inline double ordered_cosine_distance(std::span<const float> a,std::span<const float> b) {
    if(a.size()!=b.size()) throw std::invalid_argument("Cosine shape mismatch");
    double dot=0;
    for(std::size_t d=0;d<a.size();++d) dot+=double(a[d])*double(b[d]);
    if(!std::isfinite(dot)) throw std::invalid_argument("Nonfinite cosine dot product");
    return std::clamp(1.0-dot,0.0,2.0);
}
}
