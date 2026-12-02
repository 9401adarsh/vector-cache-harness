#pragma once
#include "vector_cache_harness/artifact_io.hpp"
#include <array>
#include <span>
#include <string>

namespace vector_cache_harness {
// Frozen float64 logistic model; no JSON, strings, or dynamic storage retained.
class LogisticModel {
public:
    LogisticModel(const fs::path& model_path,const std::string& index_id,
                  const std::string& feature_config_sha256);
    double probability(std::span<const double> features) const;
    std::size_t feature_count() const { return feature_count_; }
    std::uint64_t metadata_bytes() const { return sizeof(*this); }
private:
    std::array<double,15> means_{},scales_{},weights_{};
    double intercept_=0;
    std::size_t feature_count_=0;
};
}
