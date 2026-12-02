#pragma once
#include "vector_cache_harness/artifact_io.hpp"
#include <memory>
#include <span>
#include <string>

namespace vector_cache_harness {
// Numeric HGB trees with learning-rate scaling already applied to leaf values.
// Parsing storage is released after construction; inference never allocates.
class TreeModel {
public:
    TreeModel(const fs::path& model_path,const std::string& index_id,
              const std::string& feature_config_sha256);
    double probability(std::span<const double> features) const;
    std::size_t feature_count() const { return feature_count_; }
    std::uint64_t metadata_bytes() const;
private:
    struct Node {
        double value=0;
        double threshold=0;
        std::size_t left=0,right=0,feature=0;
        bool leaf=false;
    };
    std::unique_ptr<Node[]> nodes_;
    std::unique_ptr<std::size_t[]> roots_;
    std::size_t node_count_=0,tree_count_=0,feature_count_=0;
    double baseline_=0;
};
}
