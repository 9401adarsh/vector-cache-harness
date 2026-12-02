#include "vector_cache_harness/tree_model.hpp"
#include <cmath>

namespace {
std::size_t index_value(const json& value) {
    if(!value.is_number_integer() || (value.is_number_integer() && !value.is_number_unsigned() && value.get<std::int64_t>()<0))
        throw std::invalid_argument("Tree index must be a nonnegative integer");
    const auto number=value.get<std::uint64_t>();
    if(number>std::numeric_limits<std::size_t>::max()) throw std::invalid_argument("Tree index exceeds addressable size");
    return static_cast<std::size_t>(number);
}
double finite_number(const json& value) {
    if(!value.is_number()) throw std::invalid_argument("Tree parameter must be numeric");
    const auto number=value.get<double>();
    if(!std::isfinite(number)) throw std::invalid_argument("Nonfinite tree parameter");
    return number;
}
}
namespace vector_cache_harness {
TreeModel::TreeModel(const fs::path& path,const std::string& index_id,const std::string& config_sha256) {
    const auto model=json::parse(read_bytes(path));
    const std::vector<std::string> names={"unseen","log_recency","log_prior_count","log_count_short","log_count_medium","log_count_long","log_payload_bytes","log_canonical_fetch_ms","probe_rank","mean_previous_rank","relative_centroid_distance","mean_previous_distance","coaccess_mean","coaccess_max","spatial_activity"};
    if(model.at("schema_version")!=1 || model.at("model_family")!="hist_gradient_boosting" || model.at("feature_schema")!="h1_features_v1")
        throw std::invalid_argument("Unsupported tree model schema");
    const auto selected=model.at("feature_names").get<std::vector<std::string>>();
    feature_count_=selected.size();
    if((feature_count_!=8 && feature_count_!=15) || selected!=std::vector<std::string>(names.begin(),names.begin()+feature_count_))
        throw std::invalid_argument("Unsupported tree feature ordering");
    if(model.at("transforms").get<std::vector<std::string>>()!=std::vector<std::string>(feature_count_,"already_applied"))
        throw std::invalid_argument("Tree features must already be transformed");
    const auto& provenance=model.at("training_provenance");
    if(provenance.at("index_id")!=index_id || provenance.at("feature_config_sha256")!=config_sha256)
        throw std::invalid_argument("Tree index/feature configuration mismatch");
    baseline_=finite_number(model.at("baseline_logit"));
    const auto& trees=model.at("trees");
    if(!trees.is_array()) throw std::invalid_argument("Trees must be an array");
    tree_count_=trees.size();
    for(const auto& tree:trees) {
        const auto& nodes=tree.at("nodes");
        if(!nodes.is_array() || nodes.empty()) throw std::invalid_argument("Each tree needs a root node");
        if(nodes.size()>std::numeric_limits<std::size_t>::max()-node_count_) throw std::overflow_error("Tree node count overflow");
        node_count_+=nodes.size();
    }
    if(node_count_>std::numeric_limits<std::size_t>::max()/sizeof(Node) || tree_count_>std::numeric_limits<std::size_t>::max()/sizeof(std::size_t))
        throw std::overflow_error("Tree arrays exceed addressable storage");
    // Check total metadata arithmetic before reserving any model storage.
    (void)metadata_bytes();
    if(node_count_) nodes_=std::make_unique<Node[]>(node_count_);
    if(tree_count_) roots_=std::make_unique<std::size_t[]>(tree_count_);
    std::size_t base=0,t=0;
    for(const auto& tree:trees) {
        roots_[t++]=base;
        const auto& source=tree.at("nodes");
        const auto size=source.size();
        for(std::size_t i=0;i<size;++i) {
            const auto& input=source[i];
            auto& node=nodes_[base+i];
            if(input.contains("is_categorical") && input.at("is_categorical").get<bool>())
                throw std::invalid_argument("Categorical tree splits are not supported");
            node.value=finite_number(input.at("value"));
            node.threshold=finite_number(input.at("num_threshold"));
            node.leaf=input.at("is_leaf").get<bool>();
            node.feature=index_value(input.at("feature_idx"));
            const auto left=index_value(input.at("left")),right=index_value(input.at("right"));
            if(!node.leaf) {
                if(node.feature>=feature_count_ || left>=size || right>=size || left==right)
                    throw std::invalid_argument("Invalid tree feature/children");
                node.left=base+left;node.right=base+right;
            }
        }
        // Every node must have exactly one root path. Repeated visits reject both cycles and shared children.
        std::vector<std::uint8_t> visited(size,0);
        std::vector<std::size_t> pending{0};
        std::size_t reached=0;
        while(!pending.empty()) {
            const auto local=pending.back();pending.pop_back();
            if(visited[local]) throw std::invalid_argument("Tree contains a cycle or shared child");
            visited[local]=1;++reached;
            const auto& node=nodes_[base+local];
            if(!node.leaf) {
                pending.push_back(node.right-base);pending.push_back(node.left-base);
            }
        }
        if(reached!=size) throw std::invalid_argument("Tree contains unreachable nodes");
        base+=size;
    }
}
double TreeModel::probability(std::span<const double> features) const {
    if(features.size()<feature_count_) throw std::invalid_argument("Too few tree features");
    for(std::size_t i=0;i<feature_count_;++i)
        if(!std::isfinite(features[i])) throw std::invalid_argument("Nonfinite tree feature");
    double logit=baseline_;
    for(std::size_t t=0;t<tree_count_;++t) {
        auto position=roots_[t];
        while(!nodes_[position].leaf) {
            const auto& node=nodes_[position];
            position=features[node.feature]<=node.threshold?node.left:node.right;
        }
        logit+=nodes_[position].value;
        if(!std::isfinite(logit)) throw std::overflow_error("Nonfinite tree inference logit");
    }
    if(logit>=0) return 1.0/(1.0+std::exp(-logit));
    const auto exponential=std::exp(logit);return exponential/(1.0+exponential);
}
std::uint64_t TreeModel::metadata_bytes() const {
    constexpr auto limit=std::numeric_limits<std::uint64_t>::max();
    if(node_count_>(limit-sizeof(*this))/sizeof(Node)) throw std::overflow_error("Tree metadata overflow");
    const auto base=sizeof(*this)+std::uint64_t(node_count_)*sizeof(Node);
    if(tree_count_>(limit-base)/sizeof(std::size_t)) throw std::overflow_error("Tree metadata overflow");
    return base+std::uint64_t(tree_count_)*sizeof(std::size_t);
}
}
