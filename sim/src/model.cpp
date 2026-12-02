#include "vector_cache_harness/model.hpp"
#include <cmath>

namespace vector_cache_harness {
LogisticModel::LogisticModel(const fs::path& path,const std::string& index_id,
                             const std::string& feature_config_sha256) {
    const auto model=json::parse(read_bytes(path));
    const std::vector<std::string> names={"unseen","log_recency","log_prior_count","log_count_short","log_count_medium","log_count_long","log_payload_bytes","log_canonical_fetch_ms","probe_rank","mean_previous_rank","relative_centroid_distance","mean_previous_distance","coaccess_mean","coaccess_max","spatial_activity"};
    if(model.at("schema_version")!=1 || model.at("feature_schema")!="h1_features_v1")
        throw std::invalid_argument("Unsupported model schema");
    const auto selected=model.at("feature_names").get<std::vector<std::string>>();
    feature_count_=selected.size();
    if((feature_count_!=8 && feature_count_!=12 && feature_count_!=15) ||
       selected!=std::vector<std::string>(names.begin(),names.begin()+feature_count_))
        throw std::invalid_argument("Unsupported model feature ordering");
    if(model.at("transforms").get<std::vector<std::string>>()!=std::vector<std::string>(feature_count_,"already_applied"))
        throw std::invalid_argument("Model features must already be transformed");
    const auto& provenance=model.at("training_provenance");
    if(provenance.at("index_id")!=index_id || provenance.at("feature_config_sha256")!=feature_config_sha256)
        throw std::invalid_argument("Model index/feature configuration mismatch");
    const auto load=[&](const char* name,std::array<double,15>& target) {
        const auto values=model.at(name).get<std::vector<double>>();
        if(values.size()!=feature_count_) throw std::invalid_argument("Model parameter lengths differ");
        for(std::size_t i=0;i<feature_count_;++i) {
            if(!std::isfinite(values[i])) throw std::invalid_argument("Nonfinite model parameter");
            target[i]=values[i];
        }
    };
    load("means",means_);load("scales",scales_);load("weights",weights_);
    for(std::size_t i=0;i<feature_count_;++i)
        if(scales_[i]<=0) throw std::invalid_argument("Model scales must be positive");
    intercept_=model.at("intercept").get<double>();
    if(!std::isfinite(intercept_)) throw std::invalid_argument("Nonfinite model intercept");
}
double LogisticModel::probability(std::span<const double> features) const {
    if(features.size()<feature_count_) throw std::invalid_argument("Too few model features");
    double z=intercept_;
    for(std::size_t i=0;i<feature_count_;++i) {
        if(!std::isfinite(features[i])) throw std::invalid_argument("Nonfinite model feature");
        z+=weights_[i]*((features[i]-means_[i])/scales_[i]);
    }
    if(!std::isfinite(z)) throw std::overflow_error("Nonfinite inference logit");
    if(z>=0) return 1.0/(1.0+std::exp(-z));
    const auto e=std::exp(z);return e/(1.0+e);
}
}
