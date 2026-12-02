#pragma once
#include <nlohmann/json.hpp>
#include <bit>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>
using json = nlohmann::json;
namespace fs = std::filesystem;
std::string sha256(const std::vector<unsigned char>& bytes);
std::vector<unsigned char> read_bytes(const fs::path& path);
json manifest(const fs::path& path);
template<class T> std::vector<T> array(const fs::path& root,const json& entry,const std::string& dtype) {
    if(std::endian::native!=std::endian::little) throw std::invalid_argument("Big-endian host not yet supported");
    if(entry.at("dtype")!=dtype) throw std::invalid_argument("Array dtype mismatch");
    size_t count=1;
    for(const auto& dim:entry.at("shape")) {
        auto n=dim.get<size_t>();
        if(n && count>std::numeric_limits<size_t>::max()/n) throw std::invalid_argument("Array shape overflow");
        count*=n;
    }
    auto data=read_bytes(root/entry.at("path").get<std::string>());
    if(count>std::numeric_limits<size_t>::max()/sizeof(T) || data.size()!=count*sizeof(T))
        throw std::invalid_argument("Array length mismatch");
    std::vector<T> out(count);
    if(!data.empty()) std::memcpy(out.data(),data.data(),data.size());
    return out;
}
