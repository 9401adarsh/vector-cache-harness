#include "vector_cache_harness/artifact_io.hpp"
#include <openssl/evp.h>
#include <fstream>
#include <iomanip>
#include <sstream>
std::string sha256(const std::vector<unsigned char>& bytes) {
    unsigned char out[EVP_MAX_MD_SIZE]; unsigned int length=0;
    if (EVP_Digest(bytes.data(), bytes.size(), out, &length, EVP_sha256(), nullptr)!=1)
        throw std::runtime_error("SHA-256 failed");
    std::ostringstream s;
    for(unsigned int i=0;i<length;++i) s << std::hex << std::setw(2) << std::setfill('0') << unsigned(out[i]);
    return s.str();
}
std::vector<unsigned char> read_bytes(const fs::path& path) {
    std::ifstream f(path,std::ios::binary);
    if(!f) throw std::invalid_argument("Cannot open " + path.string());
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}
json manifest(const fs::path& path) {
    auto bytes=read_bytes(path); auto m=json::parse(bytes);
    if(m.at("schema_version")!=1) throw std::invalid_argument("Unsupported manifest version");
    auto body=m; body.erase("artifact_id"); auto canonical=body.dump();
    std::vector<unsigned char> encoded(canonical.begin(),canonical.end());
    if(sha256(encoded)!=m.at("artifact_id").get<std::string>()) throw std::invalid_argument("Manifest identity mismatch");
    for(const auto& entry:m.at("files")) {
        auto data=read_bytes(path.parent_path()/entry.at("path").get<std::string>());
        if(data.size()!=entry.at("bytes").get<size_t>() || sha256(data)!=entry.at("sha256").get<std::string>())
            throw std::invalid_argument("Artifact size/hash mismatch");
    }
    return m;
}
