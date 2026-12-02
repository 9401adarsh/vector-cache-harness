#include "vector_cache_harness/artifact_io.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <sys/utsname.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#ifndef H1_BUILD_TYPE
#define H1_BUILD_TYPE "unspecified"
#endif

namespace {
std::string trimmed(std::string value) {
    const auto first=value.find_first_not_of(" \t\r\n");
    if (first==std::string::npos) return {};
    return value.substr(first,value.find_last_not_of(" \t\r\n")-first+1);
}
std::string cpu_model() {
#if defined(__APPLE__)
    std::size_t size=0;
    if (sysctlbyname("machdep.cpu.brand_string",nullptr,&size,nullptr,0)==0 && size) {
        std::vector<char> value(size);
        if (sysctlbyname("machdep.cpu.brand_string",value.data(),&size,nullptr,0)==0) {
            while (size && value[size-1]=='\0') --size;
            const auto model=trimmed(std::string(value.data(),size));
            if (!model.empty()) return model;
        }
    }
#elif defined(__linux__)
    std::ifstream input("/proc/cpuinfo");
    std::string line;
    while (std::getline(input,line)) {
        const auto colon=line.find(':');
        if (colon==std::string::npos) continue;
        const auto key=trimmed(line.substr(0,colon));
        if (key=="model name" || key=="Hardware" || key=="Processor") {
            const auto value=trimmed(line.substr(colon+1));
            if (!value.empty()) return value;
        }
    }
#endif
    return "unavailable";
}
json producer_identity(const char* executable) {
    const auto binary=fs::canonical(executable);
    utsname host{};
    if (uname(&host)!=0) throw std::runtime_error("Cannot identify benchmark host");
    json producer={{"binary_sha256",sha256(read_bytes(binary))},{"compiler",__VERSION__},
        {"build_type",H1_BUILD_TYPE},{"system",host.sysname},{"release",host.release},
        {"machine",host.machine},{"cpu_model",cpu_model()},{"cmake_cache_sha256",nullptr}};
    const auto cache=binary.parent_path()/"CMakeCache.txt";
    if (fs::exists(cache)) producer["cmake_cache_sha256"]=sha256(read_bytes(cache));
    return producer;
}
std::uint64_t positive(const json& config, const char* key, std::uint64_t fallback) {
    if (!config.contains(key)) return fallback;
    const auto& value=config.at(key);
    if (!value.is_number_unsigned() && !(value.is_number_integer() && value.get<std::int64_t>()>0))
        throw std::invalid_argument(std::string(key)+" must be a positive integer");
    const auto number=value.get<std::uint64_t>();
    if (!number) throw std::invalid_argument(std::string(key)+" must be positive");
    return number;
}
std::size_t checked_product(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b) throw std::overflow_error("Scan size overflow");
    return a*b;
}
std::pair<std::size_t,std::size_t> matrix_shape(const json& entry) {
    const auto& shape=entry.at("shape");
    if (entry.at("dtype")!="<f4" || shape.size()!=2) throw std::invalid_argument("Expected float32 matrix");
    const auto rows=shape.at(0).get<std::size_t>(), dims=shape.at(1).get<std::size_t>();
    if (!rows || !dims || checked_product(checked_product(rows,dims),sizeof(float))!=entry.at("bytes").get<std::size_t>())
        throw std::invalid_argument("Invalid matrix shape/bytes");
    return {rows,dims};
}
void read_floats(std::ifstream& file, std::size_t offset, float* destination,std::size_t count) {
    const auto bytes=checked_product(count,sizeof(float));
    const auto start=checked_product(offset,sizeof(float));
    if (bytes>std::size_t(std::numeric_limits<std::streamsize>::max()) || start>std::size_t(std::numeric_limits<std::streamoff>::max()))
        throw std::overflow_error("Scan file range overflow");
    file.seekg(static_cast<std::streamoff>(start));
    file.read(reinterpret_cast<char*>(destination),static_cast<std::streamsize>(bytes));
    if (!file) throw std::runtime_error("Cannot read scan vectors");
    for (std::size_t i=0;i<count;++i)
        if (!std::isfinite(destination[i])) throw std::invalid_argument("Nonfinite scan vector");
}
std::uint64_t thread_ns() {
    timespec time{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&time)!=0) throw std::runtime_error("Thread CPU clock unavailable");
    if (time.tv_sec<0 || std::uint64_t(time.tv_sec)>(std::numeric_limits<std::uint64_t>::max()-time.tv_nsec)/1000000000ULL)
        throw std::overflow_error("Thread CPU clock overflow");
    return std::uint64_t(time.tv_sec)*1000000000ULL+std::uint64_t(time.tv_nsec);
}
// Float32 sequential accumulation, then double checksum; no top-k, IVF routing, or I/O.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
double scan_kernel(const float* database,const float* queries,std::size_t rows,std::size_t count,std::size_t dims) {
    double checksum=0;
    for (std::size_t q=0;q<count;++q)
        for (std::size_t row=0;row<rows;++row) {
            float distance=0;
            for (std::size_t d=0;d<dims;++d) {
                const float delta=queries[q*dims+d]-database[row*dims+d];
                distance+=delta*delta;
            }
            checksum+=distance;
        }
    return checksum;
}
double median(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    const auto middle=values.size()/2;
    return values.size()%2 ? values[middle] : values[middle-1]/2+values[middle]/2;
}
}

int main(int argc,char** argv) {
    try {
        if (argc!=9) throw std::invalid_argument("Usage: harness-scan-benchmark --index INDEX --query-pools POOLS --config CONFIG --output NEWDIR");
        std::map<std::string,fs::path> args;
        for (int i=1;i<argc;i+=2) {
            const std::string key=argv[i];
            if ((key!="--index" && key!="--query-pools" && key!="--config" && key!="--output") || !args.emplace(key,argv[i+1]).second)
                throw std::invalid_argument("Unknown or duplicate argument");
        }
        if (std::endian::native!=std::endian::little) throw std::invalid_argument("Big-endian host not supported");
        if (fs::exists(args.at("--output"))) throw std::invalid_argument("Output directory already exists");
        const auto config_bytes=read_bytes(args.at("--config"));
        const auto config=json::parse(config_bytes);
        const auto producer=producer_identity(argv[0]); // Snapshot before any timed work.
        const auto query_count=positive(config,"query_count",8);
        const auto max_vectors=positive(config,"max_vectors",65536);
        const auto repetitions=positive(config,"repetitions",7);
        const auto warmup=positive(config,"warmup_repetitions",1);
        const auto index_path=args.at("--index"), pools_path=args.at("--query-pools");
        const auto index=manifest(index_path), pools=manifest(pools_path);
        const auto prepared_path=index_path.parent_path()/index.at("settings").at("prepared_manifest").get<std::string>();
        const auto prepared=manifest(prepared_path);
        if (index.at("kind")!="index" || prepared.at("kind")!="prepared" || pools.at("kind")!="query_pools" ||
            index.at("settings").at("metric")!="squared_l2" || prepared.at("settings").at("metric")!="squared_l2" ||
            index.at("parents").at("prepared")!=prepared.at("artifact_id") || pools.at("parents").at("prepared")!=prepared.at("artifact_id"))
            throw std::invalid_argument("Incompatible benchmark artifacts");
        const auto& files=prepared.at("files");
        const auto [dbrows,dimension]=matrix_shape(files.at("database"));
        const auto [query_rows,query_dimension]=matrix_shape(files.at("queries"));
        if (query_dimension!=dimension) throw std::invalid_argument("Query/database dimension mismatch");
        const auto ids=array<std::uint64_t>(prepared_path.parent_path(),files.at("query_ids"),"<u8");
        const auto train=array<std::uint64_t>(pools_path.parent_path(),pools.at("files").at("train"),"<u8");
        if (ids.size()!=query_rows || query_count>train.size()) throw std::invalid_argument("Query count/IDs mismatch");
        std::unordered_map<std::uint64_t,std::size_t> positions;
        for (std::size_t i=0;i<ids.size();++i)
            if (!positions.emplace(ids[i],i).second) throw std::invalid_argument("Duplicate original query ID");
        std::unordered_set<std::uint64_t> selected_ids;
        const auto sampled_vectors=std::min<std::uint64_t>(max_vectors,dbrows);
        const auto distances=checked_product(static_cast<std::size_t>(query_count),sampled_vectors);
        std::vector<float> database(checked_product(sampled_vectors,dimension));
        std::vector<float> queries(checked_product(query_count,dimension));
        std::ifstream database_file(prepared_path.parent_path()/files.at("database").at("path").get<std::string>(),std::ios::binary);
        read_floats(database_file,0,database.data(),database.size());
        std::ifstream query_file(prepared_path.parent_path()/files.at("queries").at("path").get<std::string>(),std::ios::binary);
        json selected=json::array();
        for (std::size_t q=0;q<query_count;++q) {
            if (!selected_ids.insert(train[q]).second) throw std::invalid_argument("Duplicate training query");
            const auto found=positions.find(train[q]);
            if (found==positions.end()) throw std::invalid_argument("Training query ID absent from prepared source");
            read_floats(query_file,checked_product(found->second,dimension),queries.data()+q*dimension,dimension);
            selected.push_back(train[q]);
        }
        // Warmups touch every packed float. Volatile indirect call prevents loop hoisting.
        double (*volatile kernel)(const float*,const float*,std::size_t,std::size_t,std::size_t)=scan_kernel;
        double checksum=0;
        for (std::uint64_t rep=0;rep<warmup;++rep) {
            const auto value=kernel(database.data(),queries.data(),sampled_vectors,query_count,dimension);
            if (!std::isfinite(value) || (rep && value!=checksum)) throw std::runtime_error("Nonfinite or unstable distance checksum");
            checksum=value;
        }
        json samples=json::array();
        std::vector<double> cpu_samples,wall_samples;
        for (std::uint64_t rep=0;rep<repetitions;++rep) {
            const auto wall_start=std::chrono::steady_clock::now();
            const auto cpu_start=thread_ns();
#if defined(__clang__) || defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
            const auto value=kernel(database.data(),queries.data(),sampled_vectors,query_count,dimension);
#if defined(__clang__) || defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
            const auto cpu_elapsed=thread_ns()-cpu_start;
            const auto wall_elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-wall_start).count();
            if (!std::isfinite(value) || value!=checksum) throw std::runtime_error("Nonfinite or unstable distance checksum");
            const auto cpu_per_vector=double(cpu_elapsed)/distances, wall_per_vector=double(wall_elapsed)/distances;
            samples.push_back({{"cpu_ns",cpu_elapsed},{"wall_ns",wall_elapsed},{"cpu_ns_per_vector",cpu_per_vector},{"wall_ns_per_vector",wall_per_vector}});
            cpu_samples.push_back(cpu_per_vector); wall_samples.push_back(wall_per_vector);
        }
        json result={{"producer",producer},{"schema_version",1},{"scope","resident_scan_microbenchmark_not_search_latency"},
            {"metric","squared_l2"},{"dimension",dimension},{"index_id",index.at("artifact_id")},
            {"prepared_id",prepared.at("artifact_id")},{"query_pools_id",pools.at("artifact_id")},
            {"config_sha256",sha256(config_bytes)},{"threads",1},{"query_count",query_count},
            {"training_query_ids",selected},{"sampled_vectors",sampled_vectors},{"database_selection","first_rows_original_order"},
            {"repetitions",repetitions},{"warmup_repetitions",warmup},{"distances_per_repetition",distances},
            {"checksum",checksum},{"samples",samples},{"median_cpu_ns_per_vector",median(cpu_samples)},
            {"median_wall_ns_per_vector",median(wall_samples)},
            {"denominator","query_vector_distances"},{"kernel","sequential_float32_squared_l2_double_checksum"},
            {"excludes","artifact_loading_packing_io_routing_topk_policy"},
            {"extrapolation","applying_per_vector_time_to_other_scans_is_a_model_assumption"}};
        if (!fs::create_directories(args.at("--output"))) throw std::runtime_error("Cannot create new output directory");
        std::ofstream saved_config(args.at("--output")/"config.json",std::ios::binary);
        saved_config.write(reinterpret_cast<const char*>(config_bytes.data()),static_cast<std::streamsize>(config_bytes.size()));
        saved_config.close();
        if (!saved_config) throw std::runtime_error("Cannot save benchmark config");
        std::ofstream out(args.at("--output")/"scan-benchmark.json");
        out << result.dump(2) << '\n';
        out.close();
        if (!out) throw std::runtime_error("Cannot write benchmark result");
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
