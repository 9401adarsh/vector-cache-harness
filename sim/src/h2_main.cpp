#include "vector_cache_harness/artifact_io.hpp"
#include "vector_cache_harness/cache/lru.hpp"
#include "vector_cache_harness/h2_scan.hpp"
#include "vector_cache_harness/h2_selector.hpp"
#include "vector_cache_harness/h2_evolving.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <unordered_map>
using u64=std::uint64_t;
using namespace vector_cache_harness;
using namespace vector_cache_harness::h2;
namespace {
void require(bool b,const char* text){if(!b)throw std::invalid_argument(text);}
u64 cpu(){timespec t{};if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))throw std::runtime_error("CPU clock failed");return u64(t.tv_sec)*1000000000ULL+t.tv_nsec;}
u64 number(const std::string& s){u64 v=0;auto[e,c]=std::from_chars(s.data(),s.data()+s.size(),v);require(!s.empty()&&c==std::errc{}&&e==s.data()+s.size(),"Invalid CSV integer");return v;}
std::vector<std::string> fields(std::string s){if(!s.empty()&&s.back()=='\r')s.pop_back();std::vector<std::string> r;size_t p=0;while(true){auto q=s.find(',',p);r.push_back(s.substr(p,q==s.npos?q:q-p));if(q==s.npos)return r;p=q+1;}}
using Event = EvolvingEvent;
std::vector<u64> ids(const std::vector<Neighbor>& a){std::vector<u64>r;for(auto n:a)r.push_back(n.id);return r;}
}
int main(int argc,char**argv){try{
 require(argc==11,"Usage: harness-h2 --config CONFIG --index INDEX --trace TRACE --reference REFERENCE --output NEWDIR");
 std::map<std::string,fs::path>a;for(int i=1;i<argc;i+=2){std::string key=argv[i];require(key=="--config"||key=="--index"||key=="--trace"||key=="--reference"||key=="--output","Unknown option");require(a.emplace(key,argv[i+1]).second,"Duplicate option");}
 require(!fs::exists(a.at("--output")),"Output must be new");
 auto cb=read_bytes(a.at("--config"));auto cfg=json::parse(cb);auto index=manifest(a.at("--index"));auto trace=manifest(a.at("--trace"));auto ref=manifest(a.at("--reference"));
 auto pp=a.at("--index").parent_path()/index.at("settings").at("prepared_manifest").get<std::string>();auto prepared=manifest(pp);
 const auto metric_name=index.at("settings").at("metric").get<std::string>(); const auto metric=parse_distance_metric(metric_name);
 require(index.at("kind")=="index"&&prepared.at("kind")=="prepared"&&prepared.at("settings").at("metric")==metric_name,"Unsupported dataset/index");
 require(trace.at("kind")=="h1_workload_trace"&&trace.at("settings").at("metric")==metric_name&&index.at("parents").at("prepared")==prepared.at("artifact_id")&&trace.at("parents").at("index")==index.at("artifact_id")&&trace.at("parents").at("prepared")==prepared.at("artifact_id"),"Trace/index identity mismatch");
 require(ref.at("kind")=="exact_reference"&&ref.at("settings").at("metric")==metric_name&&ref.at("parents").at("prepared")==prepared.at("artifact_id")&&ref.at("parents").at("query_pools")==trace.at("parents").at("query_pools"),"Reference identity mismatch");
 const auto k=cfg.at("k").get<size_t>();require(k==10&&ref.at("settings").at("k")==k,"This profile requires exact top10");
 const auto shape=prepared.at("files").at("database").at("shape").get<std::vector<size_t>>();require(shape.size()==2&&shape[0]>=k&&shape[1]>0,"Invalid database shape");auto n=shape[0],d=shape[1];
 auto db=array<float>(pp.parent_path(),prepared.at("files").at("database"),"<f4");auto rowids=array<u64>(pp.parent_path(),prepared.at("files").at("database_ids"),"<u8");
 auto q=array<float>(pp.parent_path(),prepared.at("files").at("queries"),"<f4");auto qids=array<u64>(pp.parent_path(),prepared.at("files").at("query_ids"),"<u8");
 auto centers=array<float>(a.at("--index").parent_path(),index.at("files").at("centroids"),"<f4");auto offsets=array<u64>(a.at("--index").parent_path(),index.at("files").at("offsets"),"<u8");auto members=array<u64>(a.at("--index").parent_path(),index.at("files").at("members"),"<u8");
 const auto K=index.at("settings").at("partitions").get<size_t>();require(K>0&&K<=UINT32_MAX&&centers.size()==K*d&&offsets.size()==K+1&&offsets.front()==0&&offsets.back()==n&&members.size()==n&&rowids.size()==n&&q.size()==qids.size()*d,"Invalid index/query shape");require(std::is_sorted(offsets.begin(),offsets.end()),"Unordered offsets");
 std::vector<std::uint8_t>membership(n);for(auto row:members){require(row<n&&!membership[row],"Missing/duplicate membership");membership[row]=1;}
 auto unique_ids=rowids;std::sort(unique_ids.begin(),unique_ids.end());require(std::adjacent_find(unique_ids.begin(),unique_ids.end())==unique_ids.end(),"Duplicate original row IDs");
 for(auto value:db)require(std::isfinite(value),"Nonfinite database");for(auto value:q)require(std::isfinite(value),"Nonfinite queries");for(auto value:centers)require(std::isfinite(value),"Nonfinite centroids");
 if(metric==DistanceMetric::Cosine){
  for(size_t row=0;row<n;++row)validate_unit_vector(std::span<const float>(db.data()+row*d,d));
  for(size_t row=0;row<qids.size();++row)validate_unit_vector(std::span<const float>(q.data()+row*d,d));
  for(size_t p=0;p<K;++p)validate_unit_vector(std::span<const float>(centers.data()+p*d,d),true);
 }
 std::unordered_map<u64,size_t>qmap;for(size_t i=0;i<qids.size();++i)require(qmap.emplace(qids[i],i).second,"Duplicate query ID");
 auto rq=array<u64>(a.at("--reference").parent_path(),ref.at("files").at("query_ids"),"<u8");auto rn=array<u64>(a.at("--reference").parent_path(),ref.at("files").at("neighbor_ids"),"<u8");require(rn.size()==rq.size()*k,"Reference shape mismatch");std::unordered_map<u64,size_t>rmap;for(size_t i=0;i<rq.size();++i)require(rmap.emplace(rq[i],i).second,"Duplicate reference query ID");
 std::vector<u64>counts(K),payloads(K);for(size_t p=0;p<K;++p){counts[p]=offsets[p+1]-offsets[p];payloads[p]=counts[p]*(4*d+8);}
 std::vector<std::uint32_t>excluded_centroids;
 if(metric==DistanceMetric::Cosine)for(size_t p=0;p<K;++p)
  if(!counts[p]||!validate_unit_vector(std::span<const float>(centers.data()+p*d,d),true))excluded_centroids.push_back(static_cast<std::uint32_t>(p));
 std::ifstream ef(a.at("--trace").parent_path()/trace.at("files").at("events").at("path").get<std::string>()),af(a.at("--trace").parent_path()/trace.at("files").at("accesses").at("path").get<std::string>());std::string line;
 require(bool(std::getline(ef,line))&&fields(line)==std::vector<std::string>{"query_event_id","query_vector_id","split"},"Wrong event header");require(bool(std::getline(af,line))&&fields(line)==std::vector<std::string>{"query_event_id","partition_id","probe_rank","centroid_distance","payload_bytes","vector_count"},"Wrong access header");
 std::vector<Event>events;std::map<std::string,size_t>split_counts;u64 access_rows=0,previous_id=0;std::string previous_split;std::set<std::string>closed;auto nprobes=trace.at("settings").at("nprobes").get<size_t>();require(nprobes&&nprobes<=K,"Bad source probe count");
 while(std::getline(ef,line)){auto f=fields(line);require(f.size()==3,"Bad event width");Event e{number(f[0]),number(f[1]),f[2],{}};require((events.empty()||e.id>previous_id)&&qmap.contains(e.qid)&&(e.split=="train"||e.split=="validation"),"Bad event identity/split");if(e.split!=previous_split){require(!closed.contains(e.split),"Returning split");closed.insert(e.split);previous_split=e.split;}previous_id=e.id;++split_counts[e.split];std::set<u64>seen;double pd=-1;u64 pi=0;
  for(size_t rank=1;rank<=nprobes;++rank){require(bool(std::getline(af,line)),"Missing access");auto z=fields(line);require(z.size()==6,"Bad access width");auto p=number(z[1]);size_t consumed=0;auto distance=std::stod(z[3],&consumed);require(number(z[0])==e.id&&number(z[2])==rank&&p<K&&seen.insert(p).second&&number(z[4])==payloads[p]&&number(z[5])==counts[p],"Access coverage/payload mismatch");require(consumed==z[3].size()&&std::isfinite(distance)&&distance>=0&&distance>=pd&&(rank==1||distance!=pd||p>pi),"Access order mismatch");pd=distance;pi=p;e.probes.push_back(static_cast<std::uint32_t>(p));++access_rows;}
  events.push_back(std::move(e));
 }
 require(!std::getline(af,line)&&access_rows==trace.at("settings").at("row_count").get<u64>(),"Extra/missing source accesses");
 if(trace.at("settings").contains("split_events"))require(trace.at("settings").at("split_events")==json::array({split_counts["train"],split_counts["validation"]}),"Split count mismatch");
 require(split_counts["train"]>0&&split_counts["validation"]>0,"Need train and validation");
 const auto warm=cfg.at("warmup_query_events").get<size_t>();require(warm<split_counts["validation"],"No post-warmup validation events");std::set<size_t>positions;
 if(cfg.value("mode",std::string("fixed"))!="evolving"){
 if(cfg.contains("evaluation_positions")){for(auto v:cfg.at("evaluation_positions")){auto pos=v.get<size_t>();require(pos>warm&&pos<=split_counts["validation"],"Evaluation position outside validation");positions.insert(pos);}}
 else{auto samples=cfg.at("evaluation_queries").get<size_t>();auto available=split_counts["validation"]-warm;require(samples>0&&samples<=available,"Invalid evaluation sample count");for(size_t i=0;i<samples;++i)positions.insert(warm+1+(samples==1?0:i*(available-1)/(samples-1)));}require(!positions.empty(),"No evaluation positions");
 }
 std::vector<std::uint32_t>all(K);std::iota(all.begin(),all.end(),0);auto query=[&](u64 id){return std::span<const float>(q.data()+qmap.at(id)*d,d);};
 auto scan_all=[&](u64 id){std::vector<std::vector<Neighbor>>tables;tables.reserve(K);for(size_t p=0;p<K;++p)tables.push_back(scan_partition(db,rowids,std::span<const u64>(members.data()+offsets[p],counts[p]),d,query(id),k,metric));return tables;};
 const auto calibration_count=cfg.at("calibration_queries").get<size_t>();require(calibration_count>0,"Need prior training calibration");std::set<u64>calibrated;std::vector<double>scan_samples;json calibration=json::array();
 for(const auto&e:events){if(e.split!="train")break;if(calibrated.contains(e.qid))continue;calibrated.insert(e.qid);auto start=cpu();auto tables=scan_all(e.qid);auto elapsed=cpu()-start;double checksum=0;for(const auto& local:tables)for(const auto& hit:local)checksum+=hit.distance;auto per=double(elapsed)/n;scan_samples.push_back(per);calibration.push_back({{"query_event_id",e.id},{"query_vector_id",e.qid},{"cpu_ns",elapsed},{"vectors",n},{"ns_per_vector",per},{"result_checksum",checksum}});if(scan_samples.size()==calibration_count)break;}
 require(scan_samples.size()==calibration_count,"Insufficient distinct training calibration queries");std::sort(scan_samples.begin(),scan_samples.end());const double scan_ns=(scan_samples[(scan_samples.size()-1)/2]+scan_samples[scan_samples.size()/2])/2;
 if(cfg.value("mode",std::string("fixed"))=="evolving"){
  EvolvingInput input{db,q,centers,rowids,qids,offsets,members,rq,rn,events,d,metric};
  auto result=run_evolving(cfg,input,scan_ns);
  result["index_id"]=index.at("artifact_id");result["trace_id"]=trace.at("artifact_id");
  result["reference_id"]=ref.at("artifact_id");result["config_sha256"]=sha256(cb);result["config"]=cfg;
  result["kernel"]="sequential_float64_"+metric_name+"_topk_original_id_ties"; result["metric"]=metric_name; result["excluded_centroid_ids"]=excluded_centroids;
  result["calibration"]={{"source","preceding_training_queries_only"},{"samples",calibration},
      {"median_cpu_ns_per_vector",scan_ns},{"scope","actual_partition_scan_and_local_topk_in_memory"}};
  require(fs::create_directories(a.at("--output")),"Cannot create output");
  std::ofstream output(a.at("--output")/"evolving.json");output<<result.dump(2)<<'\n';output.close();
  require(bool(output),"Cannot write evolving result");fs::copy_file(a.at("--config"),a.at("--output")/"config.json");return 0;
 }
 ProbeSelector selector(K);std::vector<std::uint8_t>resident(K);std::vector<double>distances(K);
 const u64 query_workspace=sizeof(resident)+resident.capacity()*sizeof(std::uint8_t)+sizeof(distances)+distances.capacity()*sizeof(double);
 const u64 workspace=selector.metadata_bytes()+query_workspace;const auto budget=cfg.at("total_budget_bytes").get<u64>();require(budget>=workspace,"Budget below selector workspace");cache::LruCache driver(budget-workspace,static_cast<std::uint32_t>(K));const auto metadata=workspace+driver.metadata_bytes();
 std::vector<SelectConfig>configurations;auto add=[&](Strategy strategy,size_t m,double lambda,double alpha){SelectConfig c;c.strategy=strategy;c.probes=m;c.lambda=lambda;c.alpha=alpha;c.latency_ms=cfg.at("request_latency_ms").get<double>();c.bandwidth_mib_s=cfg.at("bandwidth_MiB_per_second").get<double>();c.scan_ns_per_vector=scan_ns;configurations.push_back(c);};
 for(auto value:cfg.at("probe_counts")){auto m=value.get<size_t>();require(m>0&&m<=K,"Probe count exceeds index");add(Strategy::Nearest,m,0,1);for(auto alpha:cfg.at("geometric_alphas"))add(Strategy::Geometric,m,0,alpha.get<double>());for(auto lambda:cfg.at("lambdas"))add(Strategy::CostAware,m,lambda.get<double>(),1);}
 require(!configurations.empty(),"Empty selector grid");json query_results=json::array();std::string split;size_t pos=0;u64 cache_cpu=0,table_cpu=0,table_vectors=0,peak_payload=0;
 for(const auto&e:events){if(e.split!=split){split=e.split;pos=0;driver.reset();}++pos;const bool evaluate=split=="validation"&&positions.contains(pos);json qr;
  if(evaluate){require(rmap.contains(e.qid),"Missing exact ground truth");for(size_t p=0;p<K;++p)resident[p]=driver.contains(p);std::vector<std::uint32_t>snapshot;for(size_t p=0;p<K;++p)if(resident[p])snapshot.push_back(p);auto payload_before=driver.resident_payload_bytes();
   auto cs=cpu();centroid_distances(centers,d,query(e.qid),distances,metric);if(metric==DistanceMetric::Cosine)for(size_t p=0;p<K;++p)if(!counts[p])distances[p]=std::numeric_limits<double>::infinity();auto centroid_cpu=cpu()-cs;
   auto ts=cpu();auto tables=scan_all(e.qid);auto scan_cpu=cpu()-ts;table_cpu+=scan_cpu;table_vectors+=n;auto actual_all=ids(merge_topk(tables,all,k));const auto ri=rmap.at(e.qid)*k;std::vector<u64>truth(rn.begin()+ri,rn.begin()+ri+k);require(actual_all==truth,"All-partition scan differs from exact reference");
   qr={{"query_event_id",e.id},{"query_vector_id",e.qid},{"split_query_index",pos},{"snapshot",snapshot},{"snapshot_payload_bytes",payload_before},{"all_partitions_exact",true},{"centroid_cpu_ns",centroid_cpu},{"table_build_scan_cpu_ns",scan_cpu},{"table_build_vector_comparisons",n},{"cache_driver_cpu_ns_before_query",cache_cpu},{"evaluations",json::array()}};
   for(const auto&c:configurations){auto ss=cpu();auto chosen=selector.select(distances,payloads,counts,resident,c);auto selection_cpu=cpu()-ss;std::vector<std::uint32_t>selected(chosen.begin(),chosen.end());auto ms=cpu();auto found=merge_topk(tables,selected,k);auto merge_cpu=cpu()-ms;auto returned=ids(found);size_t matches=0;for(auto id:returned)matches+=std::find(truth.begin(),truth.end(),id)!=truth.end();u64 misses=0,bytes=0,vectors=0,entries=0;for(auto p:selected){vectors+=counts[p];entries+=tables[p].size();if(payloads[p]&&!resident[p]){++misses;bytes+=payloads[p];}}
    if(c.strategy==Strategy::CostAware&&c.lambda==0){auto zero=selected;auto nc=c;nc.strategy=Strategy::Nearest;auto nearest=selector.select(distances,payloads,counts,resident,nc);require(zero==std::vector<std::uint32_t>(nearest.begin(),nearest.end()),"Lambda zero differs from nearest");}
    const std::string strategy=c.strategy==Strategy::Nearest?"nearest":c.strategy==Strategy::Geometric?"geometric":"cost_aware";
    qr["evaluations"].push_back({{"strategy",strategy},{"requested_probes",c.probes},{"lambda",c.lambda},{"alpha",c.alpha},{"selected_partitions",selected},{"returned_ids",returned},{"recall_at_k",double(matches)/k},{"misses",misses},{"fetched_bytes",bytes},{"vector_comparisons",vectors},{"local_topk_entries_merged",entries},{"probe_selection_cpu_ns",centroid_cpu+selection_cpu},{"selector_only_cpu_ns",selection_cpu},{"merge_cpu_ns",merge_cpu},{"modeled_fetch_cost_ms",c.latency_ms*misses+double(bytes)/1048576/c.bandwidth_mib_s*1000},{"modeled_scan_cost_ms",double(vectors)*scan_ns/1e6}});
   }
   require(driver.resident_payload_bytes()==payload_before,"Selector mutated snapshot");for(size_t p=0;p<K;++p)require(driver.contains(p)==bool(resident[p]),"Selector mutated residency");
  }
  u64 update_cpu=0;for(auto p:e.probes)if(payloads[p]){auto t=cpu();driver.access(p,payloads[p]);update_cpu+=cpu()-t;peak_payload=std::max(peak_payload,driver.resident_payload_bytes());require(driver.resident_payload_bytes()+metadata<=budget,"Cache budget exceeded inside query");}cache_cpu+=update_cpu;peak_payload=std::max(peak_payload,driver.resident_payload_bytes());require(driver.resident_payload_bytes()+metadata<=budget,"Cache budget exceeded");
  if(evaluate){qr["baseline_cache_update_cpu_ns"]=update_cpu;query_results.push_back(std::move(qr));std::cout<<"evaluated event "<<e.id<<" ("<<query_results.size()<<"/"<<positions.size()<<")\n";}
 }
 require(query_results.size()==positions.size(),"Missing evaluated queries");
 json result={{"status","complete"},{"scope","h2_fixed_snapshot_validation_slice_not_matched_recall_conclusion"},{"index_id",index.at("artifact_id")},{"trace_id",trace.at("artifact_id")},{"reference_id",ref.at("artifact_id")},{"config_sha256",sha256(cb)},{"config",cfg},{"total_budget_bytes",budget},{"policy_metadata_bytes",metadata},{"lru_metadata_bytes",driver.metadata_bytes()},{"selector_workspace_bytes",workspace},{"payload_capacity_bytes",driver.payload_capacity_bytes()},{"peak_resident_payload_bytes",peak_payload},{"snapshot_driver","LRU_original_fixed_trace_prequery_reset_each_split"},{"kernel","sequential_float64_"+metric_name+"_topk_original_id_ties"},{"metric",metric_name},{"excluded_centroid_ids",excluded_centroids},{"calibration",{{"source","preceding_training_queries_only"},{"samples",calibration},{"median_cpu_ns_per_vector",scan_ns},{"scope","actual_partition_scan_and_local_topk_in_memory"}}},{"evaluation_table_build_cpu_ns",table_cpu},{"evaluation_table_vector_comparisons",table_vectors},{"baseline_cache_driver_cpu_ns",cache_cpu},{"probe_selection_status","measured"},{"timing",{{"clock","CLOCK_THREAD_CPUTIME_ID"},{"timer_overhead","raw_uncorrected"},{"selector_scope","centroid_distances_plus_selector_ranking_normalization_and_choice"},{"cache_scope","separate_original_trace_driver_updates"},{"scan_scope","private_all_partition_result_table_build_measured_separately"},{"exclusions","artifact_loading_validation_json_groundtruth_disk_io"}}},{"final_test_used",false},{"evaluated_queries",query_results.size()},{"queries",query_results}};
 require(fs::create_directories(a.at("--output")),"Cannot create output");std::ofstream output(a.at("--output")/"h2.json");output<<result.dump(2)<<'\n';output.close();require(bool(output),"Cannot write H2 result");fs::copy_file(a.at("--config"),a.at("--output")/"config.json");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}}
