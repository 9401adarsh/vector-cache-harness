#include "vector_cache_harness/features.hpp"
#include <cmath>
#include <stdexcept>
#include <iostream>
using namespace vector_cache_harness;
void near(double a,double b) { if(std::abs(a-b)>1e-12) throw std::runtime_error("causal feature mismatch"); }
int main() {
 FeatureConfig config; config.windows={1,2,3}; config.activity_window=2;
 FeatureEngine engine({12,12,12,12,0},{0,1,2,3,20},1,config);
 const Probe first[]={{0,1,1},{4,2,2},{1,3,3}};
 auto rows=engine.process_query(first);
 if(rows.size()!=2) throw std::runtime_error("empty partition emitted");
 near(rows[0].values[0],1); near(rows[0].values[1],std::log1p(2001));
 near(rows[1].values[8],1); near(rows[1].values[10],1);
 near(rows[0].values[12],0); near(rows[1].values[14],0);
 const Probe second[]={{2,1,1},{0,2,3}};
 rows=engine.process_query(second);
 near(rows[1].values[0],0); near(rows[1].values[1],std::log1p(1));
 near(rows[1].values[2],std::log1p(1)); near(rows[1].values[3],std::log1p(1));
 near(rows[1].values[8],1); near(rows[1].values[9],0);
 near(rows[1].values[12],1); near(rows[1].values[13],1);
 near(rows[0].values[14],2.0/3); // Current query's 0/2 accesses must not leak in.
 const Probe third[]={{3,1,0}};
 engine.process_query(third);
 const Probe fourth[]={{0,1,0}};
 rows=engine.process_query(fourth);
 near(rows[0].values[1],std::log1p(2)); near(rows[0].values[3],0);
 near(rows[0].values[4],std::log1p(1)); near(rows[0].values[5],std::log1p(2));
 near(rows[0].values[9],0.5); near(rows[0].values[12],0.25);
 engine.reset(); rows=engine.process_query(fourth);
 near(rows[0].values[0],1); near(rows[0].values[2],0); near(rows[0].values[14],0);
 std::cout << "Feature working slice passed\n";
}
