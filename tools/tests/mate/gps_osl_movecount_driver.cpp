// OSL benchmark with the makeMove counter in gps_osl_movecount.patch.
// Based on gps_osl_corpus_benchmark.cpp; see the mate test README.
#include "osl/checkmate/dfpn.h"
#include "osl/checkmate/dfpnParallel.h"
#include "osl/oslConfig.h"
#include "osl/usi.h"
#include "osl/hashKey.h"
#include "osl/pathEncoding.h"
#include <chrono>
#include <atomic>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <cstdlib>
namespace osl { std::atomic<unsigned long long> gps_move_count{0}; }
using namespace osl;
using namespace osl::checkmate;
int main(int argc, char** argv) {
 if (argc != 4) return 2;
 int workers = std::atoi(argv[1]); std::size_t count = std::strtoull(argv[3], nullptr, 10);
 OslConfig::setUp(); OslConfig::setDfpnMaxDepth(128);
 std::unique_ptr<Dfpn> one; std::unique_ptr<DfpnParallel> many;
 if (workers == 1) one.reset(new Dfpn); else many.reset(new DfpnParallel(workers));
 std::ifstream input(argv[2]); if (!input) return 2;
 std::string sfen; std::size_t index=0, mate=0, unresolved=0; unsigned long long nodes=0;
 const auto start = std::chrono::steady_clock::now();
 while (index < count && std::getline(input,sfen)) {
  ++index;
  try {
   auto state=usi::makeState("sfen "+sfen);
   gps_move_count.store(0, std::memory_order_relaxed);
   DfpnTable table(state.turn());
   Move best; std::vector<Move> pv;
   ProofDisproof result;
   if (one) {
    one->setTable(&table);
    result=one->hasCheckmateMove(state,HashKey(state),PathEncoding(state.turn()),10000000,best,Move(),&pv);
    nodes+=one->nodeCount(); one->clear();
   } else {
    many->setTable(&table);
    result=many->hasCheckmateMove(state,HashKey(state),PathEncoding(state.turn()),10000000,best,Move(),&pv);
    nodes+=many->nodeCount();
   }
   std::cerr << "MOVE_COUNT " << gps_move_count.load(std::memory_order_relaxed) << "\n";
   if (!result.isCheckmateSuccess()) {++unresolved; std::cerr << "unresolved\t" << index << '\t' << sfen << '\n';}
   else {
    ++mate; std::cout << index << '\t';
    if (pv.empty()) std::cout << usi::show(best);
    else { bool first = true; for (auto move:pv) { if (!first) std::cout << ' '; first = false; std::cout << usi::show(move); } }
    std::cout << '\n';
   }
  } catch(const std::exception& e) { ++unresolved; std::cerr << "error\t" << index << '\t' << sfen << '\t' << e.what() << '\n'; }
  if (index%1000==0) std::cerr << "progress " << index << '\n';
 }
 const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
 std::cerr << "summary " << workers << ' ' << index << ' ' << mate << ' ' << unresolved << ' ' << nodes << ' ' << seconds << '\n';
 return index == count && !unresolved ? 0 : 1;
}
