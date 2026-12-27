// Test-only inference backend: constant outputs, never used in production builds.
#include "nn.h"
#if defined(YANEURAOU_ENGINE_DEEP)
#include "../../misc.h"
#include <cstring>
#include <fstream>
#include <iterator>
namespace YaneuraOu::Eval::dlshogi {
void* NN::alloc(std::size_t n) { return new u8[n]; }
void NN::free(void* p) { delete[] static_cast<u8*>(p); }
int NN::get_device_count() {
 sync_cout << "info string test mock device query" << sync_endl;
 return 1;
}
class TestNetwork final : public NN {
public:
 Tools::Result load(const std::string&, int, int) override { return Tools::Result::Ok(); }
 void forward(int n, PType*, PType*, NN_Input1*, NN_Input2*, NN_Output_Policy* policy, NN_Output_Value* value) override {
  std::memset(policy, 0, sizeof(NN_Output_Policy) * n);
  for (int i = 0; i < n; ++i) value[i] = 0.5f;
 }
};
// The smoke tests use tiny, self-contained model files. Use their bytes as the identity.
bool NN::fingerprint_model_file(const std::string& path, std::string& fingerprint) {
 std::ifstream file(path_from_utf8(path), std::ios::binary);
 if (!file) return false;
 fingerprint.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
 return !file.bad();
}
bool NN::model_may_use_external_data(const std::string&) { return false; }
std::shared_ptr<NN> NN::build_nn(const std::string&, int, int, int, const std::string& fingerprint) {
 auto nn = std::make_shared<TestNetwork>();
 nn->set_model_fingerprint(fingerprint);
 return nn;
}
}
#endif
