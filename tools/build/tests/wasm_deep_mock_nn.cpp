// Test-only inference backend: constant outputs, never used in production builds.
#include "nn.h"
#if defined(YANEURAOU_ENGINE_DEEP)
#include "../../misc.h"
#include <cstring>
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
std::shared_ptr<NN> NN::build_nn(const std::string&, int, int, int) { return std::make_shared<TestNetwork>(); }
}
#endif
