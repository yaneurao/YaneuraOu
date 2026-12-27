#include "nn.h"
#include "../../extra/tools.h"

#if defined(YANEURAOU_ENGINE_DEEP)

#include <cstddef>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>

#if defined (ONNXRUNTIME)
	#include "nn_onnx_runtime.h"
#elif defined (TENSOR_RT)
	#include <cuda_runtime.h> // cudaHostAlloc()
	#include "nn_tensorrt.h"
#elif defined (COREML)
    #include "nn_coreml.h"
#endif

#include "../../misc.h"

namespace YaneuraOu {

namespace Eval::dlshogi {

	bool NN::fingerprint_model_file(const std::string& model_path, std::string& fingerprint)
	{
		std::ifstream file(path_from_utf8(model_path), std::ios::binary);
		if (!file) return false;
		std::array<char, 65536> buffer;
		std::uint64_t hash = UINT64_C(14695981039346656037);
		std::uint64_t size = 0;
		// ONNX external-data entries contain a protobuf string key "location".
		// Treat any occurrence conservatively: a false positive only disables caching.
		constexpr unsigned char external_marker[] = {0x0a, 0x08, 'l', 'o', 'c', 'a', 't', 'i', 'o', 'n'};
		size_t marker_pos = 0;
		bool may_use_external_data = false;
		while (file) {
			file.read(buffer.data(), buffer.size());
			const auto count = file.gcount();
			for (std::streamsize i = 0; i < count; ++i) {
				const auto byte = static_cast<unsigned char>(buffer[static_cast<size_t>(i)]);
				hash ^= byte;
				hash *= UINT64_C(1099511628211);
				if (byte == external_marker[marker_pos]) {
					if (++marker_pos == sizeof(external_marker)) {
						may_use_external_data = true;
						marker_pos = 0;
					}
				} else
					marker_pos = byte == external_marker[0] ? 1 : 0;
			}
			size += static_cast<std::uint64_t>(count);
		}
		if (file.bad() || !file.eof()) return false;
		std::ostringstream text;
		text << (may_use_external_data ? "external-fnv1a64-v1 " : "fnv1a64-v1 ")
		     << std::hex << std::setw(16) << std::setfill('0') << hash << " " << size;
		fingerprint = text.str();
		return true;
	}

	bool NN::model_may_use_external_data(const std::string& fingerprint)
	{
		return fingerprint.compare(0, 20, "external-fnv1a64-v1 ") == 0;
	}

	// forwardに渡すメモリの確保
	void* NN::alloc(std::size_t size)
	{
		void* ptr;
#if defined (ONNXRUNTIME)
		ptr = (void*)new u8[size];
#elif defined (TENSOR_RT)
		checkCudaErrors(cudaHostAlloc(&ptr, size, cudaHostAllocPortable));
#elif defined (COREML)
		ptr = (void*)new u8[size];
#endif
		return ptr;
	}

	// alloc()で確保したメモリの開放
	void NN::free(void*ptr)
	{

#if defined (ONNXRUNTIME)
		delete[] (u8*)ptr;
#elif defined (TENSOR_RT)
		checkCudaErrors(cudaFreeHost(ptr));
#elif defined (COREML)
		delete[] (u8*)ptr;
#endif
	}
	
	// 使用可能なデバイス数を取得する。
	int NN::get_device_count() {
#if defined(ONNXRUNTIME)
		return NNOnnxRuntime::get_device_count();
#elif defined(TENSOR_RT)
		return NNTensorRT::get_device_count();
#elif defined (COREML)
		return NNCoreML::get_device_count();
#endif
	}

	// モデルファイル名を渡すとそれに応じたNN派生クラスをbuildして返してくれる。デザパタで言うところのbuilder。
	std::shared_ptr<NN> NN::build_nn(const std::string& model_path, int gpu_id, int batch_size, int profile_count, const std::string& fingerprint)
	{
		std::shared_ptr<NN> nn;

#if defined (ONNXRUNTIME)

		nn = std::make_unique<NNOnnxRuntime>();

#elif defined (TENSOR_RT)

		nn = std::make_unique<NNTensorRT>();

		// ファイル名に応じて、他のフォーマットに対応させるはずだったが、
		// TensorRTの場合、モデルファイル側にその情報があるので
		// ここで振り分ける必要はなさげ。

#elif defined (COREML)

		nn = std::make_unique<NNCoreML>();

#endif

		const auto& spec = input_feature_spec();
		sync_cout << "info string Start loading the model file, path = " << model_path
		          << ", gpu_id = " << gpu_id
		          << ", batch_size = " << batch_size
		          << ", profile_count = " << profile_count
		          << ", ModelArchitecture = " << spec.architecture
		          << sync_endl;
		if (!nn)
		{
			sync_cout << "Error! : unknown model type." << sync_endl;
			return nullptr;
		}
		nn->set_profile_count(profile_count);
		nn->set_model_fingerprint(fingerprint);

		if (nn->load(model_path , gpu_id , batch_size).is_not_ok())
		{
			sync_cout << "Error! : read error , model path = " << model_path << sync_endl;
			return nullptr;
		}
		sync_cout << "info string The model file has been loaded, path = " << model_path
			<< ", gpu_id = " << gpu_id
			<< ", batch_size = " << batch_size
			<< ", profile_count = " << profile_count
			<< ", ModelArchitecture = " << spec.architecture
			<< sync_endl;

		return nn;
	}

} // namespace Eval::dlshogi
} // namespace YaneuraOu

#endif // defined(YANEURAOU_ENGINE_DEEP)
