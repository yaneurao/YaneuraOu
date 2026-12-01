#ifndef NN_ONNX_RUNTIME_H_INCLUDED
#define NN_ONNX_RUNTIME_H_INCLUDED
#include "../../config.h"
#include "../../extra/tools.h"

#if defined(YANEURAOU_ENGINE_DEEP)
#if defined(ONNXRUNTIME)

#include <memory>

// ONNX Runtimeを使う場合。
// やねうら王Wiki「ふかうら王のビルド手順」を確認すること。
// https://github.com/yaneurao/YaneuraOu/wiki/ふかうら王のビルド手順

#if defined(__MINGW32__)
// ONNX Runtime 1.12のWindowsヘッダーが使う定義を、MinGWの標準C++モードで補う。
#include <specstrings.h>
#ifndef _stdcall
#define _stdcall __stdcall
#endif
#ifndef _Frees_ptr_opt_
#define _Frees_ptr_opt_
#endif
#endif // defined(__MINGW32__)

#include <onnxruntime_cxx_api.h>

#include "nn.h"
#include "nn_types.h"

namespace YaneuraOu {
namespace Eval::dlshogi {

	// ONNXRUNTIME用
	class NNOnnxRuntime : public NN
	{
	public:
		// モデルファイルの読み込み。
		virtual Tools::Result load(const std::string& model_path , int gpu_id , int batch_size);

		// NNによる推論
		virtual void forward(const int batch_size, PType* p1, PType* p2, NN_Input1* x1, NN_Input2* x2, NN_Output_Policy* y1, NN_Output_Value* y2);

		// 使用可能なデバイス数を取得する。
		// 📝 取得できないときは -1 が返る。
		static int get_device_count();

	private:
		Ort::Env env;
		std::unique_ptr<Ort::Session> session;
		Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

	};

} // namespace Eval::dlshogi
} // namespace YaneuraOu

#endif // defined(ONNXRUNTIME)
#endif // defined(YANEURAOU_ENGINE_DEEP)
#endif // ndef NN_ONNX_RUNTIME_H_INCLUDED

