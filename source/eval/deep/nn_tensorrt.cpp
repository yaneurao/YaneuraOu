#include "nn_tensorrt.h"
#include "../../extra/tools.h"
#include "../../extra/system_io.h"

#if defined(YANEURAOU_ENGINE_DEEP) && defined (TENSOR_RT)

#include <array>
#include <fstream>
#include <regex>
#include <vector>
#include "unpack.cuh"
//#include "dlshogi_types.h"

using namespace std;

namespace YaneuraOu {
using namespace Tools;

namespace {
	void FatalError(const std::string& s) {
		std::cerr << s << "\nAborting...\n";
		cudaDeviceReset();
		Tools::exit();
	}

	class Logger : public nvinfer1::ILogger
	{
		const char* error_type(Severity severity)
		{
			switch (severity)
			{
			case Severity::kINTERNAL_ERROR: return "[F] ";
			case Severity::kERROR         : return "[E] ";
			case Severity::kWARNING       : return "[W] ";
			case Severity::kINFO          : return "[I] ";
			case Severity::kVERBOSE       : return "[V] ";
			default: ASSERT(false);         return "";
			}
		}
		void log(Severity severity, const char* msg) noexcept
		{
			if (severity <= Severity::kERROR) {
				std::cerr << error_type(severity) << msg << std::endl;
			}
		}
	} gLogger;

	constexpr long long int operator"" _MiB(long long unsigned int val)
	{
		return val * (1 << 20);
	}
}

//inline void checkCUDNN(cudnnStatus_t status) {
//	if (status != CUDNN_STATUS_SUCCESS) {
//		std::stringstream _error;
//		_error << "CUDNN failure\nError: " << cudnnGetErrorString(status);
//		FatalError(_error.str());
//	}
//}

// CUDA APIの返し値のエラーチェックを行うヘルパ
// エラーが発生すれば、その旨を出力して終了する。
void checkCudaErrors(cudaError_t status) {
	if (status != 0) {
		sync_cout << "Error! : Cuda failure , Error = " << cudaGetErrorString(status) << sync_endl;
		FatalError(cudaGetErrorString(status));
	}
}

//inline void checkCublasErrors(cublasStatus_t status) {
//	if (status != 0) {
//		std::stringstream _error;
//		_error << "Cublas failure\nError code " << status;
//		FatalError(_error.str());
//	}
//}

namespace Eval::dlshogi
{
	struct NNTensorRT::InferenceSlot {
		PType* p1_dev = nullptr;
		PType* p2_dev = nullptr;
		DType* x1_dev = nullptr;
		DType* x2_dev = nullptr;
		NN_Output_Policy* y1_dev = nullptr;
		NN_Output_Value* y2_dev = nullptr;
		cudaStream_t stream = nullptr;
		InferUniquePtr<nvinfer1::IExecutionContext> context;
		struct GraphState {
			InferUniquePtr<nvinfer1::IExecutionContext> context;
			cudaGraphExec_t executable = nullptr;
		};
		std::array<std::unique_ptr<GraphState>, 5> graphs;
		std::array<bool, 5> graph_unavailable{};
#if NV_TENSORRT_MAJOR >= 10
		void* device_workspace = nullptr;
		int64_t device_workspace_size = 0;
#endif
		int profile_index = 0;
	};

	NNTensorRT::NNTensorRT() = default;

	NNTensorRT::~NNTensorRT()
	{
		release();
	}

	// モデルファイルの読み込み。
	Tools::Result NNTensorRT::load(const std::string& model_path, int gpu_id, int max_batch_size)
	{
		this->gpu_id = gpu_id;
		this->max_batch_size = max_batch_size;
		if (model_fingerprint.empty() && !fingerprint_model_file(model_path, model_fingerprint))
			return Tools::ResultCode::SomeError;

		set_device(gpu_id);

		return load_model(model_path);
	}

	void NNTensorRT::release()
	{
		// 安全のため、GPU IDをスレッドと関連付けてから開放する。
		// ※　これは本来しなくても良いと思うのだが、ドライバー側の実装次第では
		//     何か地雷を踏む可能性がなくはないので安全側に倒しておく。

		// メモリを確保した時のCUDAデバイスを設定する。
		set_device(gpu_id);

		for (auto& slot : slots)
		{
			if (slot->stream)
				checkCudaErrors(cudaStreamSynchronize(slot->stream));
			release_graphs(slot.get());
			slot->context.reset();
#if NV_TENSORRT_MAJOR >= 10
			if (slot->device_workspace) checkCudaErrors(cudaFree(slot->device_workspace));
			slot->device_workspace = nullptr;
#endif
			if (slot->stream)
				checkCudaErrors(cudaStreamDestroy(slot->stream));
			checkCudaErrors(cudaFree(slot->p1_dev));
			checkCudaErrors(cudaFree(slot->p2_dev));
			checkCudaErrors(cudaFree(slot->x1_dev));
			checkCudaErrors(cudaFree(slot->x2_dev));
			checkCudaErrors(cudaFree(slot->y1_dev));
			checkCudaErrors(cudaFree(slot->y2_dev));
		}
		slots.clear();
	}

	// 使用可能なデバイス数を取得する。
	int NNTensorRT::get_device_count() {
		int device_count = 0;
		checkCudaErrors(cudaGetDeviceCount(&device_count));
		return device_count;
	}

	// 現在のスレッドとGPUを紐付ける。
	// ※　CUDAの場合、cudaSetDevice()を呼び出す。必ず、そのスレッドの探索開始時(forward()まで)に一度はこれを呼び出さないといけない。
	void NNTensorRT::set_device(int gpu_id)
	{
		// 存在しないCUDAデバイスに設定しようとした場合、例えば↓のようなエラーを起こす。
		// Error! : Cuda failure , Error = invalid device ordinal
		checkCudaErrors(cudaSetDevice(gpu_id));
	}

	// 初回のみビルドが必要。
	void NNTensorRT::build(const std::string& onnx_filename)
	{
		auto builder = InferUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(gLogger));
		if (!builder)
		{
			FatalError("createInferBuilder");
		}

		const auto explicitBatch = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
		auto network = InferUniquePtr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(explicitBatch));
		if (!network)
		{
			FatalError("createNetworkV2");
		}

		auto config = InferUniquePtr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
		if (!config)
		{
			FatalError("createBuilderConfig");
		}

		auto parser = InferUniquePtr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, gLogger));
		if (!parser)
		{
			FatalError("createParser");
		}

        // WindowsでもUnicodeパスで開けるよう、モデル本体は共通I/Oで読み込む。
        // 外部重みの解決用には、従来と同じモデルファイル名をparserへ渡す。
        std::vector<char> model_data;
        const auto read_result = SystemIO::ReadFileToMemory(onnx_filename, [&](size_t size) {
            model_data.resize(size);
            return model_data.data();
        });
        if (read_result.is_not_ok())
            FatalError("read ONNX model");
        auto parsed = parser->parse(model_data.data(), model_data.size(), onnx_filename.c_str());
		if (!parsed)
		{
			FatalError("parse ONNX model");
		}

		// 教師局面なくてcalibration_cache用意できないのでコメントアウトしておく。(yane)
#if 0
		std::unique_ptr<nvinfer1::IInt8Calibrator> calibrator;
		if (builder->platformHasFastInt8())
		{
			// キャリブレーションキャッシュがある場合のみINT8を使用
			std::string calibration_cache_filename = std::string(onnx_filename) + ".calibcache";
			std::ifstream calibcache(path_from_utf8(calibration_cache_filename));
			if (calibcache.is_open())
			{
				calibcache.close();

				config->setFlag(nvinfer1::BuilderFlag::kINT8);
				calibrator.reset(new Int8EntropyCalibrator2(onnx_filename.c_str(), 1));
				config->setInt8Calibrator(calibrator.get());
			}
			else if (builder->platformHasFastFp16())
			{
				config->setFlag(nvinfer1::BuilderFlag::kFP16);
			}
		}
		else
#endif
		if (builder->platformHasFastFp16())
		{
			config->setFlag(nvinfer1::BuilderFlag::kFP16);

#if !defined(ENABLE_RYFAMATE_PATCH)
			// The exported Gokaku-style RMSNorm explicitly computes its square,
			// mean and reciprocal in FP32. TensorRT otherwise chooses FP16 for
			// these layers and can produce substantially incorrect evaluations.
			bool has_rms_norm = false;
			for (int i = 0; i < network->getNbLayers(); ++i) {
				const auto* layer = network->getLayer(i);
				const std::string name = layer->getName() ? layer->getName() : "";
				if (name.find("/norm") != std::string::npos &&
				    layer->getType() == nvinfer1::LayerType::kREDUCE)
					has_rms_norm = true;
			}
			if (has_rms_norm) {
				auto ends_with = [](const std::string& name, const char* suffix) {
					const std::string ending(suffix);
					return name.size() >= ending.size()
					    && name.compare(name.size() - ending.size(), ending.size(), ending) == 0;
				};
				int precise_layers = 0;
				for (int i = 0; i < network->getNbLayers(); ++i) {
					auto* layer = network->getLayer(i);
					const std::string name = layer->getName() ? layer->getName() : "";
					const auto type = layer->getType();
					const bool norm = name.find("/norm") != std::string::npos;
					const bool norm_arithmetic = norm &&
					    (ends_with(name, "/Mul") || ends_with(name, "/Add") || ends_with(name, "/Div"));
					const bool reduction = ends_with(name, "/ReduceMean") && type == nvinfer1::LayerType::kREDUCE;
					const bool square_root = ends_with(name, "/Sqrt") && type == nvinfer1::LayerType::kUNARY;
					const bool softmax = ends_with(name, "/Softmax") && type == nvinfer1::LayerType::kSOFTMAX;
					if ((norm_arithmetic && type == nvinfer1::LayerType::kELEMENTWISE)
					    || reduction || square_root || softmax) {
						layer->setPrecision(nvinfer1::DataType::kFLOAT);
						++precise_layers;
					}
				}
				config->setFlag(nvinfer1::BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
				sync_cout << "info string TensorRT: RMSNorm/softmax FP32 precision constraints, layers = "
				          << precise_layers << sync_endl;
			}
#endif
		}

#if defined(TRT_NN_FP16)
		network->getInput(0)->setType(nvinfer1::DataType::kHALF);
		network->getInput(1)->setType(nvinfer1::DataType::kHALF);
		network->getOutput(0)->setType(nvinfer1::DataType::kHALF);
		network->getOutput(1)->setType(nvinfer1::DataType::kHALF);
#endif

		ASSERT_LV3(network->getNbInputs() == 2);
		nvinfer1::Dims inputDims[] = { network->getInput(0)->getDimensions(), network->getInput(1)->getDimensions() };
		ASSERT_LV3(inputDims[0].nbDims == 4);
		ASSERT_LV3(inputDims[1].nbDims == 4);

		ASSERT_LV3(network->getNbOutputs() == 2);

#if defined(ENABLE_RYFAMATE_PATCH)
	// testK FP32 softmax
	if (true/*b_useFP16*/)
	{
		std::cout << "info string Ryfamate FP32 softmax patch." << std::endl;
		config->setFlag(nvinfer1::BuilderFlag::kFP16);
		config->setFlag(nvinfer1::BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
		for (int i = 0; i < network->getNbLayers(); ++i) {
			auto layer = network->getLayer(i);
			auto layer_before = network->getLayer(i > 0 ? i - 1 : 0);
			auto precition = layer->getPrecision();
			std::string layername = layer->getName();

			// debug output
			// std::cout << "info string layer " << i << " type " << (int)layer->getType();
			// if (layer->precisionIsSet())
			// 	 std::cout << " prec_set " << (int)precition;
			// else
			// 	 std::cout << " prec_not_set";
			// std::cout << " name " << layername << std::endl;

			if (!layer->precisionIsSet()
				// || precition == nvinfer1::DataType::kFLOAT
				// || precition == nvinfer1::DataType::kHALF
				)
			{
				if (layer->getType() == nvinfer1::LayerType::kSOFTMAX
					// TODO: できれば汎用的なコードにする
					|| (layer->getType() == nvinfer1::LayerType::kMATRIX_MULTIPLY && layername.find("blocks") != std::string::npos &&
						layer_before->getType() == nvinfer1::LayerType::kELEMENTWISE)
				){
					// softmax層の精度をfp32に設定
					layer->setPrecision(nvinfer1::DataType::kFLOAT);
					// for (int j = 0; j < layer->getNbOutputs(); ++j) {
						// layer->setOutputType(j, nvinfer1::DataType::kFLOAT);
					// }
					std::cout << "info string FP32 layer " << i << " type " << (int)layer->getType() << " name " << layername << std::endl;
				}
			}
		}
	}
#endif


		const auto dims1 = inputDims[0].d;
		const auto dims2 = inputDims[1].d;
		for (int i = 0; i < profile_count; ++i)
		{
			auto profile = builder->createOptimizationProfile();
			profile->setDimensions("input1", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4(1, dims1[1], dims1[2], dims1[3]));
			profile->setDimensions("input1", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4(max_batch_size, dims1[1], dims1[2], dims1[3]));
			profile->setDimensions("input1", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4(max_batch_size, dims1[1], dims1[2], dims1[3]));
			profile->setDimensions("input2", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4(1, dims2[1], dims2[2], dims2[3]));
			profile->setDimensions("input2", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4(max_batch_size, dims2[1], dims2[2], dims2[3]));
			profile->setDimensions("input2", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4(max_batch_size, dims2[1], dims2[2], dims2[3]));
			config->addOptimizationProfile(profile);
		}
		config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 512_MiB);

		// TensorRT 8 より nvinfer1::IBuilder::buildSerializedNetwork() が追加され、 nvinfer1::IBuilder::buildEngineWithConfig() は非推奨となった。
		// nvinfer1::IBuilder::buildEngineWithConfig() は TensorRT 10.0 にて削除される見込み。
		// https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/deprecated.html
		// https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-800-ea/release-notes/tensorrt-8.html#rel_8-0-0-EA
#if NV_TENSORRT_MAJOR >= 8
		auto serializedEngine = InferUniquePtr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
		if (!serializedEngine)
		{
			FatalError("buildSerializedNetwork");
		}
		auto runtime = InferUniquePtr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(gLogger));
		infer_engine.reset(runtime->deserializeCudaEngine(serializedEngine->data(), serializedEngine->size()));
		if (!infer_engine)
		{
			FatalError("deserializeCudaEngine");
		}
		// 一旦シリアライズ化されたエンジンはデシリアライズを行った上で捨てているが、
		// この後またすぐにファイル書き出し用にシリアライズを行っているので、手順改善の余地あり。
		// // auto serializedEngine = InferUniquePtr<nvinfer1::IHostMemory>(engine->serialize());
#else
		engine.reset(builder->buildEngineWithConfig(*network, *config));
		if (!engine)
		{
			FatalError("buildEngineWithConfig");
		}
#endif
	}

	Tools::Result NNTensorRT::load_model(const string& filename)
	{
		// 前に読み込んでいたものがあるなら、それを開放する。
		infer_engine.reset();

		// シリアライズされたファイルがあるなら、それを代わりに読み込む。

		// デバイス情報の取得
		//const int  cBufLen = 256;
		cudaDeviceProp device_prop;
		//char pciBusId[cBufLen];
		checkCudaErrors(cudaGetDeviceProperties(&device_prop, gpu_id));
		//checkCudaErrors(cudaDeviceGetPCIBusId(pciBusId, cBufLen, gpu_id));

		// ファイル名 + "." + (GPU_ID + "." +) DEVICE_NAME + "." + (PCI_BUS_ID + "." +) MAX_BATCH_SIZE + ".TRT" + NV_TENSORRT_VERSION + ".serialized"
		// GPU_ID は個体に固有・固定ではない。（構成変更時に限らず、リブートしたらIDが変わることもある）
		// 複数のCUDAデバイスが存在した時、全てのCUDAデバイスが同一とは限らない。

		//sync_cout << "info string gpu_id = " << gpu_id << ", device_name = " << device_prop.name << ", pci_bus_id = " << pciBusId << sync_endl;

		std::string serialized_filename =
			filename + "." +
				// std::to_string(gpu_id) + "." +
				std::regex_replace(std::string(device_prop.name), std::regex("[^A-Za-z0-9._-]"), std::string("_")) + "." +
				// std::regex_replace(std::string(pciBusId), std::regex("[^A-Za-z0-9._-]"), std::string("_")) + "." +
				std::to_string(max_batch_size) + "." +
				"profiles" + std::to_string(profile_count) + "." +
				"TRT" + std::to_string(getInferLibVersion()) + ".ws512." +
#if defined(ENABLE_RYFAMATE_PATCH)
				"ryfamate." +
#else
				"rms32v1." +
#endif
#if defined(TRT_NN_FP16)
				"FP16." +
#endif
			"serialized";

		sync_cout << "info string serialized filename = " << serialized_filename << sync_endl;
		// Existing plans are valid only for the exact ONNX bytes that produced them.
		// A legacy cache without a fingerprint is rebuilt once.
		const std::string metadata_filename = serialized_filename.substr(0, serialized_filename.size() - std::string("serialized").size()) + "modelhash";
		std::ifstream metadata(path_from_utf8(metadata_filename), std::ios::binary);
		std::string cached_fingerprint;
		std::getline(metadata, cached_fingerprint);
		metadata.close();
		const bool may_use_external_data = model_may_use_external_data(model_fingerprint);
		const bool fingerprint_matches = !may_use_external_data && !model_fingerprint.empty() && cached_fingerprint == model_fingerprint;
		if (may_use_external_data)
			sync_cout << "info string ONNX may use external data; TensorRT cache reuse is disabled" << sync_endl;
		else if (!fingerprint_matches) {
			std::error_code ec;
			if (std::filesystem::exists(path_from_utf8(serialized_filename), ec))
				sync_cout << "info string TensorRT cache fingerprint missing or changed; rebuilding" << sync_endl;
		}

		//std::ifstream seriarizedFile(serialized_filename, std::ios::binary);
		// →　遅いのでReadFileToMemory()を用いる。これで一発で読み込める。

		std::unique_ptr<u8[]> modelPtr;
		size_t modelSize = 0;
		if (fingerprint_matches && SystemIO::ReadFileToMemory(serialized_filename, [&](size_t size) {
			modelPtr = make_unique<u8[]>(size); modelSize = size; return modelPtr.get();
		}).is_ok())
		{
			auto runtime = InferUniquePtr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(gLogger));
			infer_engine = InferUniquePtr<nvinfer1::ICudaEngine>(runtime->deserializeCudaEngine(modelPtr.get(), modelSize));

			// ドライバのバージョンが異なるなどが原因で、デシリアライズに失敗することがある。その場合はやりなおす。
			if (!infer_engine)
				sync_cout << "info string Warning! TensorRT : Failed to deserialize the model file. filename = " << serialized_filename << sync_endl;
		}

		// デシリアライズされたファイルがなかったか、デシリアライズに失敗している。
		if (!infer_engine)
		{
			// 初回のみビルドが必要。
			// シリアライズされたファイルを生成する。
			sync_cout << "info string TensorRT : build the model file." << sync_endl;

			build(filename);
			std::string fingerprint_after_build;
			if (!fingerprint_model_file(filename, fingerprint_after_build) || fingerprint_after_build != model_fingerprint)
				FatalError("TensorRT model changed while building; retry with a stable model file");

			// serializing a model
			auto serializedEngine = InferUniquePtr<nvinfer1::IHostMemory>(infer_engine->serialize());
			if (!serializedEngine)
			{
				//throw std::runtime_error("Engine serialization failed");
				return Tools::ResultCode::SomeError;
			}
			std::ofstream engineFile(path_from_utf8(serialized_filename), std::ios::binary);
			if (!engineFile)
			{
				//throw std::runtime_error("Cannot open engine file");
				return Tools::ResultCode::FileOpenError;
			}
			engineFile.write(static_cast<char*>(serializedEngine->data()), serializedEngine->size());
			engineFile.close();
			if (engineFile.fail())
			{
				//throw std::runtime_error("Cannot open engine file");
				return Tools::ResultCode::FileOpenError;
			}
			if (!may_use_external_data) {
				std::ofstream metadata_out(path_from_utf8(metadata_filename), std::ios::binary | std::ios::trunc);
				metadata_out << model_fingerprint << '\n';
				metadata_out.close();
				if (metadata_out.fail())
					sync_cout << "info string Warning! Cannot write TensorRT cache fingerprint: " << metadata_filename << sync_endl;
			}
		}

		inputDims1 = infer_engine->getTensorShape("input1");
		inputDims2 = infer_engine->getTensorShape("input2");
		const auto& spec = input_feature_spec();
		if (inputDims1.nbDims != 4 || inputDims2.nbDims != 4
			|| inputDims1.d[1] != (int64_t)spec.features1_channels
			|| inputDims2.d[1] != (int64_t)spec.features2_channels)
		{
			sync_cout << "info string TensorRT input shape mismatch. ModelArchitecture = "
			          << spec.architecture << ", expected input1 = " << spec.features1_channels
			          << ", expected input2 = " << spec.features2_channels
			          << ", model input1 = " << (inputDims1.nbDims == 4 ? inputDims1.d[1] : -1)
			          << ", model input2 = " << (inputDims2.nbDims == 4 ? inputDims2.d[1] : -1)
			          << sync_endl;
			return Tools::ResultCode::SomeError;
		}
		std::string fingerprint_after_load;
		if (!fingerprint_model_file(filename, fingerprint_after_load) || fingerprint_after_load != model_fingerprint)
			FatalError("TensorRT model changed while loading; retry with a stable model file");

		return Tools::ResultCode::Ok;
	}

	void NNTensorRT::set_profile_count(int profile_count)
	{
		this->profile_count = profile_count > 0 ? profile_count : 1;
	}

	int NNTensorRT::slot_capacity() const
	{
		return infer_engine ? infer_engine->getNbOptimizationProfiles() : profile_count;
	}

	std::unique_ptr<NNTensorRT::InferenceSlot> NNTensorRT::create_slot(int profile_index)
	{
		if (!infer_engine || profile_index < 0 || profile_index >= infer_engine->getNbOptimizationProfiles())
			FatalError("NNTensorRT::create_slot() : invalid profile_index");

		auto slot = std::unique_ptr<InferenceSlot>(new InferenceSlot());
		slot->profile_index = profile_index;
		checkCudaErrors(cudaMalloc((void**)&slot->p1_dev, sizeof(PType)            * packed_input1_byte_count(max_batch_size)));
		checkCudaErrors(cudaMalloc((void**)&slot->p2_dev, sizeof(PType)            * packed_input2_byte_count(max_batch_size)));
		checkCudaErrors(cudaMalloc((void**)&slot->x1_dev, sizeof(DType)            * input1_element_count(max_batch_size)));
		checkCudaErrors(cudaMalloc((void**)&slot->x2_dev, sizeof(DType)            * input2_element_count(max_batch_size)));
		checkCudaErrors(cudaMalloc((void**)&slot->y1_dev, sizeof(NN_Output_Policy) * max_batch_size));
		checkCudaErrors(cudaMalloc((void**)&slot->y2_dev, sizeof(NN_Output_Value)  * max_batch_size));
		checkCudaErrors(cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking));

#if NV_TENSORRT_MAJOR >= 10
		// A slot runs at most one context at a time and synchronizes after each
		// forward. Its normal and Graph contexts may share this allocation.
		slot->device_workspace_size = infer_engine->getDeviceMemorySizeForProfileV2(profile_index);
		if (slot->device_workspace_size < 0)
			FatalError("NNTensorRT::create_slot() : invalid workspace size");
		if (slot->device_workspace_size > 0)
			checkCudaErrors(cudaMalloc(&slot->device_workspace, static_cast<size_t>(slot->device_workspace_size)));
		slot->context = InferUniquePtr<nvinfer1::IExecutionContext>(
		  infer_engine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
		if (slot->context)
			slot->context->setDeviceMemoryV2(slot->device_workspace, slot->device_workspace_size);
#else
		slot->context = InferUniquePtr<nvinfer1::IExecutionContext>(infer_engine->createExecutionContext());
#endif
		if (!slot->context)
			FatalError("NNTensorRT::create_slot() : createExecutionContext");

		if (!slot->context->setOptimizationProfileAsync(profile_index, slot->stream))
			FatalError("NNTensorRT::create_slot() : setOptimizationProfileAsync");

		if (!slot->context->setTensorAddress("input1", slot->x1_dev)
			|| !slot->context->setTensorAddress("input2", slot->x2_dev)
			|| !slot->context->setTensorAddress("output_policy", slot->y1_dev)
			|| !slot->context->setTensorAddress("output_value", slot->y2_dev))
			FatalError("NNTensorRT::create_slot() : setTensorAddress");

		return slot;
	}

	void NNTensorRT::release_graphs(InferenceSlot* slot)
	{
		for (auto& graph : slot->graphs) {
			if (graph && graph->executable)
				checkCudaErrors(cudaGraphExecDestroy(graph->executable));
			graph.reset();
		}
		slot->graph_unavailable.fill(false);
	}

	void NNTensorRT::set_cuda_graph_enabled(bool enabled)
	{
		std::lock_guard<std::mutex> lock(slots_mutex);
		if (cuda_graph_enabled && !enabled) {
			set_device(gpu_id);
			for (auto& slot : slots) {
				checkCudaErrors(cudaStreamSynchronize(slot->stream));
				release_graphs(slot.get());
			}
		}
		cuda_graph_enabled = enabled;
	}

	// One context per captured shape keeps its shape and TensorRT state stable.
	// Called only by the worker owning this slot, or during isready warmup.
	bool NNTensorRT::prepare_graph(InferenceSlot* slot, int padded_batch)
	{
		const int index = padded_batch == 16 ? 0 : padded_batch == 32 ? 1 : padded_batch == 48 ? 2 : padded_batch == 64 ? 3 : 4;
		if (slot->graphs[index]) return true;
		if (slot->graph_unavailable[index]) return false;
		auto graph = std::make_unique<InferenceSlot::GraphState>();
		auto fail = [&]() {
			// Disable this shape for this slot and use the normal TensorRT path.
			slot->graph_unavailable[index] = true;
			(void)cudaGetLastError();
			checkCudaErrors(cudaStreamSynchronize(slot->stream));
			if (graph->executable) (void)cudaGraphExecDestroy(graph->executable);
			sync_cout << "info string TensorRT CUDA Graph unavailable for batch "
			          << padded_batch << "; using normal inference" << sync_endl;
			return false;
		};
#if NV_TENSORRT_MAJOR >= 10
		graph->context = InferUniquePtr<nvinfer1::IExecutionContext>(
		  infer_engine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
		if (graph->context)
			graph->context->setDeviceMemoryV2(slot->device_workspace, slot->device_workspace_size);
#else
		graph->context = InferUniquePtr<nvinfer1::IExecutionContext>(infer_engine->createExecutionContext());
#endif
		if (!graph->context || !graph->context->setOptimizationProfileAsync(slot->profile_index, slot->stream)
		    || !graph->context->setTensorAddress("input1", slot->x1_dev)
		    || !graph->context->setTensorAddress("input2", slot->x2_dev)
		    || !graph->context->setTensorAddress("output_policy", slot->y1_dev)
		    || !graph->context->setTensorAddress("output_value", slot->y2_dev))
			return fail();
		auto dims1 = inputDims1, dims2 = inputDims2;
		dims1.d[0] = padded_batch;
		dims2.d[0] = padded_batch;
		if (!graph->context->setInputShape("input1", dims1)
		    || !graph->context->setInputShape("input2", dims2)
		    || !graph->context->enqueueV3(slot->stream))
			return fail();
		checkCudaErrors(cudaStreamSynchronize(slot->stream));
		if (cudaStreamBeginCapture(slot->stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
			return fail();
		const bool enqueued = graph->context->enqueueV3(slot->stream);
		cudaGraph_t captured = nullptr;
		const cudaError_t capture_status = cudaStreamEndCapture(slot->stream, &captured);
		if (!enqueued || capture_status != cudaSuccess || !captured) {
			if (captured) (void)cudaGraphDestroy(captured);
			return fail();
		}
#if CUDART_VERSION >= 12000
		const cudaError_t instantiate_status = cudaGraphInstantiate(&graph->executable, captured, 0);
#else
		const cudaError_t instantiate_status = cudaGraphInstantiate(&graph->executable, captured, nullptr, nullptr, 0);
#endif
		(void)cudaGraphDestroy(captured);
		if (instantiate_status != cudaSuccess) return fail();
		slot->graphs[index] = std::move(graph);
		return true;
	}

	void NNTensorRT::prepare_slots(int slot_count)
	{
		std::lock_guard<std::mutex> lock(slots_mutex);
		set_device(gpu_id);
		if (slot_count > slot_capacity())
			FatalError("NNTensorRT::prepare_slots() : slot_count exceeds optimization profile count");

		while ((int)slots.size() < slot_count)
			slots.emplace_back(create_slot((int)slots.size()));
	}

	NNTensorRT::InferenceSlot* NNTensorRT::get_slot(int slot_id)
	{
		if (slot_id < 0 || slot_id >= (int)slots.size())
			FatalError("NNTensorRT::get_slot() : invalid slot_id");

		return slots[slot_id].get();
	}

	void NNTensorRT::forward(const int batch_size, PType* p1, PType* p2, NN_Input1* x1, NN_Input2* x2, NN_Output_Policy* y1, NN_Output_Value* y2)
	{
		if (slots.empty())
			prepare_slots(1);

		forward_impl(get_slot(0), batch_size, p1, p2, x1, x2, y1, y2);
	}

	void NNTensorRT::forward(const int slot_id, const int batch_size, PType* p1, PType* p2, NN_Input1* x1, NN_Input2* x2, NN_Output_Policy* y1, NN_Output_Value* y2)
	{
		forward_impl(get_slot(slot_id), batch_size, p1, p2, x1, x2, y1, y2);
	}

	void NNTensorRT::forward_impl(InferenceSlot* slot, const int batch_size, PType* p1, PType* p2, NN_Input1* x1, NN_Input2* x2, NN_Output_Policy* y1, NN_Output_Value* y2)
	{
#if defined(UNPACK_CUDA)
		checkCudaErrors(cudaMemcpyAsync(slot->p1_dev, p1, sizeof(PType) * packed_input1_byte_count(batch_size), cudaMemcpyHostToDevice, slot->stream));
		checkCudaErrors(cudaMemcpyAsync(slot->p2_dev, p2, sizeof(PType) * packed_input2_byte_count(batch_size), cudaMemcpyHostToDevice, slot->stream));
		const auto& spec = input_feature_spec();
		unpack_features1(batch_size, spec.features1_channels, slot->p1_dev, slot->x1_dev, slot->stream);
		unpack_features2(batch_size, spec.features2_channels, slot->p2_dev, slot->x2_dev, slot->stream);
		checkCudaErrors(cudaGetLastError());
#else
		checkCudaErrors(cudaMemcpyAsync(slot->x1_dev, x1, sizeof(DType) * input1_element_count(batch_size), cudaMemcpyHostToDevice, slot->stream));
		checkCudaErrors(cudaMemcpyAsync(slot->x2_dev, x2, sizeof(DType) * input2_element_count(batch_size), cudaMemcpyHostToDevice, slot->stream));
#endif

		// Padding is opt-in: it assumes samples do not interact within a batch.
		const int padded_batch = !cuda_graph_enabled ? 0 : batch_size >= 241 && batch_size <= 256 ? 256
		                       : batch_size >= 8 && batch_size <= 64
		                       ? (batch_size <= 16 ? 16 : batch_size <= 32 ? 32 : batch_size <= 48 ? 48 : 64) : 0;
		const int graph_index = padded_batch == 16 ? 0 : padded_batch == 32 ? 1 : padded_batch == 48 ? 2 : padded_batch == 64 ? 3 : 4;
		bool graph_launched = false;
		if (padded_batch && padded_batch <= max_batch_size
		    && !slot->graph_unavailable[graph_index]) {
			const size_t tail1 = input1_element_count(padded_batch) - input1_element_count(batch_size);
			const size_t tail2 = input2_element_count(padded_batch) - input2_element_count(batch_size);
			checkCudaErrors(cudaMemsetAsync(slot->x1_dev + input1_element_count(batch_size), 0, sizeof(DType) * tail1, slot->stream));
			checkCudaErrors(cudaMemsetAsync(slot->x2_dev + input2_element_count(batch_size), 0, sizeof(DType) * tail2, slot->stream));
			if (prepare_graph(slot, padded_batch)) {
				checkCudaErrors(cudaGraphLaunch(slot->graphs[graph_index]->executable, slot->stream));
				graph_launched = true;
			}
		}
		if (!graph_launched) {
			auto dims1 = inputDims1;
			auto dims2 = inputDims2;
			dims1.d[0] = batch_size;
			dims2.d[0] = batch_size;
			if (!slot->context->setInputShape("input1", dims1)
			    || !slot->context->setInputShape("input2", dims2))
				FatalError("NNTensorRT::forward_impl() : setInputShape");
			if (!slot->context->enqueueV3(slot->stream))
				FatalError("NNTensorRT::forward_impl() : enqueueV3");
		}
		checkCudaErrors(cudaMemcpyAsync(y1, slot->y1_dev, sizeof(NN_Output_Policy) * batch_size, cudaMemcpyDeviceToHost, slot->stream));
		checkCudaErrors(cudaMemcpyAsync(y2, slot->y2_dev, sizeof(NN_Output_Value ) * batch_size, cudaMemcpyDeviceToHost, slot->stream));
		checkCudaErrors(cudaStreamSynchronize(slot->stream));
	}

} // namespace Eval::dlshogi
} // namespace YaneuraOu

#endif // defined(YANEURAOU_ENGINE_DEEP) && defined (TENSOR_RT)

