// Stockfishとのinclude構造・型名の互換性を維持するための共通入口。
// 評価関数の種類に応じて、やねうら王の実装・型の別名・ダミー実装を提供する。

#ifndef NETWORK_H_INCLUDED
#define NETWORK_H_INCLUDED

#include "../config.h"

#include <functional>
#include <iostream>
#if STOCKFISH
#include <memory>
#include <optional>
#endif
#include <string>
#if STOCKFISH
#include <string_view>
#include <filesystem>
#endif
#if !STOCKFISH
#include <type_traits>
#endif

#if !STOCKFISH
#include "../evaluate.h"
#endif

// 探索・Engine・評価実装で共用するネットワーク定義。
// 旧NNUE/SFNN以外では、重みを持たないダミーの参照口を提供する。
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#include "../misc.h"
#include "../types.h"
#include "nnue_architecture.h"
#if STOCKFISH
#include "nnue_common.h"
#endif
#include "nnue_feature_transformer.h"
#if STOCKFISH
#include "nnue_misc.h"
#endif

namespace YaneuraOu {
#if !STOCKFISH
// 入出力の結果型は宣言だけで足りる。結果を使う実装側でextra/tools.hを読み込む。
namespace Tools { struct Result; }
#endif
class Position;
} // namespace YaneuraOu

namespace YaneuraOu::Eval::NNUE {

#if STOCKFISH
class AccumulatorStack;
struct AccumulatorCaches;

// The network must be a trivial type, i.e. the memory must be in-line.
// This is required to allow sharing the network via shared memory, as
// there is no way to run destructors.
// 共有メモリではデストラクターを呼べないため、networkのデータはインラインで保持する。
class Network {
   public:
    Network() = default;

    Network(const Network& other) = default;
    Network(Network&& other)      = default;

    Network& operator=(const Network& other) = default;
    Network& operator=(Network&& other)      = default;

    void load(const std::filesystem::path& rootDirectory,
              std::filesystem::path        evalfilePath,
              EvalFile&                    evalFile);
    bool save(const EvalFile& evalFile, const std::optional<std::filesystem::path>& filename) const;

    usize get_content_hash() const;

    Value evaluate(const Position&    pos,
                   AccumulatorStack&  accumulatorStack,
                   AccumulatorCaches& cache) const;

    void verify(const std::function<void(std::string_view)>& f,
                const EvalFile&                              evalFile,
                std::filesystem::path                        evalfilePath) const;

    NnueEvalTrace trace_evaluate(const Position&    pos,
                                 AccumulatorStack&  accumulatorStack,
                                 AccumulatorCaches& cache) const;

    void load_external(const std::filesystem::path&, const std::filesystem::path&, EvalFile&);
    void load_internal(EvalFile&);

   private:
    void initialize();

    bool                       save(std::ostream&, const std::string&) const;
    std::optional<std::string> load(std::istream&);

    bool read_header(std::istream&, u32*, std::string*) const;
    bool write_header(std::ostream&, u32, const std::string&) const;

    bool read_parameters(std::istream&, std::string&);
    bool write_parameters(std::ostream&, const std::string&) const;

    int layer_stack(const Position& pos) const;

    // Input feature converter
    // 入力特徴量変換器。
    FeatureTransformer featureTransformer;

    // Evaluation function
    // 評価関数。
    NetworkArchitecture network[LayerStacks];
    u16                 layerStackFallback[RawLayerStacks];
    u16                 layerStackIndex[RawLayerStacks];
    IndexType           storedLayerStacks = 0;

    bool initialized = false;

    static constexpr u32 LayerStackTableHash = 0x5A7AB1E5u;

    // Hash value of evaluation function structure
    // 評価関数の構造ハッシュ値。
    static constexpr u32 hash = FeatureTransformer::get_hash_value()
                              ^ NetworkArchitecture::get_hash_value() ^ LayerStackTableHash;

    friend struct AccumulatorCaches;
};
#else
#if defined(EVAL_SFNN) && defined(NNUE_SFNN_USES_PROGRESS)
namespace Progress {

	// SFNNのLayerStack選択と、_l1progressN の入力に使う進行度計算パラメーター。
	// (NNUE_SFNN_USES_PROGRESS は、LayerStackの progressN か _l1progressN があるときに定義される)
	// EvalDir/progress.bin: headerless little-endian doubles, without bias.
	// EvalDir/progress.binには、ヘッダーとバイアスのないlittle-endianのdouble列を格納する。
	// 読み込み時に有限値か確認し、Q16固定小数点に丸めてi32の範囲に収める。
	struct Parameters {
		static constexpr int kWeightCount = int(SQ_NB) * int(Eval::fe_end);

		Tools::Result read_parameters(std::istream& stream);

		i64 sum_q16(const Position& pos, AccumulatorState* state = nullptr) const;
		int bucket_index(const Position& pos, int bucket_count, AccumulatorState* state = nullptr) const;

		// 進行度を 0..255 にしたもの。(BulletOu の shogi_sfnn_progress_0_to_255 と同じ)
		// _l1progressN の入力は、これを N 区間に分けて作る。(区間 = value * N / 256)
		int value_0_to_255(const Position& pos, AccumulatorState* state = nullptr) const;

		i32 weights_q16[SQ_NB][Eval::fe_end] = {};  // 読み込み後のQ16形式の重み。
	};

} // namespace Progress
#endif

	// NNUE評価関数パラメーターを格納する統合構造体。
	// Stockfishと同じく、後段構成のNetworkArchitectureと重み全体のNetworkを区別する。
	// 重みなどのデータをオブジェクト内に保持し、trivially copyableであるため、
	// プロセス間共有メモリに直接配置できる。
	struct Network {
        // Hash value of evaluation function structure
        // 評価関数の構造のハッシュ値。既存の将棋用nn.binの値を維持する。
#if defined(EVAL_SFNN)
        static constexpr u32 hash = 0x3c203b32u;
#else
        static constexpr u32 hash =
          FeatureTransformer::get_hash_value() ^ NetworkArchitecture::get_hash_value();
#endif

		FeatureTransformer featureTransformer;
#if defined(EVAL_SFNN) && defined(NNUE_SFNN_USES_PROGRESS)
		Progress::Parameters progress;
#endif
		NetworkArchitecture network[kLayerStacks];

		// Content hash used to identify shared network parameters.
		// 共有するネットワークパラメーターを識別するための内容ハッシュ。
		usize get_content_hash() const;
	};
	static_assert(std::is_trivially_copyable_v<Network>,
		"Network must be trivially copyable for shared memory support");

    // Stockfishの固定OutputScaleとは異なり、エンジンオプションで変更できる評価値の除数。
    extern int FV_SCALE;

	// 評価関数の構造を表す文字列を取得する
	std::string get_architecture_string();

	// ヘッダを読み込む
	Tools::Result read_header(std::istream& stream,
	    u32* hashValue, std::string* architecture);

	// 評価関数パラメータを読み込む
	// On a sidecar read failure, replace failed_file with its path.
    // 補助ファイルの読み込みに失敗したとき、failed_fileにそのパスを設定する。
    Tools::Result read_parameters(LazyNumaReplicatedSystemWide<Network>& network,
                                const OptionsMap& options, std::istream& stream,
                                std::string* failed_file = nullptr);

	// 評価関数パラメータを書き込む
	bool write_parameters(const Network& network, std::ostream& stream);
#endif

} // namespace YaneuraOu::Eval::NNUE

// Networkのコンテンツハッシュ。共有メモリの名前に使われる。
// 同一の評価関数パラメーターを持つプロセス同士で自動的にメモリが共有される。
template<>
struct std::hash<YaneuraOu::Eval::NNUE::Network> {
    YaneuraOu::usize operator()(const YaneuraOu::Eval::NNUE::Network& network) const noexcept {
        return network.get_content_hash();
    }
};
#else // defined(EVAL_NNUE) || defined(EVAL_SFNN)
#if !STOCKFISH
namespace YaneuraOu {
class NumaReplicationContext;
class NumaReplicatedAccessToken;
}

namespace YaneuraOu::Eval {

// NNUEの重みを持たないエンジンでも、同じ形でネットワークを参照できるようにする。
namespace NNUE { struct Network {}; }

class NetworkStorage {
   public:
    explicit NetworkStorage(NumaReplicationContext&) {}
    const NetworkStorage& operator[](const NumaReplicatedAccessToken&) const { return *this; }
    const NNUE::Network& operator*() const { return network; }

   private:
    NNUE::Network network;
};

} // namespace YaneuraOu::Eval
#endif // !STOCKFISH
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif
