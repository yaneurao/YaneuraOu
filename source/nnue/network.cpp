// NNUE/SFNNネットワークの読み込み・計算・共有に関するコード

#include "network.h"

#include "../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

#include <algorithm>
#if STOCKFISH
#include <cstdlib>
#endif
#include <fstream>
#include <iostream>
#if STOCKFISH
#include <optional>
#include <type_traits>
#include <vector>
#endif
#include <filesystem>
#if !STOCKFISH
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <utility>
#endif

#define INCBIN_SILENCE_BITCODE_WARNING
#include "../incbin/incbin.h"

#include "../bitboard.h"
#include "../evaluate.h"
#include "../misc.h"
#include "../position.h"
#include "../types.h"
#if !STOCKFISH
#include "../extra/tools.h"
#include "../numa.h"
#include "../usioption.h"
#endif

#include "nnue_architecture.h"
#include "nnue_common.h"
#if STOCKFISH
#include "nnue_misc.h"
#include "nnz_helper.h"
#endif

// Macro to embed the default efficiently updatable neural network (NNUE) file
// data in the engine binary (using incbin.h, by Dale Weiler).
// This macro invocation will declare the following three variables
//     const unsigned char        gEmbeddedNNUEData[];  // a pointer to the embedded data
//     const unsigned char *const gEmbeddedNNUEEnd;     // a marker to the end
//     const unsigned int         gEmbeddedNNUESize;    // the size of the embedded file
// Note that this does not work in Microsoft Visual Studio.

// デフォルトの効率的に更新可能なニューラルネットワーク（NNUE）ファイルの
// データをエンジンのバイナリに埋め込むためのマクロ
// （Dale Weiler 氏の incbin.h を使用）。
// このマクロを使うことで、以下の3つの変数が宣言されます：
//     const unsigned char        gEmbeddedNNUEData[];  // 埋め込まれたデータの配列
//     const unsigned char *const gEmbeddedNNUEEnd;     // データの終端を示すマーカー
//     const unsigned int         gEmbeddedNNUESize;    // 埋め込まれたファイルのサイズ
// なお、この方法は Microsoft Visual Studio では動作しません。
// WebAssemblyでは下記のとおり別の埋め込み方法を使い、変数の型も異なる。

#if STOCKFISH
#if !defined(UNIVERSAL_BINARY) && !defined(_MSC_VER) && !defined(NNUE_EMBEDDING_OFF)
INCBIN(EmbeddedNNUE, EvalFileDefaultName);
#elif defined(UNIVERSAL_BINARY_MACOS_X86_SLICE)
// Determined at runtime, see universal/nnue_embed.cpp
// 実行時に決定する。universal/nnue_embed.cppを参照。
extern const unsigned char* const gEmbeddedNNUEData;
extern const unsigned int         gEmbeddedNNUESize;
#elif defined(UNIVERSAL_BINARY)
extern const unsigned char gEmbeddedNNUEData[];
extern const unsigned int  gEmbeddedNNUESize;
#else
const unsigned char gEmbeddedNNUEData[1] = {0x0};
const unsigned int  gEmbeddedNNUESize    = 1;
#endif
#else
#if defined(__EMSCRIPTEN__) && !defined(NNUE_EMBEDDING_OFF)
// 📝 WebAssemblyではincbin.hは使えない。incbin.hはモジュールレベルのinline asmで
//     データシンボルを置くが、wasmはデータシンボルをtextセクションに置けないため
//     "data symbols must live in a data section"となる。-fltoではアセンブルが
//     リンク時まで遅延されるので、コンパイルは通りwasm-ldがSIGABRTで落ちる。
//     代わりに、パラメーターを文字列リテラルとして持つembedded_nnue.cpp
//     (tools/build/wasm_build.jsが生成)をリンクする。
extern const char*       gEmbeddedNNUEData;
extern const YaneuraOu::usize gEmbeddedNNUESize;
#elif !defined(_MSC_VER) && !defined(NNUE_EMBEDDING_OFF)
INCBIN(EmbeddedNNUE, EvalFileDefaultName);
#else
const unsigned char gEmbeddedNNUEData[1] = {0x0};
const unsigned int  gEmbeddedNNUESize = 1;
#endif
#endif

namespace YaneuraOu::Eval::NNUE {

#if !STOCKFISH
	int FV_SCALE = 16; // 水匠5では24がベストらしいのでエンジンオプション"FV_SCALE"で変更可能にした。

#if defined(EVAL_SFNN) && defined(NNUE_SFNN_USES_PROGRESS)
namespace Progress {
namespace {

	constexpr double kQ16Scale = 65536.0;
	constexpr int kProgressThresholdCount = NNUE_SFNN_PROGRESS_BUCKETS - 1;

	std::array<i64, kProgressThresholdCount> make_thresholds_q16() {
		std::array<i64, kProgressThresholdCount> thresholds{};
		for (int i = 1; i < NNUE_SFNN_PROGRESS_BUCKETS; ++i) {
			const double p = double(i) / double(NNUE_SFNN_PROGRESS_BUCKETS);
			const double scaled = std::round(std::log(p / (1.0 - p)) * kQ16Scale);
			const double clamped = std::clamp(
			    scaled,
			    double((std::numeric_limits<i64>::min)()),
			    double((std::numeric_limits<i64>::max)()));
			thresholds[i - 1] = i64(clamped);
		}
		return thresholds;
	}

	const std::array<i64, kProgressThresholdCount>& thresholds_q16() {
		static const auto thresholds = make_thresholds_q16();
		return thresholds;
	}

	int bucket_from_sum_q16(i64 sum_q16) {
		const auto& thresholds = thresholds_q16();
		const auto it = std::upper_bound(thresholds.begin(), thresholds.end(), sum_q16);
		return int(it - thresholds.begin());
	}

	// 0..255 の進行度の境目 (logit((i + 1) / 256) の Q16 。255 個)。
	// BulletOu の shogi_sfnn_progress_q16_thresholds() と同じ式で計算する。
	std::array<i64, 255> make_value_thresholds_q16() {
		std::array<i64, 255> thresholds{};
		for (int i = 0; i < 255; ++i) {
			const double p = double(i + 1) / 256.0;
			thresholds[i] = i64(std::round((std::log(p) - std::log(1.0 - p)) * kQ16Scale));
		}
		return thresholds;
	}

	int value_0_to_255_from_sum_q16(i64 sum_q16) {
		static const auto thresholds = make_value_thresholds_q16();
		const auto it = std::upper_bound(thresholds.begin(), thresholds.end(), sum_q16);
		return int(it - thresholds.begin());
	}

} // namespace

Tools::Result Parameters::read_parameters(std::istream& stream) {
	static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
	static_assert(kWeightCount == 81 * 1548);
	for (auto& row : weights_q16)
		for (auto& weight : row) {
			const auto bits = read_little_endian<u64>(stream);
			if (stream.fail()) return Tools::ResultCode::FileReadError;
			double value;
			std::memcpy(&value, &bits, sizeof(value));
			// Check the IEEE exponent directly, also with -ffast-math enabled.
			// -ffast-mathが有効でも判定できるよう、IEEE形式の指数部を直接調べる。
			if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)
				return Tools::ResultCode::FileMismatch;
			weight = i32(std::clamp(std::round(value * kQ16Scale),
			    double((std::numeric_limits<i32>::min)()),
			    double((std::numeric_limits<i32>::max)())));
		}
	return stream.peek() == std::ios::traits_type::eof()
	    ? Tools::ResultCode::Ok : Tools::ResultCode::FileMismatch;
}

i64 Parameters::sum_q16(const Position& pos, AccumulatorState* state) const {
    if (state && state->progressParameters == this)
        return state->progressSum;
    const auto sq_bk = pos.square<KING>(BLACK);
    const auto sq_wk = Inv(pos.square<KING>(WHITE));

    i64 sum_q16 = 0;
    // 同じ玉位置の計算済み祖先があれば、変更された特徴量だけで進行度を更新する。
    // TTの評価値を使って途中のevaluate()が省略された場合も、通常着手のリンクを遡る。
    const AccumulatorState* base = state;
#if defined(USE_LAZY_EVALUATE)
    constexpr int maxDistance = USE_LAZY_EVALUATE;
#else
    constexpr int maxDistance = 1;
#endif
    for (int distance = 0; base && base->progressParameters != this && distance < maxDistance;
         ++distance) {
        if (base->dirtyPiece.king_moved()) {
            base = nullptr;
            break;
        }
        base = base->previous;
    }
    if (base && base->progressParameters == this) {
        sum_q16 = base->progressSum;
        for (auto* current = state; current != base; current = current->previous)
            for (int i = 0; i < current->dirtyPiece.count(); ++i) {
                const auto change = current->dirtyPiece.change(i);
                sum_q16 += i64(weights_q16[sq_bk][change.new_piece.fb])
                         - weights_q16[sq_bk][change.old_piece.fb];
                sum_q16 += i64(weights_q16[sq_wk][change.new_piece.fw])
                         - weights_q16[sq_wk][change.old_piece.fw];
            }
    } else {
        // Add progress features directly from the board and hands without materializing a list.
        // 盤面と手駒から進行度の特徴量を直接加算し、中間の駒リストを作らない。
        const auto* blackWeights = weights_q16[sq_bk];
        const auto* whiteWeights = weights_q16[sq_wk];
        int count = 0;
        Bitboard occupied = pos.pieces() ^ pos.pieces(KING);
        while (occupied) {
            const Square sq = occupied.pop_lsb();
            const auto bp = board_bona_piece(pos.piece_on(sq), sq);
            sum_q16 += blackWeights[bp.fb];
            sum_q16 += whiteWeights[bp.fw];
            ++count;
        }
        for (Color c : {BLACK, WHITE}) {
            const Hand hand = pos.hand_of(c);
            if (hand == Hand(0)) continue;
            for (PieceType pt = PAWN; pt < KING; ++pt) {
                const int n = hand_count(hand, pt);
                const auto base = kpp_hand_index[c][pt];
                for (int i = 0; i < n; ++i) {
                    sum_q16 += blackWeights[base.fb + i];
                    sum_q16 += whiteWeights[base.fw + i];
                }
                count += n;
            }
        }
        // Missing non-king pieces retain their zero feature, including nonzero custom weights.
        // 駒落ちの不足分は0特徴量を残す。独自モデルでその重みが非0の場合も同じ和になる。
        sum_q16 += i64(PIECE_NUMBER_KING - count) * blackWeights[BONA_PIECE_ZERO];
        sum_q16 += i64(PIECE_NUMBER_KING - count) * whiteWeights[BONA_PIECE_ZERO];
    }

    if (state) {
        state->progressSum = sum_q16;
        state->progressParameters = this;
        // Reuse a calculated child to prepare skipped parents, like the FT backward update.
        // FTの逆向き更新と同様に、計算した子から評価を省略した親の進行度も準備する。
        auto* child = state;
        i64 parentSum = sum_q16;
#if defined(USE_LAZY_EVALUATE)
        constexpr int backfillLimit = USE_LAZY_EVALUATE;
#else
        constexpr int backfillLimit = 1;
#endif
        for (int distance = 0; distance < backfillLimit; ++distance) {
            auto* parent = child->previous;
            if (!parent || parent->progressParameters == this || child->dirtyPiece.king_moved())
                break;
            for (int i = 0; i < child->dirtyPiece.count(); ++i) {
                const auto change = child->dirtyPiece.change(i);
                parentSum -= i64(weights_q16[sq_bk][change.new_piece.fb])
                           - weights_q16[sq_bk][change.old_piece.fb];
                parentSum -= i64(weights_q16[sq_wk][change.new_piece.fw])
                           - weights_q16[sq_wk][change.old_piece.fw];
            }
            parent->progressSum = parentSum;
            parent->progressParameters = this;
            child = parent;
        }
    }
    return sum_q16;
}

int Parameters::value_0_to_255(const Position& pos, AccumulatorState* state) const {
	return value_0_to_255_from_sum_q16(sum_q16(pos, state));
}

int Parameters::bucket_index(const Position& pos, int bucket_count, AccumulatorState* state) const {
	if (bucket_count <= 1)
		return 0;

	ASSERT_LV1(bucket_count == NNUE_SFNN_PROGRESS_BUCKETS);
	return bucket_from_sum_q16(sum_q16(pos, state));
}

} // namespace Progress
#endif

    // 評価関数の構造を表す文字列を取得する
    // GetStructureString()は既存の生成済みarchitectureヘッダーのメタデータAPIなので維持する。
    std::string get_architecture_string() {
        const std::string base = "Features=" + FeatureTransformer::GetStructureString() +
			",Network=" + NetworkArchitecture::GetStructureString();
#if defined(EVAL_SFNN)
		return "ModelType=SFNNWithoutPsqt;" + base + "{LayerStack=" + std::to_string(kLayerStacks) + "}";
#else
		return base;
#endif
    }
#endif

#if STOCKFISH
namespace fs = std::filesystem;

namespace Detail {

// Read evaluation function parameters
// 評価関数パラメーターを読み込む。
template<typename T>
bool read_parameters(std::istream& stream, T& reference) {

    u32 header;
    header = read_little_endian<u32>(stream);
    if (!stream || header != T::get_hash_value())
        return false;
    return reference.read_parameters(stream);
}

// Write evaluation function parameters
// 評価関数パラメーターを書き込む。
template<typename T>
bool write_parameters(std::ostream& stream, const T& reference) {

    write_little_endian<u32>(stream, T::get_hash_value());
    return reference.write_parameters(stream);
}

}  // namespace Detail

void Network::load(const fs::path& rootDirectory, fs::path evalfilePath, EvalFile& evalFile) {
#if defined(DEFAULT_NNUE_DIRECTORY)
    std::vector<fs::path> dirs = {fs::path{}, rootDirectory,
                                  fs::path(stringify(DEFAULT_NNUE_DIRECTORY))};
#else
    std::vector<fs::path> dirs = {fs::path{}, rootDirectory};
#endif

    if (evalfilePath.empty())
        evalfilePath = evalFile.defaultName;

    if (evalFile.current != evalfilePath && evalfilePath == evalFile.defaultName)
        load_internal(evalFile);

    for (const auto& directory : dirs)
        if (evalFile.current != evalfilePath)
            load_external(directory, evalfilePath, evalFile);
}

bool Network::save(const EvalFile& evalFile, const std::optional<fs::path>& filename) const {
    if (!evalFile.current.has_value())
    {
        sync_cout << "Failed to export a net. No network file is currently loaded. "
                     "Please load a network file first."
                  << sync_endl;
        return false;
    }

    if (!filename.has_value() && evalFile.current != evalFile.defaultName)
    {
        sync_cout << "Failed to export a net. A non-embedded net can only be "
                     "saved if the filename is specified"
                  << sync_endl;
        return false;
    }

    fs::path      actualFilename = filename.value_or(evalFile.defaultName);
    std::ofstream stream(actualFilename, std::ios_base::binary);

    bool saved = save(stream, evalFile.netDescription);

    sync_cout << (saved ? "Network saved successfully to " + actualFilename.string()
                        : "Failed to export a net")
              << sync_endl;

    return saved;
}

#else
namespace {
namespace Detail {

// Read evaluation function parameters
// 評価関数パラメータを読み込む（参照版）
template<typename T>
Tools::Result read_parameters(std::istream& stream, T& reference) {

    u32 header;
    read_little_endian(stream, &header, 1);
    if (!stream)
        return Tools::ResultCode::FileReadError;
    // Stockfish rejects a hash mismatch; keep the warning for older shogi evaluation files.
    // Stockfishは不一致をエラーにするが、古い将棋用評価関数との互換性のため警告として扱う。
    if (header != T::get_hash_value())
        sync_cout << "info string Warning : nn.bin hash mismatch." << sync_endl;
    // 層内部はStockfishと同じboolを返し、ファイル読み込み境界で従来のエラー種別へ戻す。
    return reference.read_parameters(stream) ? Tools::ResultCode::Ok : Tools::ResultCode::FileReadError;
}

// Write evaluation function parameters
// 評価関数パラメータを書き込む（参照版）
template<typename T>
bool write_parameters(std::ostream& stream, const T& reference) {

    write_little_endian<u32>(stream, T::get_hash_value());
    return reference.write_parameters(stream);
}

}  // namespace Detail

	// テンポラリにパラメータを読み込み、共有メモリに配置する。
	// 同じパラメータを持つ他プロセスが既に共有メモリを作成済みなら、そちらを参照する。
	Tools::Result load_and_share(
        LazyNumaReplicatedSystemWide<Network>& network, [[maybe_unused]] const OptionsMap& options,
        std::istream& stream, [[maybe_unused]] std::string* failed_file) {
		// テンポラリ領域にパラメータを読み込む
        auto tmp = std::make_unique<Network>();

		u32 hashValue;
		std::string architecture;
		Tools::Result result = read_header(stream, &hashValue, &architecture);
		if (result.is_not_ok()) return result;
		if (hashValue != Network::hash) {
			sync_cout << "info string Warning: NNUE hash mismatch: expected " << Network::hash
				<< " got " << hashValue
				<< " arch_in_file=" << architecture
				<< " arch_expected=" << get_architecture_string()
				<< sync_endl;
		}

		result = Detail::read_parameters(stream, tmp->featureTransformer);
		if (result.is_not_ok()) {
			sync_cout << "info string NNUE feature params read failed: " << result.to_string() << sync_endl;
			return result;
		}
#if defined(EVAL_SFNN) && defined(NNUE_SFNN_USES_PROGRESS)
		const std::string eval_dir = options["EvalDir"];
		const auto progress_path = CommandLine::get_binary_directory() / path_from_utf8(eval_dir) / "progress.bin";
		std::ifstream progress_stream(progress_path, std::ios::binary);
		sync_cout << "info string loading progress file : " << progress_path << sync_endl;
		result = progress_stream.is_open()
		    ? tmp->progress.read_parameters(progress_stream)
		    : Tools::Result(Tools::ResultCode::FileNotFound);
		if (result.is_not_ok()) {
			if (failed_file) *failed_file = progress_path.u8string();
			sync_cout << "info string NNUE progress params read failed: " << progress_path
			          << " : " << result.to_string() << sync_endl;
			return result;
		}
#endif
		for (int i = 0; i < kLayerStacks; ++i) {
			result = Detail::read_parameters(stream, tmp->network[i]);
			if (result.is_not_ok()) {
				sync_cout << "info string NNUE network params read failed at stack " << i << ": " << result.to_string() << sync_endl;
				return result;
			}
		}

		if (!stream || stream.peek() != std::ios::traits_type::eof())
			return Tools::ResultCode::FileCloseError;

		// 共有メモリに配置（同一ハッシュの共有メモリが既に存在すればそちらを参照）
        network = std::move(tmp);

		return Tools::ResultCode::Ok;
	}

	}  // namespace
#endif

#if STOCKFISH
int Network::layer_stack(const Position& pos) const {
    const Color stm    = pos.side_to_move();
    const int   band   = (pos.count<ALL_PIECES>() - 1) / 4;
    const int   queens = 2 * bool(pos.pieces(stm, QUEEN)) + bool(pos.pieces(~stm, QUEEN));

    // Pawn layout: 0 if pawns stand on both board halves, 1 if on one half only, 2 if there are no pawns
    // 歩が両側にあれば0、片側だけなら1、歩がなければ2。
    constexpr Bitboard QueenSide = FileABB | FileBBB | FileCBB | FileDBB;
    const Bitboard     pawns     = pos.pieces(PAWN);
    const int          layout    = !pawns ? 2 : (pawns & QueenSide) && (pawns & ~QueenSide) ? 0 : 1;

    // Officers are the pieces other than pawns and kings
    // 歩と玉以外の駒を数える。
    const auto officers = [&](Color c) {
        return popcount(pos.pieces(c) & ~pos.pieces(PAWN, KING));
    };
    const bool many = std::max(officers(WHITE), officers(BLACK)) >= 2;

    return layerStackIndex[((band * 4 + queens) * 3 + layout) * 2 + many];
}
#endif

#if STOCKFISH
Value Network::evaluate(const Position&    pos,
                        AccumulatorStack&  accumulatorStack,
                        AccumulatorCaches& cache) const {

    constexpr u64 alignment = CacheLineSize;

    alignas(alignment) TransformedFeatureType transformedFeatures[FeatureTransformer::BufferSize];

    ASSERT_ALIGNED(transformedFeatures, alignment);

    NNZInfo<L1> nnzInfo;

    const int bucket = layer_stack(pos);

    featureTransformer.transform(pos, accumulatorStack, cache, transformedFeatures, nnzInfo);
    const auto positional = network[bucket].propagate(transformedFeatures, nnzInfo);
    return static_cast<Value>(positional / OutputScale);
}
#endif

#if STOCKFISH
void Network::verify(const std::function<void(std::string_view)>& f,
                     const EvalFile&                              evalFile,
                     fs::path                                     evalfilePath) const {
    if (evalfilePath.empty())
        evalfilePath = evalFile.defaultName;

    if (evalFile.current != evalfilePath)
    {
        if (f)
        {
            std::string msg1 =
              "Network evaluation parameters compatible with the engine must be available.";
            std::string msg2 =
              "The network file " + evalfilePath.string() + " was not loaded successfully.";
            std::string msg3 = "The UCI option EvalFile might need to specify the full path, "
                               "including the directory name, to the network file.";
            std::string msg4 = "The default net can be downloaded from: "
                               "https://tests.stockfishchess.org/api/nn/"
                             + std::string(evalFile.defaultName);
            std::string msg5 = "The engine will be terminated now.";

            std::string msg = "ERROR: " + msg1 + '\n' + "ERROR: " + msg2 + '\n' + "ERROR: " + msg3
                            + '\n' + "ERROR: " + msg4 + '\n' + "ERROR: " + msg5 + '\n';

            f(msg);
        }

        exit(EXIT_FAILURE);
    }

    if (f)
    {
        usize size = sizeof(featureTransformer) + sizeof(NetworkArchitecture) * storedLayerStacks;
        f("NNUE evaluation using " + evalfilePath.string() + " ("
          + std::to_string(size / (1024 * 1024)) + "MiB, ("
          + std::to_string(featureTransformer.InputDimensions) + ", "
          + std::to_string(network[0].TransformedFeatureDimensions) + ", "
          + std::to_string(network[0].FC_0_OUTPUTS) + ", " + std::to_string(network[0].FC_1_OUTPUTS)
          + ", 1))");
    }
}


NnueEvalTrace Network::trace_evaluate(const Position&    pos,
                                      AccumulatorStack&  accumulatorStack,
                                      AccumulatorCaches& cache) const {

    constexpr u64 alignment = CacheLineSize;

    alignas(alignment) TransformedFeatureType transformedFeatures[FeatureTransformer::BufferSize];

    ASSERT_ALIGNED(transformedFeatures, alignment);

    const int bucket = layer_stack(pos);

    NnueEvalTrace t{};
    t.correctBucket = bucket;
    t.layerStacks   = storedLayerStacks;

    NNZInfo<L1> nnzInfo;
    featureTransformer.transform(pos, accumulatorStack, cache, transformedFeatures, nnzInfo);

    for (IndexType b = 0; b < storedLayerStacks; ++b)
    {
        const auto positional = network[b].propagate(transformedFeatures, nnzInfo);
        t.positional[b]       = static_cast<Value>(positional / OutputScale);
    }

    return t;
}


void Network::load_external(const fs::path& dir, const fs::path& evalfilePath, EvalFile& evalFile) {
    std::ifstream stream(dir / evalfilePath, std::ios::binary);
    auto          description = load(stream);

    if (description.has_value())
    {
        evalFile.current        = evalfilePath;
        evalFile.netDescription = description.value();
    }
}


void Network::load_internal(EvalFile& evalFile) {
    // C++ way to prepare a buffer for a memory stream
    // メモリストリーム用のバッファーを用意する。
    class MemoryBuffer: public std::basic_streambuf<char> {
       public:
        MemoryBuffer(char* p, usize n) {
            setg(p, p, p + n);
            setp(p, p + n);
        }
    };

#ifdef UNIVERSAL_BINARY_MACOS_X86_SLICE
    if (gEmbeddedNNUEData == nullptr)  // failed embedded load
                                       // 埋め込みデータの読み込みに失敗した。
        return;
#endif

    MemoryBuffer buffer(const_cast<char*>(reinterpret_cast<const char*>(gEmbeddedNNUEData)),
                        usize(gEmbeddedNNUESize));

    std::istream stream(&buffer);
    auto         description = load(stream);

    if (description.has_value())
    {
        evalFile.current        = evalFile.defaultName;
        evalFile.netDescription = description.value();
    }
}


void Network::initialize() { initialized = true; }


bool Network::save(std::ostream& stream, const std::string& netDescription) const {
    return write_parameters(stream, netDescription);
}


std::optional<std::string> Network::load(std::istream& stream) {
    initialize();
    std::string description;

    return read_parameters(stream, description) ? std::make_optional(description) : std::nullopt;
}

#endif

    // Content hash used to identify shared network parameters.
    // 共有するネットワークパラメーターを識別する。
    usize Network::get_content_hash() const {
#if STOCKFISH
        if (!initialized)
            return 0;

        usize h = 0;
        hash_combine(h, featureTransformer);
        for (const u16 f : layerStackFallback)
            hash_combine(h, f);
        for (usize i = 0; i < storedLayerStacks; ++i)
            hash_combine(h, network[i]);
        return h;
#else
        // やねうら王は従来どおり構造体全体をハッシュ化する。
        return static_cast<usize>(hash_bytes(reinterpret_cast<const char*>(this), sizeof(*this)));
#endif
    }

    // Read network header
    // ネットワークのヘッダーを読み込む。
#if STOCKFISH
bool Network::read_header(std::istream& stream, u32* hashValue, std::string* desc) const {
    u32 version, size;

    version    = read_little_endian<u32>(stream);
    *hashValue = read_little_endian<u32>(stream);
    size       = read_little_endian<u32>(stream);
    if (!stream || version != Version)
        return false;

    constexpr u32 Chunk = 4096;
    char          buf[Chunk];

    desc->clear();
    for (u32 remaining = size; remaining > 0;)
    {
        const u32 want = std::min(remaining, Chunk);
        stream.read(buf, want);
        const u32 got = u32(stream.gcount());
        desc->append(buf, got);
        if (got != want)
            return false;
        remaining -= want;
    }
    return !stream.fail();
}
#else
    Tools::Result read_header(std::istream& stream,
        u32* hashValue, std::string* architecture) {
        u32 version = 0, size = 0;
        read_little_endian(stream, &version, 1);
        read_little_endian(stream, hashValue, 1);
        read_little_endian(stream, &size, 1);
		if (!stream) return Tools::ResultCode::FileReadError;
        if (version != Version) {
			sync_cout << "info string NNUE header version mismatch: expected " << Version
				<< " got " << version << sync_endl;
			return Tools::ResultCode::FileMismatch;
		}
        architecture->resize(size);
        stream.read(&(*architecture)[0], size);
		return !stream.fail() ? Tools::ResultCode::Ok : Tools::ResultCode::FileReadError;
    }
#endif

#if !STOCKFISH
namespace {

    // Header writing is internal; the public interface writes complete parameters.
    // ヘッダー単独の書き込みは内部処理とし、外部にはパラメーター全体の書き込みを公開する。
#endif
// Write network header
// ネットワークのヘッダーを書き込む。
#if STOCKFISH
bool Network::write_header(std::ostream& stream, u32 hashValue, const std::string& desc) const {
    write_little_endian<u32>(stream, Version);
    write_little_endian<u32>(stream, hashValue);
    write_little_endian<u32>(stream, u32(desc.size()));
    stream.write(&desc[0], desc.size());
    return !stream.fail();
}
#else
    bool write_header(std::ostream& stream,
        u32 hashValue, const std::string& architecture) {
        write_little_endian(stream, Version);
        write_little_endian(stream, hashValue);
        const u32 size = static_cast<u32>(architecture.size());
        write_little_endian(stream, size);
        stream.write(architecture.data(), size);
        return !stream.fail();
    }

} // namespace
#endif

#if STOCKFISH
bool Network::read_parameters(std::istream& stream, std::string& netDescription) {
    u32 hashValue;
    if (!read_header(stream, &hashValue, &netDescription))
        return false;
    if (hashValue != Network::hash)
        return false;
    if (read_little_endian<u32>(stream) != LayerStackTableHash
        || read_little_endian<u32>(stream) != RawLayerStacks)
        return false;
    storedLayerStacks = read_little_endian<u32>(stream);
    if (storedLayerStacks == 0 || storedLayerStacks > LayerStacks)
        return false;
    for (u16& f : layerStackFallback)
        if ((f = read_little_endian<u16>(stream)) >= RawLayerStacks)
            return false;
    IndexType stored = 0;
    for (IndexType s = 0; s < RawLayerStacks; ++s)
        if (layerStackFallback[s] == s)
            layerStackIndex[s] = u16(stored++);
    if (stored != storedLayerStacks)
        return false;
    for (IndexType s = 0; s < RawLayerStacks; ++s)
    {
        const u16 f = layerStackFallback[s];
        if (layerStackFallback[f] != f)
            return false;
        layerStackIndex[s] = layerStackIndex[f];
    }
    if (!Detail::read_parameters(stream, featureTransformer))
        return false;
    for (usize i = 0; i < storedLayerStacks; ++i)
    {
        if (!Detail::read_parameters(stream, network[i]))
            return false;
    }
    return stream && stream.peek() == std::ios::traits_type::eof();
}

bool Network::write_parameters(std::ostream& stream, const std::string& netDescription) const {
    if (!write_header(stream, Network::hash, netDescription))
        return false;
    write_little_endian<u32>(stream, LayerStackTableHash);
    write_little_endian<u32>(stream, RawLayerStacks);
    write_little_endian<u32>(stream, storedLayerStacks);
    for (const u16 f : layerStackFallback)
        write_little_endian<u16>(stream, f);
    if (!Detail::write_parameters(stream, featureTransformer))
        return false;
    for (usize i = 0; i < storedLayerStacks; ++i)
    {
        if (!Detail::write_parameters(stream, network[i]))
            return false;
    }
    return bool(stream);
}
#else
    // 評価関数パラメータを読み込む
    Tools::Result read_parameters(
        LazyNumaReplicatedSystemWide<Network>& network, const OptionsMap& options,
        std::istream& stream, std::string* failed_file) {
        return load_and_share(
          network, options,
          stream, failed_file);
    }
    // 評価関数パラメータを書き込む
    bool write_parameters(const Network& network, std::ostream& stream) {
        if (!write_header(stream, Network::hash, get_architecture_string())) return false;
        if (!Detail::write_parameters(stream, network.featureTransformer)) return false;
        for (int i = 0; i < kLayerStacks; ++i) {
            if (!Detail::write_parameters(stream, network.network[i])) return false;
        }
        return !stream.fail();
    }
#endif


#if !STOCKFISH
#if defined(EVAL_SFNN)
    static_assert(NNUE_SFNN_HAND_BUCKETS == 1 || NNUE_SFNN_HAND_BUCKETS == 4
        || NNUE_SFNN_HAND_BUCKETS == 16 || NNUE_SFNN_HAND_BUCKETS == 64
        || NNUE_SFNN_HAND_BUCKETS == 256 || NNUE_SFNN_HAND_BUCKETS == 1024,
        "unsupported NNUE_SFNN_HAND_BUCKETS");
    static_assert(
        (NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_NONE && NNUE_SFNN_HAND_BUCKETS == 1)
        || (NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND4 && NNUE_SFNN_HAND_BUCKETS == 4)
        || (NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND16 && NNUE_SFNN_HAND_BUCKETS == 16)
        || (NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND64 && NNUE_SFNN_HAND_BUCKETS == 64)
        || (NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND64Z && NNUE_SFNN_HAND_BUCKETS == 64)
        || (NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND256 && NNUE_SFNN_HAND_BUCKETS == 256)
        || (NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND1024 && NNUE_SFNN_HAND_BUCKETS == 1024),
        "NNUE_SFNN_HAND_BUCKET_TYPE does not match NNUE_SFNN_HAND_BUCKETS");
    static_assert(NNUE_SFNN_KING_BUCKETS == 1 || NNUE_SFNN_KING_BUCKETS == 9
        || NNUE_SFNN_KING_BUCKETS == 81 || NNUE_SFNN_KING_BUCKETS == 169
        || NNUE_SFNN_KING_BUCKETS == 441 || NNUE_SFNN_KING_BUCKETS == 841,
        "unsupported NNUE_SFNN_KING_BUCKETS");
    static_assert(
        (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_NONE && NNUE_SFNN_KING_BUCKETS == 1)
        || (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K3K3 && NNUE_SFNN_KING_BUCKETS == 9)
        || (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K9K9 && NNUE_SFNN_KING_BUCKETS == 81)
        || (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K21K21 && NNUE_SFNN_KING_BUCKETS == 441)
        || (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K29K29 && NNUE_SFNN_KING_BUCKETS == 841)
        || (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K9K9Z && NNUE_SFNN_KING_BUCKETS == 81)
        || (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K13K13Z && NNUE_SFNN_KING_BUCKETS == 169)
        || (NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K3K3Z && NNUE_SFNN_KING_BUCKETS == 9),
        "NNUE_SFNN_KING_BUCKET_TYPE does not match NNUE_SFNN_KING_BUCKETS");
    static_assert(NNUE_SFNN_PROGRESS_BUCKETS == 1 || NNUE_SFNN_PROGRESS_BUCKETS == 2
        || NNUE_SFNN_PROGRESS_BUCKETS == 3 || NNUE_SFNN_PROGRESS_BUCKETS == 4
        || NNUE_SFNN_PROGRESS_BUCKETS == 8 || NNUE_SFNN_PROGRESS_BUCKETS == 16
        || NNUE_SFNN_PROGRESS_BUCKETS == 32,
        "unsupported NNUE_SFNN_PROGRESS_BUCKETS");
    static_assert(kLayerStacks == NNUE_SFNN_HAND_BUCKETS * NNUE_SFNN_KING_BUCKETS * NNUE_SFNN_PROGRESS_BUCKETS,
        "LayerStacks must match the SFNN bucket product");

#if defined(NNUE_SFNN_L1X)
    // fc_0に足すl1xの入力 (アーキテクチャ名の _l1decl , _l1kingpos , _l1hand , _l1progressN , _l1pawnfile , _l1pawnrank)。
    // BulletOu の sfnn_l1x_bits() と同じ定義にすること。(sfnn_network.h の説明も参照)
    // どれも温度計の形で、各グループは手番側を下位に置く。
    //
    //   _l1decl (32bit) : 手番側を bit 0..15、相手側を bit 16..31 とし、それぞれ (c = その側の色)
    //     bit  0..11 : d <= {20,15,12,10,8,6,4,3,2,1,0,-2}
    //     bit 12..15 : e <= {6,3,1,0}
    //     d = 必要点(先手28/後手27) - 持ち点 (持ち駒と、敵陣三段目以内の玉を除く自駒。大駒5点・小駒1点)
    //     e = 10 - 敵陣三段目以内の玉を除く自駒の数
    //
    //   _l1kingpos (24bit) : 手番側を bit 0..11、相手側を bit 12..23 とし、それぞれ
    //     bit  0.. 7 : r >= {1,2,3,4,5,6,7,8}
    //     bit  8..11 : f >= {1,2,3,4}
    //     r = c の玉が自陣の一番奥の段から何段前に出ているか (0..8。8なら敵陣の一番奥)
    //     f = c の玉の、5筋からの距離 (0..4。4なら1筋か9筋)
    //     玉がいないときは、その側の bit はすべて 0。
    //
    //   _l1hand (76bit) : 手番側を bit 0..37、相手側を bit 38..75 とし、それぞれ c の持ち駒の枚数 n について
    //     bit  0..17 : 歩 n >= {1..18}
    //     bit 18..21 : 香 n >= {1..4}
    //     bit 22..25 : 桂 n >= {1..4}
    //     bit 26..29 : 銀 n >= {1..4}
    //     bit 30..33 : 金 n >= {1..4}
    //     bit 34..35 : 角 n >= {1,2}
    //     bit 36..37 : 飛 n >= {1,2}
    //
    //   _l1progressN (N-1 bit) : 進行度 v (0..255) の区間 b = min(v * N / 256, N - 1) について
    //     bit k (0..N-2) : b >= k + 1
    //
    //   _l1pawnfile (18bit) : 手番側を bit 0..8、相手側を bit 9..17 とし、それぞれ
    //     bit f (0..8) : 筋 f に c の歩 (成っていない歩) がある
    //
    //   _l1pawnrank (144bit) : 手番側を bit 0..71、相手側を bit 72..143 とし、それぞれ筋 f (0..8) について
    //     bit f * 8 + k (k = 0..7) : 筋 f に c の歩があり、a >= k
    //     a = その歩が c の自陣の一番奥の段から何段前に出ているか (0..7。先手なら九段目が 0、二段目が 7)
    //     (k = 0 の bit は「歩がある」なので、_l1pawnfile と同じ内容を含む)
    //
    //   筋 f は、手番側から見た筋。(手番側も相手側の歩も、同じ向きで数える)
    //     手番が先手なら f = 筋 - 1 (1筋が 0)、手番が後手なら f = 9 - 筋 (9筋が 0。盤を180度回した向き)
    //   同じ筋に c の歩が2枚ある (二歩の) 局面では、進んでいるほうの歩を使う。
    //
    //   有効なグループを decl , kingpos , hand , progress , pawnfile , pawnrank の順に詰めて並べる。
    //   🚀 評価時には bit を作らず、温度計の区間ごとの n (下から何個の bit が立っているか) だけを求める。
    //      (区間の並びは sfnn_network.h の sfnn_l1x_segments() を参照。上の bit の定義と同じ順)
    //      _l1decl の d , e は表引き、_l1pawnrank は筋ごとに 9 bit の列を取り出して求める。

    // _l1decl の d から、d <= {20,15,12,10,8,6,4,3,2,1,0,-2} を満たす個数。(添字は clamp(d, -2, 21) + 2)
    static constexpr std::array<u8, 24> kL1xDeclDCount = [] {
        constexpr int kD[12] = {20, 15, 12, 10, 8, 6, 4, 3, 2, 1, 0, -2};
        std::array<u8, 24> t{};
        for (int i = 0; i < 24; ++i)
        {
            int n = 0;
            for (int k = 0; k < 12; ++k)
                n += (i - 2 <= kD[k]);
            t[i] = u8(n);
        }
        return t;
    }();
    // _l1decl の e から、e <= {6,3,1,0} を満たす個数。(添字は clamp(e, 0, 7))
    static constexpr std::array<u8, 8> kL1xDeclECount = {4, 3, 2, 2, 1, 1, 1, 0};

    // _l1decl の片方の側の区間 (d , e) の n を書く。
    static u8* l1x_put_decl_side(u8* out, const Position& pos, Color c) {
        const Bitboard ef     = enemy_field(c);
        const int      camp   = (pos.pieces(c) & ef).popcount() - (pos.pieces(c, KING) & ef).popcount();
        const int      big    = (pos.pieces(c, BISHOP_HORSE, ROOK_DRAGON) & ef).popcount();
        const Hand     h      = pos.hand_of(c);
        const int      hand   = hand_count(h, PAWN) + hand_count(h, LANCE) + hand_count(h, KNIGHT)
                              + hand_count(h, SILVER) + hand_count(h, GOLD)
                              + (hand_count(h, BISHOP) + hand_count(h, ROOK)) * 5;
        const int      points = camp + big * 4 + hand;
        const int      d      = (c == BLACK ? 28 : 27) - points;
        const int      e      = 10 - camp;
        *out++ = kL1xDeclDCount[std::clamp(d, -2, 21) + 2];
        *out++ = kL1xDeclECount[std::clamp(e, 0, 7)];
        return out;
    }

    // _l1kingpos の片方の側の区間 (r , f) の n を書く。玉がいないときは 0 , 0。
    static u8* l1x_put_kingpos_side(u8* out, const Position& pos, Color c) {
        const Square ksq = pos.square<KING>(c);
        // 玉がいないときは SQ_NB。(is_ok(SQ_NB) は true なので、ここでは使わない)
        if (ksq >= SQ_NB)
        {
            *out++ = 0;
            *out++ = 0;
            return out;
        }
        const int rank = int(rank_of(ksq));  // 0 = 一段目
        const int file = int(file_of(ksq));  // 0 = 1筋
        *out++ = u8((c == BLACK) ? 8 - rank : rank);
        *out++ = u8(file >= 4 ? file - 4 : 4 - file);
        return out;
    }

    // _l1hand の片方の側の区間 (歩 , 香 , 桂 , 銀 , 金 , 角 , 飛) の n を書く。
    static u8* l1x_put_hand_side(u8* out, const Position& pos, Color c) {
        const Hand h = pos.hand_of(c);
        *out++ = u8(std::min(hand_count(h, PAWN), 18));
        *out++ = u8(std::min(hand_count(h, LANCE), 4));
        *out++ = u8(std::min(hand_count(h, KNIGHT), 4));
        *out++ = u8(std::min(hand_count(h, SILVER), 4));
        *out++ = u8(std::min(hand_count(h, GOLD), 4));
        *out++ = u8(std::min(hand_count(h, BISHOP), 2));
        *out++ = u8(std::min(hand_count(h, ROOK), 2));
        return out;
    }

    // c の歩 (成っていない歩) の、筋 file (0 = 1筋) ごとの a + 1 (歩がなければ 0)。
    //   a = 自陣の一番奥の段から何段前に出ているか。(二歩なら進んでいるほう)
    //   Bitboard は 升 = 筋 × 9 + 段 で、1〜7筋が下位の u64 (升 0..62)、8〜9筋が上位の u64 (升 63..80)。
    //   筋ごとに 9 bit の列 (bit r = r段目。0 = 一段目) を取り出して、
    //   先手なら一番上 (段の小さいほう)、後手なら一番下 (段の大きいほう) の歩を見る。
    static void l1x_pawn_advance(const Position& pos, Color c, u8 adv1[9]) {
        const Bitboard b  = pos.pieces(c, PAWN);
        const u64      lo = b.extract64<0>();
        const u64      hi = b.extract64<1>();
        for (int file = 0; file < 9; ++file)
        {
            const u32 col = u32((file < 7 ? lo >> (9 * file) : hi >> (9 * (file - 7))) & 0x1FF);
            if (c == BLACK)
                adv1[file] = u8(col ? 9 - LSB32(col) : 0);  // a = 8 - 段
            else
                adv1[file] = u8(col ? MSB32(col) + 1 : 0);  // a = 段
        }
    }

    // l1xの入力 (区間ごとの n) を、区間の並びの順に out に書く。
    static void l1x_counts_for_nnue(const Position& pos, [[maybe_unused]] const Network& network,
                                    [[maybe_unused]] AccumulatorState* state, u8* out) {
        [[maybe_unused]] const Color stm = pos.side_to_move();
        [[maybe_unused]] u8* const   begin = out;
#if defined(NNUE_SFNN_L1DECL)
        out = l1x_put_decl_side(out, pos, stm);
        out = l1x_put_decl_side(out, pos, ~stm);
#endif
#if defined(NNUE_SFNN_L1KINGPOS)
        out = l1x_put_kingpos_side(out, pos, stm);
        out = l1x_put_kingpos_side(out, pos, ~stm);
#endif
#if defined(NNUE_SFNN_L1HAND)
        out = l1x_put_hand_side(out, pos, stm);
        out = l1x_put_hand_side(out, pos, ~stm);
#endif
#if defined(NNUE_SFNN_L1PROGRESS_BUCKETS)
        {
            constexpr int n = NNUE_SFNN_L1PROGRESS_BUCKETS;
            const int     v = network.progress.value_0_to_255(pos, state);
            *out++          = u8(std::min(v * n / 256, n - 1));
        }
#endif
#if defined(NNUE_SFNN_L1PAWNFILE) || defined(NNUE_SFNN_L1PAWNRANK)
        // 筋は手番側から見た向き (手番が後手なら f = 8 - file)。手番側 , 相手側の順。
        for (const Color c : {stm, ~stm})
        {
            u8 adv1[9];
            l1x_pawn_advance(pos, c, adv1);
            for (int f = 0; f < 9; ++f)
            {
                const u8 a1 = adv1[stm == BLACK ? f : 8 - f];
#if defined(NNUE_SFNN_L1PAWNFILE)
                *out++ = u8(a1 != 0);
#else
                *out++ = a1;
#endif
            }
        }
#endif
        ASSERT_LV3(IndexType(out - begin) == NetworkArchitecture::kL1xSegments);
    }
#endif

    // レイヤースタックの選択。双方の玉の段に応じて9通りに分岐させる。
    static int king3_by_king3_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        int f_rank = int(pos.square<KING>(stm)) % 9;
        int e_rank = int(pos.square<KING>(~stm)) % 9;

        if (stm == BLACK)
            e_rank = 8 - e_rank;
        else
            f_rank = 8 - f_rank;

        return (f_rank / 3) * 3 + e_rank / 3;
    }

    // k3k3zでは、自陣最奥段を0、最奥から2段目を1、それ以外を2とする。
    // nn.binの後段networkはこの順に並ぶ。1～7段を0とする逆順では別の重みを選んでしまう。
    // 手番側の分類を上位、相手側を下位として9通りのindexを作る。
    static int king3_zone_by_king3_zone_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        int own_rank = int(pos.square<KING>(stm)) % 9;
        int enemy_rank = int(pos.square<KING>(~stm)) % 9;

        if (stm == BLACK)
            enemy_rank = 8 - enemy_rank;
        else
            own_rank = 8 - own_rank;

        static constexpr int rank_to_bucket[9] = {2, 2, 2, 2, 2, 2, 2, 1, 0};
        return rank_to_bucket[own_rank] * 3 + rank_to_bucket[enemy_rank];
    }

    // レイヤースタックの選択。双方の玉の段に応じて81通りに分岐させる。
    static int king9_by_king9_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        const auto f_king = pos.square<KING>(stm);
        const auto e_king = pos.square<KING>(~stm);
        int f_rank = int(stm == BLACK ? rank_of(f_king) : rank_of(Inv(f_king)));
        int e_rank = int(stm == BLACK ? rank_of(Inv(e_king)) : rank_of(e_king));
        if (f_rank < 0) f_rank = 0;
        if (f_rank > 8) f_rank = 8;
        if (e_rank < 0) e_rank = 0;
        if (e_rank > 8) e_rank = 8;
        return f_rank * 9 + e_rank;
    }

    static int file3_bucket(int file) {
        if (file < 0) file = 0;
        if (file > 8) file = 8;
        return file / 3;
    }

    static int king9_zone_single_bucket(Square sq) {
        int rank = int(rank_of(sq));
        int file = int(file_of(sq));
        if (rank < 0) rank = 0;
        if (rank > 8) rank = 8;

        if (rank < 3) return 0;
        if (rank < 6) return 1;
        if (rank == 6) return 2;
        return 3 + (rank - 7) * 3 + file3_bucket(file);
    }

    // Orient each king toward its own home rank, then put the side-to-move bucket first.
    // 各玉をその玉自身の自陣側から見る向きに揃え、手番側の分類を上位に置く。
    // SingleBucket is a template argument, so no runtime function-pointer call is introduced.
    // 分類関数はテンプレート引数で固定し、実行時の関数ポインター呼び出しは増やさない。
    template<int BucketCount, int (*SingleBucket)(Square)>
    sf_always_inline int king_pair_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        const auto f_king = pos.square<KING>(stm);
        const auto e_king = pos.square<KING>(~stm);
        const auto f_sq = stm == BLACK ? f_king : Inv(f_king);
        const auto e_sq = stm == BLACK ? Inv(e_king) : e_king;
        return SingleBucket(f_sq) * BucketCount + SingleBucket(e_sq);
    }

    // レイヤースタックの選択。玉1つを9 zoneに分け、双方の玉で81通りに分岐させる。
    static int king9_zone_by_king9_zone_bucket(const Position& pos) {
        return king_pair_bucket<9, king9_zone_single_bucket>(pos);
    }

    static int king13_zone_single_bucket(Square sq) {
        int rank = int(rank_of(sq));
        int file = int(file_of(sq));
        if (rank < 0) rank = 0;
        if (rank > 8) rank = 8;

        if (rank < 7) return rank;
        return 7 + (rank - 7) * 3 + file3_bucket(file);
    }

    // レイヤースタックの選択。玉1つを13 zoneに分け、双方の玉で169通りに分岐させる。
    static int king13_zone_by_king13_zone_bucket(const Position& pos) {
        return king_pair_bucket<13, king13_zone_single_bucket>(pos);
    }

    static int king21_single_bucket(Square sq) {
        int rank = int(rank_of(sq));
        int file = int(file_of(sq));
        if (rank < 0) rank = 0;
        if (rank > 8) rank = 8;
        if (file < 0) file = 0;
        if (file > 8) file = 8;

        if (rank < 3) return 0;
        if (rank < 6) return 1;
        if (rank == 6) return 2;
        return 3 + (rank - 7) * 9 + file;
    }

    // レイヤースタックの選択。玉1つを21通りに分け、双方の玉で441通りに分岐させる。
    static int king21_by_king21_bucket(const Position& pos) {
        return king_pair_bucket<21, king21_single_bucket>(pos);
    }

    static int king29_single_bucket(Square sq) {
        int rank = int(rank_of(sq));
        int file = int(file_of(sq));
        if (rank < 0) rank = 0;
        if (rank > 8) rank = 8;
        if (file < 0) file = 0;
        if (file > 8) file = 8;

        if (rank < 3) return 0;
        if (rank < 6) return 1;
        return 2 + (rank - 6) * 9 + file;
    }

    // レイヤースタックの選択。玉1つを29通りに分け、双方の玉で841通りに分岐させる。
    static int king29_by_king29_bucket(const Position& pos) {
        return king_pair_bucket<29, king29_single_bucket>(pos);
    }

    static int hand4_single_bucket(Hand hand) {
        return hand_count(hand, BISHOP) > 0 ? 1 : 0;
    }

    static int hand16_single_bucket(Hand hand) {
        int bucket = 0;
        if (hand_count(hand, PAWN) > 0)
            bucket |= 1;
        if (hand_count(hand, BISHOP) > 0)
            bucket |= 2;
        return bucket;
    }

    static int hand64_single_bucket(Hand hand) {
        int bucket = 0;
        if (hand_count(hand, PAWN) + hand_count(hand, LANCE) + hand_count(hand, KNIGHT) > 0)
            bucket |= 1;
        if (hand_count(hand, GOLD) + hand_count(hand, SILVER) + hand_count(hand, ROOK) > 0)
            bucket |= 2;
        if (hand_count(hand, BISHOP) > 0)
            bucket |= 4;
        return bucket;
    }

    static int hand64z_single_bucket(Hand hand) {
        const int score =
              hand_count(hand, PAWN)
            + (hand_count(hand, LANCE) + hand_count(hand, KNIGHT)) * 2
            + (hand_count(hand, SILVER) + hand_count(hand, GOLD)) * 3
            + (hand_count(hand, BISHOP) + hand_count(hand, ROOK)) * 5;

        int bucket = (score + 3) / 4;
        if (bucket < 0) bucket = 0;
        if (bucket > 7) bucket = 7;
        return bucket;
    }

    static int hand256_single_bucket(Hand hand) {
        int bucket = 0;
        if (hand_count(hand, PAWN) + hand_count(hand, LANCE) + hand_count(hand, KNIGHT) > 0)
            bucket |= 1;
        if (hand_count(hand, SILVER) + hand_count(hand, GOLD) > 0)
            bucket |= 2;
        if (hand_count(hand, BISHOP) > 0)
            bucket |= 4;
        if (hand_count(hand, ROOK) > 0)
            bucket |= 8;
        return bucket;
    }

    static int hand1024_single_bucket(Hand hand) {
        int bucket = 0;
        if (hand_count(hand, PAWN) > 0)
            bucket |= 1;
        if (hand_count(hand, LANCE) + hand_count(hand, KNIGHT) > 0)
            bucket |= 2;
        if (hand_count(hand, SILVER) + hand_count(hand, GOLD) > 0)
            bucket |= 4;
        if (hand_count(hand, BISHOP) > 0)
            bucket |= 8;
        if (hand_count(hand, ROOK) > 0)
            bucket |= 16;
        return bucket;
    }

    static int hand4_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        return hand4_single_bucket(pos.hand_of(stm)) * 2
            + hand4_single_bucket(pos.hand_of(~stm));
    }

    static int hand16_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        return hand16_single_bucket(pos.hand_of(stm)) * 4
            + hand16_single_bucket(pos.hand_of(~stm));
    }

    // 手番側/非手番側の手駒有無を3bitずつ見て、64通りに分岐させる。
    static int hand64_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        return hand64_single_bucket(pos.hand_of(stm)) * 8
            + hand64_single_bucket(pos.hand_of(~stm));
    }

    // 手番側/非手番側の手駒点zoneを8段階ずつに分け、64通りに分岐させる。
    static int hand64z_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        return hand64z_single_bucket(pos.hand_of(stm)) * 8
            + hand64z_single_bucket(pos.hand_of(~stm));
    }

    static int hand256_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        return hand256_single_bucket(pos.hand_of(stm)) * 16
            + hand256_single_bucket(pos.hand_of(~stm));
    }

    static int hand1024_bucket(const Position& pos) {
        const auto stm = pos.side_to_move();
        return hand1024_single_bucket(pos.hand_of(stm)) * 32
            + hand1024_single_bucket(pos.hand_of(~stm));
    }

    static int progress_bucket([[maybe_unused]] const Position& pos, [[maybe_unused]] const Network& network,
                               [[maybe_unused]] AccumulatorState* state) {
#if NNUE_SFNN_PROGRESS_BUCKETS == 1
        return 0;
#else
        return network.progress.bucket_index(pos, NNUE_SFNN_PROGRESS_BUCKETS, state);
#endif
    }

    static int stack_index_for_nnue(const Position& pos, [[maybe_unused]] const Network& network,
                                     [[maybe_unused]] AccumulatorState* state) {
#if NNUE_SFNN_HAND_BUCKETS == 1 && NNUE_SFNN_KING_BUCKETS == 9 && NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K3K3 && NNUE_SFNN_PROGRESS_BUCKETS == 1
        return king3_by_king3_bucket(pos);
#else
        int idx = 0;

#if NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND4
        idx = hand4_bucket(pos);
#elif NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND16
        idx = hand16_bucket(pos);
#elif NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND64
        idx = hand64_bucket(pos);
#elif NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND64Z
        idx = hand64z_bucket(pos);
#elif NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND256
        idx = hand256_bucket(pos);
#elif NNUE_SFNN_HAND_BUCKET_TYPE == NNUE_SFNN_HAND_BUCKET_TYPE_HAND1024
        idx = hand1024_bucket(pos);
#endif

#if NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K3K3
        idx = idx * 9 + king3_by_king3_bucket(pos);
#elif NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K3K3Z
        idx = idx * 9 + king3_zone_by_king3_zone_bucket(pos);
#elif NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K9K9
        idx = idx * 81 + king9_by_king9_bucket(pos);
#elif NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K9K9Z
        idx = idx * 81 + king9_zone_by_king9_zone_bucket(pos);
#elif NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K13K13Z
        idx = idx * 169 + king13_zone_by_king13_zone_bucket(pos);
#elif NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K21K21
        idx = idx * 441 + king21_by_king21_bucket(pos);
#elif NNUE_SFNN_KING_BUCKET_TYPE == NNUE_SFNN_KING_BUCKET_TYPE_K29K29
        idx = idx * 841 + king29_by_king29_bucket(pos);
#endif

#if NNUE_SFNN_PROGRESS_BUCKETS != 1
        idx = idx * NNUE_SFNN_PROGRESS_BUCKETS + progress_bucket(pos, network, state);
#endif

        if (idx < 0) idx = 0;
        if (idx >= kLayerStacks) idx = kLayerStacks - 1;
        return idx;
#endif
    }
#endif
#endif // !STOCKFISH

#if !STOCKFISH
    // 評価値を計算する
    static Value compute_score(const Network& network, const Position& pos,
                              AccumulatorState* state, AccumulatorCaches& refreshTable, bool refresh = false) {
        alignas(CacheLineSize) char buffer[NetworkArchitecture::BufferSize];
#if defined(EVAL_SFNN)
        const auto bucket = stack_index_for_nnue(pos, network, state);
#if defined(NNUE_SFNN_L1X)
        {
            u8 l1x_counts[NetworkArchitecture::kL1xSegments];
            l1x_counts_for_nnue(pos, network, state, l1x_counts);
            NetworkArchitecture::set_l1x_counts(buffer, l1x_counts);
        }
#endif
#if defined(USE_AVX512) && defined(NNUE_HAS_SFNN_ACCUMULATOR_PROPAGATE)
        auto& accumulator = accumulator_of(state);
        network.featureTransformer.ensure_accumulator(pos, refresh, state, refreshTable);
        const auto output = network.network[bucket].propagate_from_accumulator(
            accumulator.accumulation, pos.side_to_move(), buffer);
#else
        alignas(CacheLineSize) TransformedFeatureType
            transformed_features[FeatureTransformer::BufferSize];
        network.featureTransformer.transform(pos, transformed_features, refresh, state, refreshTable);
        const auto output = network.network[bucket].propagate(transformed_features, buffer);
#endif
#else
        alignas(CacheLineSize) TransformedFeatureType
            transformed_features[FeatureTransformer::BufferSize];
        network.featureTransformer.transform(pos, transformed_features, refresh, state, refreshTable);
        const auto output = network.network[0].propagate(transformed_features, buffer);
#endif

        // VALUE_MAX_EVALより大きな値が返ってくるとaspiration searchがfail highして
        // 探索が終わらなくなるのでVALUE_MAX_EVAL以下であることを保証すべき。

        // この現象が起きても、対局時に秒固定などだとそこで探索が打ち切られるので、
        // 1つ前のiterationのときの最善手がbestmoveとして指されるので見かけ上、
        // 問題ない。このVALUE_MAX_EVALが返ってくるような状況は、ほぼ詰みの局面であり、
        // そのような詰みの局面が出現するのは終盤で形勢に大差がついていることが多いので
        // 勝敗にはあまり影響しない。

        // しかし、教師生成時などdepth固定で探索するときに探索から戻ってこなくなるので
        // そのスレッドの計算時間を無駄にする。またdepth固定対局でtime-outするようになる。

        auto score = static_cast<Value>(output[0] / FV_SCALE);

        // ここ、下手にclipすると学習時には影響があるような気もするが…。
        score = std::clamp(score, -VALUE_MAX_EVAL, VALUE_MAX_EVAL);

        return score;
    }
#endif



} // namespace YaneuraOu::Eval::NNUE

#if !STOCKFISH
namespace YaneuraOu::Eval {

// 評価関数ファイルを読み込む
void load_eval(LazyNumaReplicatedSystemWide<NNUE::Network>& network, const OptionsMap& options) {

    {
        const std::string dir_name = options["EvalDir"];
    #if !defined(__EMSCRIPTEN__)
		const std::string file_name = EvalFileDefaultName;
#else
		// WASM
        const std::string file_name = options["EvalFile"];
    #endif
        std::string failed_file = file_name;
        const Tools::Result result = [&] {
            if (dir_name != "<internal>") {
            #if !defined(__EMSCRIPTEN__)
                auto abs_eval_path = CommandLine::get_binary_directory() / path_from_utf8(dir_name);
            #else
                // 📝 wasmでは評価関数ファイルはEmscriptenの仮想FS上にある。
                //     CommandLine::get_binary_directory()はホスト側のパスを返すので前置せず、
                //     EvalDirをそのまま仮想FS上のパスとして扱う。
                auto abs_eval_path = path_from_utf8(dir_name);
            #endif
                const auto file_path = abs_eval_path / path_from_utf8(file_name);
                failed_file = file_path.u8string();
                std::ifstream stream(file_path, std::ios::binary);
                sync_cout << "info string loading eval file : " << file_path << sync_endl;
				if (!stream.is_open())
					return Tools::Result(Tools::ResultCode::FileNotFound);

                return NNUE::read_parameters(
                  network, options,
                  stream, &failed_file);
            }
            else {
                // C++ way to prepare a buffer for a memory stream
                // 埋め込みデータをメモリ上の入力ストリームとして扱うためのバッファー。
                class MemoryBuffer: public std::basic_streambuf<char> {
                   public:
                    MemoryBuffer(char* p, usize n) {
                        setg(p, p, p + n);
                        setp(p, p + n);
                    }
                };

                MemoryBuffer buffer(const_cast<char*>(reinterpret_cast<const char*>(gEmbeddedNNUEData)),
                                    usize(gEmbeddedNNUESize));

                std::istream stream(&buffer);
                sync_cout << "info string loading eval file : <internal>" << sync_endl;

                return NNUE::read_parameters(
                  network, options,
                  stream, &failed_file);
            }
        }();

        //      ASSERT(result);

        if (result.is_not_ok())
        {
            // 読み込みエラーのとき終了してくれないと困る。
            sync_cout << "Error! : failed to read " << failed_file << " : " << result.to_string() << sync_endl;
            Tools::exit();
        }

    }
}


Value evaluate(const NNUE::Network& network, const Position& pos) {
    // Standalone evaluation must not change a search worker's stack.
    // 探索外の評価では、探索Workerのスタックを変更しない。
    NNUE::AccumulatorState state;
    // Standalone evaluations rebuild directly without allocating a per-worker cache.
    // 探索外の評価は直接再構築し、Worker用のFinnyキャッシュを確保しない。
    NNUE::AccumulatorCaches refreshTable;
    return NNUE::compute_score(network, pos, &state, refreshTable);
}

Value evaluate(const NNUE::Network& network, const Position& pos, NNUE::AccumulatorStack& stack, NNUE::AccumulatorCaches& refreshTable) {
    return NNUE::compute_score(network, pos, &stack.latest(), refreshTable);
}

#if defined(EVAL_NNUE)
void evaluate_with_no_return(const NNUE::Network& network, const Position& pos,
                             NNUE::AccumulatorStack& stack, NNUE::AccumulatorCaches& refreshTable) {
    network.featureTransformer.update_accumulator_if_possible(pos, &stack.latest(), refreshTable);
}
#endif

// 現在の局面の評価値の内訳を表示する
void print_eval_stat(Position& /*pos*/) {
    std::cout << "--- EVAL STAT: not implemented" << std::endl;
}

} // namespace YaneuraOu::Eval
#endif

#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)
