// Input features and network structure used in NNUE evaluation function
// NNUE評価関数で用いる入力特徴量とネットワーク構造

#ifndef NNUE_ARCHITECTURE_H_INCLUDED
#define NNUE_ARCHITECTURE_H_INCLUDED

#include "../config.h"

#if !STOCKFISH
// NNUE/SFNN/SFNN2のarch名、入力特徴、LayerStack、nn.bin形式:
// architectures/README.md
#endif

#include <cstdint>
#if STOCKFISH
#include <iosfwd>

#include "features/k32h3.h"
#include "features/full_threats.h"
#include "features/pp_3wide.h"
#include "layers/affine_transform.h"
#include "layers/affine_transform_sparse_input.h"
#include "layers/clipped_relu.h"
#include "layers/sqr_clipped_relu.h"
#include "nnue_common.h"
#include "nnz_helper.h"

namespace YaneuraOu::Eval::NNUE {

// Input features used in evaluation function
// 評価関数で使用する入力特徴量。
using ThreatFeatureSet = Features::FullThreats;
using PairFeatureSet   = Features::PP_3Wide;
using PSQFeatureSet    = Features::K32H3;

// Number of input feature dimensions after conversion
// 変換後の入力特徴量の次元数。
constexpr IndexType L1 = 1024;
constexpr int       L2 = 32;
constexpr int       L3 = 32;

constexpr IndexType RawLayerStacks = 192;
constexpr IndexType LayerStacks    = RawLayerStacks;

struct NetworkArchitecture {
    static constexpr IndexType TransformedFeatureDimensions = L1;
    static constexpr int       FC_0_OUTPUTS                 = L2;
    static constexpr int       FC_1_OUTPUTS                 = L3;

    Layers::AffineTransformSparseInput<TransformedFeatureDimensions, FC_0_OUTPUTS> fc_0;
    Layers::SqrClippedReLU<FC_0_OUTPUTS, WeightScaleBits + 1>                      ac_sqr_0;
    Layers::ClippedReLU<FC_0_OUTPUTS, WeightScaleBits + 1>                         ac_0;
    Layers::AffineTransform<FC_0_OUTPUTS * 2, FC_1_OUTPUTS>                        fc_1;
    Layers::SqrClippedReLU<FC_1_OUTPUTS, WeightScaleBits>                          ac_sqr_1;
    Layers::ClippedReLU<FC_1_OUTPUTS, WeightScaleBits>                             ac_1;
    Layers::AffineTransform<FC_0_OUTPUTS * 2 + FC_1_OUTPUTS * 2, 1>                fc_2;

    // Hash value embedded in the evaluation file
    // 評価関数ファイルに埋め込むハッシュ値。
    static constexpr u32 get_hash_value() {
        // input slice hash
        // 入力スライスのハッシュ。
        u32 hashValue = 0xEC42E90Du;
        hashValue ^= TransformedFeatureDimensions * 2;

        hashValue = decltype(fc_0)::get_hash_value(hashValue);
        // TODO: consider including hash value of ac_sqr_0 in the overall hash value.
        // For now omitted on purpose because hash value is not written by trainer (yet)
        // 学習器がまだ出力しないため、ac_sqr_0のハッシュは意図的に省いている。
        hashValue = decltype(ac_0)::get_hash_value(hashValue);
        hashValue = decltype(fc_1)::get_hash_value(hashValue);
        hashValue = decltype(ac_1)::get_hash_value(hashValue);
        hashValue = decltype(fc_2)::get_hash_value(hashValue);

        return hashValue;
    }

    // Read network parameters
    // ネットワークのパラメーターを読み込む。
    bool read_parameters(std::istream& stream) {
        return fc_0.read_parameters(stream) && ac_0.read_parameters(stream)
            && fc_1.read_parameters(stream) && ac_1.read_parameters(stream)
            && fc_2.read_parameters(stream);
    }

    // Write network parameters
    // ネットワークのパラメーターを書き込む。
    bool write_parameters(std::ostream& stream) const {
        return fc_0.write_parameters(stream) && ac_0.write_parameters(stream)
            && fc_1.write_parameters(stream) && ac_1.write_parameters(stream)
            && fc_2.write_parameters(stream);
    }

    i32 propagate(const TransformedFeatureType* transformedFeatures,
                  const NNZInfo<L1>&            nnzInfo) const {
        struct alignas(CacheLineSize) Buffer {
            alignas(CacheLineSize) typename decltype(fc_0)::OutputBuffer fc_0_out;
            alignas(CacheLineSize) typename decltype(ac_sqr_0)::OutputType
              concat_buffer[ceil_to_multiple<IndexType>(FC_0_OUTPUTS * 2 + FC_1_OUTPUTS * 2, 32)];
            alignas(CacheLineSize) typename decltype(fc_1)::OutputBuffer fc_1_out;
            alignas(CacheLineSize) typename decltype(fc_2)::OutputBuffer fc_2_out;
        };

        Buffer buffer;

        fc_0.propagate(transformedFeatures, buffer.fc_0_out, nnzInfo);
#if defined(USE_PAIR_ACTIVATIONS)
        ac_sqr_0.propagate_pair(buffer.fc_0_out, buffer.concat_buffer,
                                buffer.concat_buffer + FC_0_OUTPUTS);
#else
        ac_sqr_0.propagate(buffer.fc_0_out, buffer.concat_buffer);
        ac_0.propagate(buffer.fc_0_out, buffer.concat_buffer + FC_0_OUTPUTS);
#endif

        fc_1.propagate(buffer.concat_buffer, buffer.fc_1_out);
#if defined(USE_PAIR_ACTIVATIONS)
        ac_sqr_1.propagate_pair(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2,
                                buffer.concat_buffer + FC_0_OUTPUTS * 2 + FC_1_OUTPUTS);
#else
        ac_sqr_1.propagate(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2);
        ac_1.propagate(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2 + FC_1_OUTPUTS);
#endif

        fc_2.propagate(buffer.concat_buffer, buffer.fc_2_out);

        static_assert(FC_0_OUTPUTS >= 2);
        i32 fwdOut = buffer.fc_2_out[0];
        i32 skip_0 = buffer.fc_0_out[FC_0_OUTPUTS - 2] - buffer.fc_0_out[FC_0_OUTPUTS - 1];
        fwdOut += skip_0;

        // fwdOut is such that 1.0 is equal to HiddenOneVal*(1<<WeightScaleBits)*2 in
        // quantized form, but we want 1.0 to be equal to 600
        // to make overflow impossible we cast to int64_t
        // 量子化された出力を目標スケールへ変換する。オーバーフロー防止のためint64_tに変換する。
        constexpr i64 multiplier = 600;
        constexpr i64 denominator =
          static_cast<i64>(HiddenOneVal) * static_cast<i64>(1U << WeightScaleBits) * 2;

        i32 outputValue = static_cast<i32>((static_cast<i64>(fwdOut) * multiplier) / denominator);
        return outputValue;
    }

    usize get_content_hash() const {
        usize h = 0;
        hash_combine(h, fc_0.get_content_hash());
        hash_combine(h, ac_sqr_0.get_content_hash());
        hash_combine(h, ac_0.get_content_hash());
        hash_combine(h, fc_1.get_content_hash());
        // hash_combine(h, ac_sqr_1.get_content_hash()); TODO
        hash_combine(h, ac_1.get_content_hash());
        hash_combine(h, fc_2.get_content_hash());
        hash_combine(h, get_hash_value());
        return h;
    }
};

}  // namespace YaneuraOu::Eval::NNUE

template<>
struct std::hash<YaneuraOu::Eval::NNUE::NetworkArchitecture> {
    YaneuraOu::usize
    operator()(const YaneuraOu::Eval::NNUE::NetworkArchitecture& arch) const noexcept {
        return arch.get_content_hash();
    }
};

#else
#include <type_traits>

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

// 後段構成はStockfishと同じNetworkArchitectureという型で表す。
// 重み全体を保持するNetworkはnetwork.hで定義する。

// Defines the network structure
// 入力特徴量とネットワーク構造が定義されたヘッダをincludeする

#if defined(NNUE_ARCHITECTURE_HEADER)

// 動的に生成されたファイルがある。
#include NNUE_ARCHITECTURE_HEADER

#elif defined(EVAL_NNUE_HALFKP256)

// 標準NNUE型。NNUE評価関数のデフォルトは、halfKP256

#include "architectures/halfkp_256x2-32-32.h"

#elif defined(EVAL_NNUE_KP256)

// kp型
#include "architectures/kp_256x2-32-32.h"

#elif defined(EVAL_NNUE_HALFKPE9)

// halfkpe9型
#include "architectures/halfkpe9_256x2-32-32.h"

#elif defined(EVAL_NNUE_HALFKP_VM_256X2_32_32)

// halfkpvm_256x2-32-32型
#include "architectures/halfkpvm_256x2-32-32.h"

#else

// どれも定義されていなかったので標準NNUE型にしておく。
#include "architectures/halfkp_256x2-32-32.h"

#endif

// Shogi SFNN layer-stack settings, after selecting the architecture.
// 将棋用SFNNのLayerStack設定。構成ヘッダーを読み込んだ後に、型IDと既定値を揃える。
#if defined(EVAL_SFNN)
#define NNUE_SFNN_KING_BUCKET_TYPE_NONE 0
#define NNUE_SFNN_KING_BUCKET_TYPE_K3K3 1
#define NNUE_SFNN_KING_BUCKET_TYPE_K9K9 2
#define NNUE_SFNN_KING_BUCKET_TYPE_K21K21 3
#define NNUE_SFNN_KING_BUCKET_TYPE_K29K29 4
#define NNUE_SFNN_KING_BUCKET_TYPE_K9K9Z 5
#define NNUE_SFNN_KING_BUCKET_TYPE_K13K13Z 6
#define NNUE_SFNN_KING_BUCKET_TYPE_K3K3Z 7
#define NNUE_SFNN_KING_BUCKET_TYPE_K5K5 8

#define NNUE_SFNN_HAND_BUCKET_TYPE_NONE 0
#define NNUE_SFNN_HAND_BUCKET_TYPE_HAND4 1
#define NNUE_SFNN_HAND_BUCKET_TYPE_HAND16 2
#define NNUE_SFNN_HAND_BUCKET_TYPE_HAND64 3
#define NNUE_SFNN_HAND_BUCKET_TYPE_HAND64Z 4
#define NNUE_SFNN_HAND_BUCKET_TYPE_HAND256 5
#define NNUE_SFNN_HAND_BUCKET_TYPE_HAND1024 6

#ifndef NNUE_SFNN_HAND_BUCKETS
#define NNUE_SFNN_HAND_BUCKETS 1
#endif
#ifndef NNUE_SFNN_HAND_BUCKET_TYPE
#if NNUE_SFNN_HAND_BUCKETS == 1
#define NNUE_SFNN_HAND_BUCKET_TYPE NNUE_SFNN_HAND_BUCKET_TYPE_NONE
#elif NNUE_SFNN_HAND_BUCKETS == 4
#define NNUE_SFNN_HAND_BUCKET_TYPE NNUE_SFNN_HAND_BUCKET_TYPE_HAND4
#elif NNUE_SFNN_HAND_BUCKETS == 16
#define NNUE_SFNN_HAND_BUCKET_TYPE NNUE_SFNN_HAND_BUCKET_TYPE_HAND16
#elif NNUE_SFNN_HAND_BUCKETS == 64
#define NNUE_SFNN_HAND_BUCKET_TYPE NNUE_SFNN_HAND_BUCKET_TYPE_HAND64
#elif NNUE_SFNN_HAND_BUCKETS == 256
#define NNUE_SFNN_HAND_BUCKET_TYPE NNUE_SFNN_HAND_BUCKET_TYPE_HAND256
#elif NNUE_SFNN_HAND_BUCKETS == 1024
#define NNUE_SFNN_HAND_BUCKET_TYPE NNUE_SFNN_HAND_BUCKET_TYPE_HAND1024
#else
#define NNUE_SFNN_HAND_BUCKET_TYPE NNUE_SFNN_HAND_BUCKET_TYPE_NONE
#endif
#endif
#ifndef NNUE_SFNN_KING_BUCKETS
#define NNUE_SFNN_KING_BUCKETS 9
#endif
#ifndef NNUE_SFNN_KING_BUCKET_TYPE
#if NNUE_SFNN_KING_BUCKETS == 9
#define NNUE_SFNN_KING_BUCKET_TYPE NNUE_SFNN_KING_BUCKET_TYPE_K3K3
#elif NNUE_SFNN_KING_BUCKETS == 25
#define NNUE_SFNN_KING_BUCKET_TYPE NNUE_SFNN_KING_BUCKET_TYPE_K5K5
#elif NNUE_SFNN_KING_BUCKETS == 81
#define NNUE_SFNN_KING_BUCKET_TYPE NNUE_SFNN_KING_BUCKET_TYPE_K9K9
#elif NNUE_SFNN_KING_BUCKETS == 169
#define NNUE_SFNN_KING_BUCKET_TYPE NNUE_SFNN_KING_BUCKET_TYPE_K13K13Z
#elif NNUE_SFNN_KING_BUCKETS == 441
#define NNUE_SFNN_KING_BUCKET_TYPE NNUE_SFNN_KING_BUCKET_TYPE_K21K21
#elif NNUE_SFNN_KING_BUCKETS == 841
#define NNUE_SFNN_KING_BUCKET_TYPE NNUE_SFNN_KING_BUCKET_TYPE_K29K29
#else
#define NNUE_SFNN_KING_BUCKET_TYPE NNUE_SFNN_KING_BUCKET_TYPE_NONE
#endif
#endif
#ifndef NNUE_SFNN_PROGRESS_BUCKETS
#define NNUE_SFNN_PROGRESS_BUCKETS 1
#endif
#endif

namespace YaneuraOu::Eval::NNUE {

namespace Features {
// Type checks for lazy updates and Finny tables need only this declaration.
// 遅延更新・Finny Tablesの型判定には前方宣言だけで足りる。
template<Side AssociatedKing> class HalfKA_hm2;
template<Side AssociatedKing> class HalfKA2;
template<Side AssociatedKing> class HalfKP;
template<Side AssociatedKing> class HalfKP_vm;
template<Side AssociatedKing> class HalfKA1;
template<Side AssociatedKing> class HalfKA_hm1;
template<Side AssociatedKing> class HalfKPE9;
class K;
class P;
class A2;
}

#if defined(EVAL_SFNN)
	constexpr int kLayerStacks = LayerStacks;
#else
	constexpr int kLayerStacks = 1;
#endif

#if !defined(NNUE_SFNN2)
	static_assert(kTransformedFeatureDimensions % MaxSimdWidth == 0, "");
#endif
	static_assert(NetworkArchitecture::OutputDimensions == 1, "");
	static_assert(std::is_same_v<NetworkArchitecture::OutputType, i32>, "");

// Feature identity shared by the multi-ply and direct Finny paths.
// 複数手の遅延更新と盤面から直接更新するFinny経路で共用する特徴量の型判定。
inline constexpr bool kUseHalfKAHm2 = std::is_same_v<
  RawFeatures, Features::FeatureSet<Features::HalfKA_hm2<Features::Side::kFriend>>>;
inline constexpr bool kUseHalfKA2 = std::is_same_v<
  RawFeatures, Features::FeatureSet<Features::HalfKA2<Features::Side::kFriend>>>;
inline constexpr bool kUseHalfKP = std::is_same_v<
  RawFeatures, Features::FeatureSet<Features::HalfKP<Features::Side::kFriend>>>;
inline constexpr bool kUseHalfKPvm = std::is_same_v<
  RawFeatures, Features::FeatureSet<Features::HalfKP_vm<Features::Side::kFriend>>>;
inline constexpr bool kUseKP = std::is_same_v<RawFeatures, Features::FeatureSet<Features::K, Features::P>>;
inline constexpr bool kUseKA2 = std::is_same_v<RawFeatures, Features::FeatureSet<Features::K, Features::A2>>;
inline constexpr bool kUseHalfKA1 = std::is_same_v<
  RawFeatures, Features::FeatureSet<Features::HalfKA1<Features::Side::kFriend>>>;
inline constexpr bool kUseHalfKAHm1 = std::is_same_v<
  RawFeatures, Features::FeatureSet<Features::HalfKA_hm1<Features::Side::kFriend>>>;
inline constexpr bool kUseHalfKPE9 = std::is_same_v<
  RawFeatures, Features::FeatureSet<Features::HalfKPE9<Features::Side::kFriend>>>;

#if defined(USE_LAZY_EVALUATE) && USE_LAZY_EVALUATE > 1
    // 複数手の直接更新は、自玉基準のHalfKA_hm2とHalfKA2に対応する。
    inline constexpr bool kUseMultiPly = kUseHalfKAHm2 || kUseHalfKA2;
    inline constexpr bool kUseGenericMultiPly =
      kUseHalfKP || kUseHalfKPvm || kUseHalfKA1 || kUseHalfKAHm1 || kUseKP || kUseKA2;
#else
    inline constexpr bool kUseMultiPly = false;
    inline constexpr bool kUseGenericMultiPly = false;
#endif

	// Trigger for full calculation instead of difference calculation
	// 差分計算の代わりに全計算を行うタイミングのリスト
	constexpr auto kRefreshTriggers = RawFeatures::kRefreshTriggers;
	static_assert(!kUseGenericMultiPly || kRefreshTriggers.size() == 1);

} // namespace YaneuraOu::Eval::NNUE

#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // STOCKFISH

#endif // #ifndef NNUE_ARCHITECTURE_H_INCLUDED
