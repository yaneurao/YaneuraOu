// Common SFNN without PSQT network implementation.
// Architecture headers should only select types and constants.
// PSQTを持たないSFNNネットワークの共通実装。
// 各architectureヘッダーでは型と定数の選択を行う。

#ifndef NNUE_SFNN_NETWORK_H_INCLUDED
#define NNUE_SFNN_NETWORK_H_INCLUDED

#include "../../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

#include "../nnue_common.h"
#include "../layers/affine_transform.h"
#include "../layers/affine_transform_sparse_input.h"
#include "../layers/clipped_relu.h"
#include "../layers/sqr_clipped_relu.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace YaneuraOu::Eval::NNUE {

template <typename Fc0Layer, IndexType Hidden1Dims, IndexType Hidden2Dims, bool PackedTail>
struct SfnnNetworkBuffer;

template <typename Fc0Layer, IndexType Hidden1Dims, IndexType Hidden2Dims>
struct alignas(CacheLineSize) SfnnNetworkBuffer<Fc0Layer, Hidden1Dims, Hidden2Dims, false> {
	alignas(CacheLineSize) typename Fc0Layer::OutputBuffer fc_0_out;
	alignas(CacheLineSize) typename Layers::SqrClippedReLU<Hidden1Dims>::OutputType
	    ac_sqr_0_out[ceil_to_multiple<IndexType>(Hidden1Dims * 2, 32)];
	alignas(CacheLineSize) typename Layers::AffineTransform<Hidden1Dims * 2, Hidden2Dims>::OutputBuffer fc_1_out;
	alignas(CacheLineSize) typename Layers::ClippedReLU<Hidden2Dims>::OutputBuffer ac_1_out;
	alignas(CacheLineSize) typename Layers::AffineTransform<Hidden2Dims, 1>::OutputBuffer fc_2_out;
};

template <typename Fc0Layer, IndexType Hidden1Dims, IndexType Hidden2Dims>
struct alignas(CacheLineSize) SfnnNetworkBuffer<Fc0Layer, Hidden1Dims, Hidden2Dims, true> {
	alignas(CacheLineSize) typename Fc0Layer::OutputBuffer fc_0_out;
	alignas(CacheLineSize) typename Layers::AffineTransform<Hidden2Dims, 1>::OutputBuffer fc_2_out;
};

// 📝 fc_0(L1)に足す、FTの出力とは別の 0/1 の入力 (L1 extra inputs。以下 l1x)。
//     アーキテクチャ名の最後に付ける次の6つがあり、いくつでも組み合わせられる。
//     (ただし _l1pawnfile と _l1pawnrank は一緒に使えない。_l1pawnrank が _l1pawnfile の内容を含むため)
//       _l1decl      : 入玉宣言(27点法)の点数と枚数。手番側16 + 相手側16 = 32個
//       _l1kingpos   : 玉の段と筋。手番側12 + 相手側12 = 24個
//       _l1hand      : 持ち駒の枚数。手番側38 + 相手側38 = 76個
//       _l1progressN : 進行度。N-1個 (Nは2,3,4,8,16,32)
//       _l1pawnfile  : 筋ごとの歩の有無。手番側9 + 相手側9 = 18個
//       _l1pawnrank  : 筋ごとの歩の有無と段。手番側72 + 相手側72 = 144個
//     入力はこの順 (decl , kingpos , hand , progress , pawnfile , pawnrank) に並べる。
//     (最大 32+24+76+31+144 = 307個)
//     fc_0の入力に、これらを 0/127 の入力として足したのと同じ計算をする。
//     fc_0そのものは変えずに、立っているbitの重み(127倍)をfc_0の出力に足すので、
//     fc_0の高速経路(TwoByte/FourByte/AVX-512)はそのまま使える。
//     bitの定義は network.cpp の l1x_counts_for_nnue() と BulletOu の sfnn_l1x_bits() で同じにすること。
//
//     L1xSpec (u32) : bit0 = _l1decl , bit1 = _l1kingpos , bit2 = _l1hand , bit3 = _l1progressN ,
//                     bit4 = _l1pawnfile , bit5 = _l1pawnrank , bit8..15 = _l1progressN の N
constexpr u32       kSfnnL1xDecl           = 1u << 0;  // _l1decl
constexpr u32       kSfnnL1xKingPos        = 1u << 1;  // _l1kingpos
constexpr u32       kSfnnL1xHand           = 1u << 2;  // _l1hand
constexpr u32       kSfnnL1xProgress       = 1u << 3;  // _l1progressN
constexpr u32       kSfnnL1xPawnFile       = 1u << 4;  // _l1pawnfile
constexpr u32       kSfnnL1xPawnRank       = 1u << 5;  // _l1pawnrank
constexpr IndexType kSfnnL1xDeclDims       = 32;
constexpr IndexType kSfnnL1xKingPosDims    = 24;
constexpr IndexType kSfnnL1xHandDims       = 76;
constexpr IndexType kSfnnL1xPawnFileDims   = 18;
constexpr IndexType kSfnnL1xPawnRankDims   = 144;
constexpr u32       kSfnnL1xDeclMagic      = 0x4344314Cu;  // "L1DC"
constexpr u32       kSfnnL1xKingPosMagic   = 0x504B314Cu;  // "L1KP"
constexpr u32       kSfnnL1xHandMagic      = 0x4448314Cu;  // "L1HD"
constexpr u32       kSfnnL1xProgressMagic  = 0x4750314Cu;  // "L1PG"
constexpr u32       kSfnnL1xPawnFileMagic  = 0x4650314Cu;  // "L1PF"
constexpr u32       kSfnnL1xPawnRankMagic  = 0x5250314Cu;  // "L1PR"
constexpr u32       kSfnnL1xDeclHashXor    = 0x1DEC1A12u;
constexpr u32       kSfnnL1xKingPosHashXor = 0x2B9F0C47u;
constexpr u32       kSfnnL1xHandHashXor    = 0x4A3D5E61u;
constexpr u32       kSfnnL1xProgressHashXor = 0x6B1F2C00u;  // これに N を xor する
constexpr u32       kSfnnL1xPawnFileHashXor = 0x3C5A7E19u;
constexpr u32       kSfnnL1xPawnRankHashXor = 0x5D2B91E3u;
// 入力の数の上限 (BulletOu の SFNN_L1X_MAX_DIMS と同じ)
constexpr IndexType kSfnnL1xMaxDims        = 512;

constexpr IndexType sfnn_l1x_progress_buckets(u32 spec) {
	return (spec & kSfnnL1xProgress) ? IndexType((spec >> 8) & 0xFF) : 0;
}
constexpr IndexType sfnn_l1x_progress_dims(u32 spec) {
	return (spec & kSfnnL1xProgress) ? sfnn_l1x_progress_buckets(spec) - 1 : 0;
}
constexpr IndexType sfnn_l1x_dims(u32 spec) {
	return ((spec & kSfnnL1xDecl) ? kSfnnL1xDeclDims : 0) + ((spec & kSfnnL1xKingPos) ? kSfnnL1xKingPosDims : 0)
	     + ((spec & kSfnnL1xHand) ? kSfnnL1xHandDims : 0) + sfnn_l1x_progress_dims(spec)
	     + ((spec & kSfnnL1xPawnFile) ? kSfnnL1xPawnFileDims : 0) + ((spec & kSfnnL1xPawnRank) ? kSfnnL1xPawnRankDims : 0);
}
constexpr u32 sfnn_l1x_hash_xor(u32 spec) {
	return ((spec & kSfnnL1xDecl) ? kSfnnL1xDeclHashXor : 0u) ^ ((spec & kSfnnL1xKingPos) ? kSfnnL1xKingPosHashXor : 0u)
	     ^ ((spec & kSfnnL1xHand) ? kSfnnL1xHandHashXor : 0u)
	     ^ ((spec & kSfnnL1xProgress) ? (kSfnnL1xProgressHashXor ^ u32(sfnn_l1x_progress_buckets(spec))) : 0u)
	     ^ ((spec & kSfnnL1xPawnFile) ? kSfnnL1xPawnFileHashXor : 0u) ^ ((spec & kSfnnL1xPawnRank) ? kSfnnL1xPawnRankHashXor : 0u);
}

// 🚀 l1xの入力は、どれも「温度計」の区間 (segment) を並べたものになっている。
//     (_l1pawnfile は長さ1の区間を18個並べたもの)
//     区間のなかで立っている bit は、いつも「下から n 個」なので、局面の入力は区間ごとの n で表せる。
//     そこで、評価時には bit を作らずに区間ごとの n だけを求め、
//     読み込み時に作っておいた「その区間の下から n 個の重みの和 (127倍)」を区間ごとに1回足す。
//     (整数の結果は、bit ごとに 127 × 重み を足すのと同じ)
//
//     区間の並び (どれも手番側が先、相手側が後。bit の並びと同じ順):
//       _l1decl      : d (12) , e (4)                                 × 2
//       _l1kingpos   : r (8) , f (4)                                  × 2
//       _l1hand      : 歩 (18) , 香 (4) , 桂 (4) , 銀 (4) , 金 (4) , 角 (2) , 飛 (2)  × 2
//       _l1progressN : b (N-1)
//       _l1pawnfile  : 筋 f = 0..8 に歩があるか (1)                     × 2
//       _l1pawnrank  : 筋 f = 0..8 の歩の a + 1 (8)                     × 2
constexpr IndexType kSfnnL1xMaxSegments = 4 + 4 + 14 + 1 + 18 + 18;

struct SfnnL1xSegments {
	IndexType count = 0;
	IndexType rows  = 0;                     // 表の行数 (区間ごとに 長さ + 1 行。n = 0 の行は 0)
	u16       len[kSfnnL1xMaxSegments] = {};  // 区間の長さ (bit の数)
	u16       bit[kSfnnL1xMaxSegments] = {};  // 区間の最初の bit
	u16       row[kSfnnL1xMaxSegments] = {};  // 表のなかで、その区間の n = 0 の行

	constexpr void add(IndexType l) {
		len[count] = u16(l);
		bit[count] = u16(count == 0 ? 0 : bit[count - 1] + len[count - 1]);
		row[count] = u16(rows);
		rows += l + 1;
		++count;
	}
};

constexpr SfnnL1xSegments sfnn_l1x_segments(u32 spec) {
	SfnnL1xSegments s;
	for (int side = 0; side < 2; ++side)
		if (spec & kSfnnL1xDecl) { s.add(12); s.add(4); }
	for (int side = 0; side < 2; ++side)
		if (spec & kSfnnL1xKingPos) { s.add(8); s.add(4); }
	for (int side = 0; side < 2; ++side)
		if (spec & kSfnnL1xHand) { s.add(18); s.add(4); s.add(4); s.add(4); s.add(4); s.add(2); s.add(2); }
	if (spec & kSfnnL1xProgress) s.add(sfnn_l1x_progress_dims(spec));
	for (int i = 0; i < 18; ++i)
		if (spec & kSfnnL1xPawnFile) s.add(1);
	for (int i = 0; i < 18; ++i)
		if (spec & kSfnnL1xPawnRank) s.add(8);
	return s;
}

// propagate*()に渡すbufferの後ろに、区間ごとの n を置く。
template <typename BaseBuffer, IndexType Segments>
struct SfnnL1xBuffer : BaseBuffer {
	u8 l1x_counts[Segments];
};
template <typename BaseBuffer>
struct SfnnL1xBuffer<BaseBuffer, 0> : BaseBuffer {};

template <typename Fc0Layer, IndexType InputDims, IndexType Hidden1Dims, IndexType Hidden2Dims,
          bool UseShortcut = (Hidden1Dims % 8 == 7), u32 L1xSpec = 0>
struct SfnnNetwork {
	Fc0Layer fc_0;
	Layers::ClippedReLU<Hidden1Dims> ac_0;
	Layers::SqrClippedReLU<Hidden1Dims> ac_sqr_0;
	Layers::AffineTransform<Hidden1Dims * 2, Hidden2Dims> fc_1;
	Layers::ClippedReLU<Hidden2Dims> ac_1;
	Layers::AffineTransform<Hidden2Dims, 1> fc_2;

	using OutputType = i32;
	static constexpr IndexType OutputDimensions = 1;
	static constexpr IndexType TransformedFeatureDimensions = InputDims;
	static constexpr IndexType kHidden1Dims = Hidden1Dims;
	static constexpr IndexType FC_1_OUTPUTS = Hidden2Dims;
	static constexpr bool kUseShortcut = UseShortcut;
	// Stockfishと同じくfc_0の物理的な出力数。ショートカットがある場合はその1出力も含む。
	static constexpr IndexType FC_0_OUTPUTS = kHidden1Dims + (kUseShortcut ? 1 : 0);
	static constexpr u32       kL1xSpec   = L1xSpec;
	static constexpr IndexType kL1xInputs = sfnn_l1x_dims(L1xSpec);
	// 温度計の区間 (sfnn_l1x_segments() を参照)
	static constexpr SfnnL1xSegments kL1xSeg      = sfnn_l1x_segments(L1xSpec);
	static constexpr IndexType       kL1xSegments = kL1xSeg.count;
	static_assert(kL1xSegments == 0 || kL1xSeg.bit[kL1xSegments - 1] + kL1xSeg.len[kL1xSegments - 1] == kL1xInputs,
	              "SFNN l1x segments must cover all inputs");
	static_assert((kL1xSpec & ~(kSfnnL1xDecl | kSfnnL1xKingPos | kSfnnL1xHand | kSfnnL1xProgress
	                            | kSfnnL1xPawnFile | kSfnnL1xPawnRank | 0xFF00u)) == 0,
	              "unknown SFNN l1x input group");
	static_assert(!((kL1xSpec & kSfnnL1xPawnFile) && (kL1xSpec & kSfnnL1xPawnRank)),
	              "SFNN l1pawnfile and l1pawnrank cannot be used together (l1pawnrank includes l1pawnfile)");
	static_assert(!(kL1xSpec & kSfnnL1xProgress)
	              || sfnn_l1x_progress_buckets(kL1xSpec) == 2 || sfnn_l1x_progress_buckets(kL1xSpec) == 3
	              || sfnn_l1x_progress_buckets(kL1xSpec) == 4 || sfnn_l1x_progress_buckets(kL1xSpec) == 8
	              || sfnn_l1x_progress_buckets(kL1xSpec) == 16 || sfnn_l1x_progress_buckets(kL1xSpec) == 32,
	              "SFNN l1progressN must be N = 2, 3, 4, 8, 16 or 32");
	static_assert(kL1xInputs <= kSfnnL1xMaxDims, "SFNN l1x inputs must be at most 512");

	// l1xの入力の重み。[bit][fc_0の出力] の順。nn.binと同じ形。(kL1xInputs == 0 のときは使わない)
	std::int8_t l1x_w[kL1xInputs > 0 ? kL1xInputs * FC_0_OUTPUTS : 1];

	// 評価時に足す表。[区間の row + n][fc_0の出力] = 127 × (その区間の下から n 個の bit の重みの和)
	// (n = 0 の行は 0。読み込み時に l1x_w から作る)
	alignas(CacheLineSize) i32 l1x_table[kL1xInputs > 0 ? kL1xSeg.rows : 1][FC_0_OUTPUTS];

	void build_l1x_table() {
		if constexpr (kL1xInputs > 0) {
			for (IndexType s = 0; s < kL1xSegments; ++s)
				for (IndexType o = 0; o < FC_0_OUTPUTS; ++o) {
					i32 sum = 0;
					l1x_table[kL1xSeg.row[s]][o] = 0;
					for (IndexType k = 0; k < kL1xSeg.len[s]; ++k) {
						sum += 127 * static_cast<i32>(l1x_w[(kL1xSeg.bit[s] + k) * FC_0_OUTPUTS + o]);
						l1x_table[kL1xSeg.row[s] + k + 1][o] = sum;
					}
				}
		}
	}

	static_assert(kHidden1Dims % 8 == 0 || kHidden1Dims % 8 == 7,
	              "SFNN H1 must be 8n without shortcut, or 8n-1 with shortcut.");
	static_assert(kUseShortcut == (kHidden1Dims % 8 == 7),
	              "SFNN shortcut is enabled only when H1 is 8n-1.");

#if defined(USE_AVX512)
	static constexpr bool kUsePackedTail = FC_1_OUTPUTS == 64;
#else
	static constexpr bool kUsePackedTail = false;
#endif

	using Buffer = SfnnL1xBuffer<SfnnNetworkBuffer<Fc0Layer, kHidden1Dims, FC_1_OUTPUTS, kUsePackedTail>,
	                               kL1xSegments>;
	static constexpr usize BufferSize = sizeof(Buffer);

	static constexpr u32 get_hash_value() {
		return 0x6333718Au ^ sfnn_l1x_hash_xor(kL1xSpec);
	}

	// l1xの入力 (区間ごとの n) を、propagate*()に渡すbufferに書いておく。(kL1xInputs > 0 のときだけ使う)
	// counts : kL1xSegments 個。counts[s] は 0..区間 s の長さ。
	static void set_l1x_counts([[maybe_unused]] char* buffer, [[maybe_unused]] const u8* counts) {
		if constexpr (kL1xSegments > 0) {
			auto& buf = *reinterpret_cast<Buffer*>(buffer);
			std::memcpy(buf.l1x_counts, counts, kL1xSegments);
		}
	}

	// nn.binでは、fc_0の後ろに、有効なグループごとに
	// (_l1decl , _l1kingpos , _l1hand , _l1progressN , _l1pawnfile , _l1pawnrank の順)
	//   u32 magic , u32 入力数 , int8 w[入力数][fc_0の出力数]
	// を置く。
	static bool read_l1x_block(std::istream& stream, u32 magic, IndexType dims, std::int8_t* w) {
		const u32 m = read_little_endian<u32>(stream);
		const u32 d = read_little_endian<u32>(stream);
		if (!stream || m != magic || d != dims)
			return false;
		stream.read(reinterpret_cast<char*>(w), std::streamsize(dims) * FC_0_OUTPUTS);
		return !stream.fail();
	}

	static bool write_l1x_block(std::ostream& stream, u32 magic, IndexType dims, const std::int8_t* w) {
		write_little_endian<u32>(stream, magic);
		write_little_endian<u32>(stream, dims);
		stream.write(reinterpret_cast<const char*>(w), std::streamsize(dims) * FC_0_OUTPUTS);
		return !stream.fail();
	}

	// 有効なグループを、並びの順に f(magic, 入力数) で呼び出す。f が false を返したらそこでやめる。
	template <typename F>
	static bool for_each_l1x_group(F&& f) {
		if constexpr (kL1xSpec & kSfnnL1xDecl)
			if (!f(kSfnnL1xDeclMagic, kSfnnL1xDeclDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xKingPos)
			if (!f(kSfnnL1xKingPosMagic, kSfnnL1xKingPosDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xHand)
			if (!f(kSfnnL1xHandMagic, kSfnnL1xHandDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xProgress)
			if (!f(kSfnnL1xProgressMagic, sfnn_l1x_progress_dims(kL1xSpec))) return false;
		if constexpr (kL1xSpec & kSfnnL1xPawnFile)
			if (!f(kSfnnL1xPawnFileMagic, kSfnnL1xPawnFileDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xPawnRank)
			if (!f(kSfnnL1xPawnRankMagic, kSfnnL1xPawnRankDims)) return false;
		return true;
	}

	bool read_l1x_parameters([[maybe_unused]] std::istream& stream) {
		if constexpr (kL1xInputs > 0) {
			std::int8_t* w = l1x_w;
			const bool ok = for_each_l1x_group([&](u32 magic, IndexType dims) {
				if (!read_l1x_block(stream, magic, dims, w))
					return false;
				w += dims * FC_0_OUTPUTS;
				return true;
			});
			if (ok)
				build_l1x_table();
			return ok;
		}
		return true;
	}

	bool write_l1x_parameters([[maybe_unused]] std::ostream& stream) const {
		if constexpr (kL1xInputs > 0) {
			const std::int8_t* w = l1x_w;
			return for_each_l1x_group([&](u32 magic, IndexType dims) {
				if (!write_l1x_block(stream, magic, dims, w))
					return false;
				w += dims * FC_0_OUTPUTS;
				return true;
			});
		}
		return true;
	}

	bool read_parameters(std::istream& stream) {
		return fc_0.read_parameters(stream) && read_l1x_parameters(stream)
            && ac_0.read_parameters(stream)
            && fc_1.read_parameters(stream) && ac_1.read_parameters(stream)
            && fc_2.read_parameters(stream);
	}

	bool write_parameters(std::ostream& stream) const {
		return fc_0.write_parameters(stream) && write_l1x_parameters(stream)
            && ac_0.write_parameters(stream)
            && fc_1.write_parameters(stream) && ac_1.write_parameters(stream)
            && fc_2.write_parameters(stream);
	}

	static typename decltype(ac_0)::OutputType clipped_relu_value(i32 value) {
		const auto shifted = value >> WeightScaleBits;
		if (shifted <= 0)
			return 0;
		if (shifted >= 127)
			return 127;
		return static_cast<typename decltype(ac_0)::OutputType>(shifted);
	}

	static typename decltype(ac_sqr_0)::OutputType sqr_clipped_relu_value(i32 value) {
		const auto sqr = (static_cast<long long>(value) * value) >> (2 * WeightScaleBits + 7);
		return static_cast<typename decltype(ac_sqr_0)::OutputType>(sqr >= 127 ? 127 : sqr);
	}

	void make_hidden1_input(const typename decltype(fc_0)::OutputType* input,
	                      typename decltype(ac_sqr_0)::OutputType* output) const {
		ac_sqr_0.propagate_pair(input, output, output + kHidden1Dims);
		std::fill(output + kHidden1Dims * 2,
		          output + ceil_to_multiple<IndexType>(kHidden1Dims * 2, 32),
		          typename decltype(ac_sqr_0)::OutputType{0});
	}

	static void make_hidden1_input_packed(const typename decltype(fc_0)::OutputType* input,
	                                   u32* output) {
		constexpr IndexType kPackedWords = ceil_to_multiple<IndexType>(kHidden1Dims * 2, 8) / 4;
		if constexpr (kHidden1Dims == 7) {
			const auto s0 = static_cast<u32>(sqr_clipped_relu_value(input[0]));
			const auto s1 = static_cast<u32>(sqr_clipped_relu_value(input[1]));
			const auto s2 = static_cast<u32>(sqr_clipped_relu_value(input[2]));
			const auto s3 = static_cast<u32>(sqr_clipped_relu_value(input[3]));
			const auto s4 = static_cast<u32>(sqr_clipped_relu_value(input[4]));
			const auto s5 = static_cast<u32>(sqr_clipped_relu_value(input[5]));
			const auto s6 = static_cast<u32>(sqr_clipped_relu_value(input[6]));
			const auto c0 = static_cast<u32>(clipped_relu_value(input[0]));
			const auto c1 = static_cast<u32>(clipped_relu_value(input[1]));
			const auto c2 = static_cast<u32>(clipped_relu_value(input[2]));
			const auto c3 = static_cast<u32>(clipped_relu_value(input[3]));
			const auto c4 = static_cast<u32>(clipped_relu_value(input[4]));
			const auto c5 = static_cast<u32>(clipped_relu_value(input[5]));
			const auto c6 = static_cast<u32>(clipped_relu_value(input[6]));
			output[0] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
			output[1] = s4 | (s5 << 8) | (s6 << 16) | (c0 << 24);
			output[2] = c1 | (c2 << 8) | (c3 << 16) | (c4 << 24);
			output[3] = c5 | (c6 << 8);
		} else {
			std::memset(output, 0, kPackedWords * sizeof(u32));
			auto bytes = reinterpret_cast<typename decltype(ac_sqr_0)::OutputType*>(output);
			for (IndexType i = 0; i < kHidden1Dims; ++i)
				bytes[i] = sqr_clipped_relu_value(input[i]);
			for (IndexType i = 0; i < kHidden1Dims; ++i)
				bytes[kHidden1Dims + i] = clipped_relu_value(input[i]);
		}
	}

	// 立っているl1xのbitの重みを、fc_0の出力に足す。
	// (fc_0の入力に0/127の入力を足して計算するのと同じ整数の結果になる)
	template <typename BufferType>
	void add_l1x([[maybe_unused]] BufferType& buf) const {
		if constexpr (kL1xInputs > 0) {
			// 区間ごとに、表の1行 (下から n 個の重みの和) を足す。n = 0 の行は 0 なので、分岐しないで足す。
			i32 acc[FC_0_OUTPUTS] = {};
			for (IndexType s = 0; s < kL1xSegments; ++s) {
				ASSERT_LV3(buf.l1x_counts[s] <= kL1xSeg.len[s]);
				const i32* row = l1x_table[kL1xSeg.row[s] + buf.l1x_counts[s]];
				for (IndexType o = 0; o < FC_0_OUTPUTS; ++o)
					acc[o] += row[o];
			}
			for (IndexType o = 0; o < FC_0_OUTPUTS; ++o)
				buf.fc_0_out[o] += acc[o];
		}
	}

	template <typename BufferType>
	const OutputType* propagate_tail(BufferType& buf) const {
		add_l1x(buf);
		if constexpr (kUsePackedTail) {
			u32 ac_sqr_0_packed[ceil_to_multiple<IndexType>(kHidden1Dims * 2, 8) / 4];
			make_hidden1_input_packed(buf.fc_0_out, ac_sqr_0_packed);
			fc_1.propagate_clipped_relu_packed_to_output(ac_sqr_0_packed, fc_2, buf.fc_2_out);
		} else {
			make_hidden1_input(buf.fc_0_out, buf.ac_sqr_0_out);
			fc_1.propagate(buf.ac_sqr_0_out, buf.fc_1_out);
			ac_1.propagate(buf.fc_1_out, buf.ac_1_out);
			fc_2.propagate(buf.ac_1_out, buf.fc_2_out);
		}

		if constexpr (kUseShortcut)
			buf.fc_2_out[0] += buf.fc_0_out[kHidden1Dims];
		return buf.fc_2_out;
	}

	const OutputType* propagate(const TransformedFeatureType* transformedFeatures, char* buffer) const {
		auto& buf = *reinterpret_cast<Buffer*>(buffer);
		fc_0.propagate(transformedFeatures, buf.fc_0_out);
		return propagate_tail(buf);
	}

#if defined(USE_AVX512)
	template <typename AccumulationType>
	const OutputType* propagate_from_accumulator(const AccumulationType& accumulation,
	                                           Color sideToMove,
	                                           char* buffer) const {
		auto& buf = *reinterpret_cast<Buffer*>(buffer);
#if defined(NNUE_SFNN_FUSED_FT)
		if constexpr (FC_0_OUTPUTS == 16
		              && std::is_same_v<Fc0Layer, Layers::AffineTransformSparseInput<TransformedFeatureDimensions, 16>>)
			fc_0.template propagate_sfnn16_from_accumulator<TransformedFeatureDimensions>(accumulation, sideToMove, buf.fc_0_out);
		else
			fc_0.template propagate_sfnn_from_accumulator<TransformedFeatureDimensions>(accumulation, sideToMove, buf.fc_0_out);
#else
		fc_0.template propagate_sfnn_from_accumulator<TransformedFeatureDimensions>(accumulation, sideToMove, buf.fc_0_out);
#endif
		return propagate_tail(buf);
	}
#endif
};

} // namespace YaneuraOu::Eval::NNUE

#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // NNUE_SFNN_NETWORK_H_INCLUDED
