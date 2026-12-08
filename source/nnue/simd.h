#ifndef NNUE_SIMD_H_INCLUDED
#define NNUE_SIMD_H_INCLUDED

#include "../config.h"

#if defined(USE_AVX2)
    #include <immintrin.h>

#elif defined(USE_SSE41)
    #include <smmintrin.h>

#elif defined(USE_SSSE3)
    #include <tmmintrin.h>

#elif defined(USE_SSE2)
    #include <emmintrin.h>

#elif defined(USE_NEON)
    #include <arm_neon.h>

#elif defined(USE_LASX)
    #include <lasxintrin.h>
    #include <lsxintrin.h>

#elif defined(USE_LSX)
    #include <lsxintrin.h>

#elif defined(USE_RVV)
    #include <riscv_vector.h>

#endif

#include "../types.h"
#include "nnue_common.h"

#if !STOCKFISH
#if defined(USE_WASM_SIMD)
#include "wasm_simd.h"
#endif

// CPU capability switch for NNUE dot-product code. For SFNN H1=7 networks
// (fc0: ->8, packed tail: 14->64->1), measured AVX512VNNI was slower than
// AVX512 maddubs/madd, so only that NNUE shape uses the fallback.
// やねうら王はH1=7のSFNNを現役で使っており、ショートカット込みのfc0は8出力になる。
// Stockfishの対応する疎なAffine層は16出力の倍数を要求し、この8出力構成を対象にしていない。
// H1=7では当時の測定でVNNI版よりmaddubs/madd版が速かったため、その形状だけ既存の経路を使う。
// Stockfishと層幅が異なるので、VNNIの選択条件を無条件に同じにはしない。
#if defined(USE_VNNI) && !defined(NNUE_SFNN_HIDDEN1_7)
    #define USE_NNUE_VNNI
#endif
#endif

// Stockfishと同じ配置・名前空間でNNUEのSIMDヘルパーを提供する。
// FT用のベクトル型・マクロもここに集約し、評価実装から共有する。
// LSX/LASX/RVVのincludeは命令を宣言する。将棋版にはそれぞれ専用の計算経路があるが、
// Stockfishの全SIMD経路が移植済みという意味ではない。
namespace YaneuraOu::Eval::NNUE::SIMD {

#if STOCKFISH
#if defined(USE_AVX2)
    #define USE_PAIR_ACTIVATIONS
#endif

// On x86 with SSSE3 or better, two int8 weight rows can be widened and summed
// into int16 lanes with one unpack + one maddubs (against a vector of ones)
// instead of one sign-extension per row. See apply_feature_pair() in
// nnue_accumulator.cpp and FeatureTransformer::WideningPairOrder.
// Not used on wasm: emscripten emulates maddubs with several instructions.
// SSSE3以降のx86では、2行のint8重みをunpackとmaddubsでint16へ拡張して合算できる。
// 各行を個別に符号拡張する代わりに、1のベクトルを使う。
// 詳細はnnue_accumulator.cppのapply_feature_pair()とWideningPairOrderを参照。
// wasmではmaddubsが複数命令でエミュレートされるため使用しない。
#if defined(USE_SSSE3) && !defined(__wasm__)
    #define USE_PAIRED_WIDENING_ADD
#endif
#endif

// If vector instructions are enabled, we update and refresh the
// accumulator tile by tile such that each tile fits in the CPU's
// vector registers.
// CPUのベクトルレジスタに収まるタイル単位で累積値を更新・再構築する。
#define VECTOR

#ifdef USE_AVX512
using vec_t    = __m512i;
using vec_i8_t = __m256i;
    #define vec_load(a) _mm512_load_si512(a)
    #define vec_store(a, b) _mm512_store_si512(a, b)
    #define vec_convert_8_16(a) _mm512_cvtepi8_epi16(a)
    #define vec_add_16(a, b) _mm512_add_epi16(a, b)
    #define vec_sub_16(a, b) _mm512_sub_epi16(a, b)
    #define vec_mulhi_16(a, b) _mm512_mulhi_epi16(a, b)
    #define vec_zero() _mm512_setzero_epi32()
    #define vec_set_16(a) _mm512_set1_epi16(a)
    #define vec_max_16(a, b) _mm512_max_epi16(a, b)
    #define vec_min_16(a, b) _mm512_min_epi16(a, b)
    #define vec_slli_16(a, b) _mm512_slli_epi16(a, b)
    #define vec_srai_16(a, b) _mm512_srai_epi16(a, b)
    // Inverse permuted at load time
    // 将棋版ではSFNNの通常経路で読み込み時に逆順列を適用する。
    #define vec_packus_16(a, b) _mm512_packus_epi16(a, b)
    #define vec_set_8(a) _mm512_set1_epi8(a)
    #define vec_unpacklo_8(a, b) _mm512_unpacklo_epi8(a, b)
    #define vec_unpackhi_8(a, b) _mm512_unpackhi_epi8(a, b)
    #define vec_maddubs_16(a, b) _mm512_maddubs_epi16(a, b)
    #define vec_xor(a, b) _mm512_xor_si512(a, b)
    #define vec_nnz(a) _mm512_cmpgt_epi32_mask(a, _mm512_setzero_si512())
#if STOCKFISH
    #define NumRegistersSIMD 16
#else
#if defined(NNUE_FT_REGS)
static_assert(NNUE_FT_REGS >= 1 && NNUE_FT_REGS <= 24, "NNUE_FT_REGS must be in [1, 24]");
#define NumRegistersSIMD NNUE_FT_REGS
#else
// Stockfishの16とは異なり、既存のAVX512向け24レジスタ最適化を維持する。
#define NumRegistersSIMD 24
#endif
#endif
    #define MaxChunkSize 64

#elif USE_AVX2
using vec_t    = __m256i;
using vec_i8_t = __m128i;
    #define vec_load(a) _mm256_load_si256(a)
    #define vec_store(a, b) _mm256_store_si256(a, b)
    #define vec_convert_8_16(a) _mm256_cvtepi8_epi16(a)
    #define vec_add_16(a, b) _mm256_add_epi16(a, b)
    #define vec_sub_16(a, b) _mm256_sub_epi16(a, b)
    #define vec_mulhi_16(a, b) _mm256_mulhi_epi16(a, b)
    #define vec_zero() _mm256_setzero_si256()
    #define vec_set_16(a) _mm256_set1_epi16(a)
    #define vec_max_16(a, b) _mm256_max_epi16(a, b)
    #define vec_min_16(a, b) _mm256_min_epi16(a, b)
    #define vec_slli_16(a, b) _mm256_slli_epi16(a, b)
    #define vec_srai_16(a, b) _mm256_srai_epi16(a, b)
    // Inverse permuted at load time
    // 将棋版ではSFNNの通常経路で読み込み時に逆順列を適用する。
    #define vec_packus_16(a, b) _mm256_packus_epi16(a, b)
    #define vec_set_8(a) _mm256_set1_epi8(a)
    #define vec_unpacklo_8(a, b) _mm256_unpacklo_epi8(a, b)
    #define vec_unpackhi_8(a, b) _mm256_unpackhi_epi8(a, b)
    #define vec_maddubs_16(a, b) _mm256_maddubs_epi16(a, b)
    #define vec_xor(a, b) _mm256_xor_si256(a, b)
#if STOCKFISH
    #define vec_nnz(a) \
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a, _mm256_setzero_si256())))
#else
#if defined(USE_NNUE_VNNI) && !defined(USE_AVXVNNI)
#define vec_nnz(a) _mm256_cmpgt_epi32_mask(a, _mm256_setzero_si256())
#else
    #define vec_nnz(a) \
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a, _mm256_setzero_si256())))
#endif
#endif
#if STOCKFISH
    #define NumRegistersSIMD 12
#else
// Stockfishの12とは異なり、既存の16レジスタ設定を維持する。
    #define NumRegistersSIMD 16
#endif
    #define MaxChunkSize 32

#elif USE_SSE2
// Stockfishの12/6とは異なり、既存の64bit/32bit向け16/8レジスタ設定を維持する。
using vec_t    = __m128i;
using vec_i8_t = u64;
    #define vec_load(a) (*(a))
    #define vec_store(a, b) *(a) = (b)
    #define vec_add_16(a, b) _mm_add_epi16(a, b)
    #define vec_sub_16(a, b) _mm_sub_epi16(a, b)
    #define vec_mulhi_16(a, b) _mm_mulhi_epi16(a, b)
    #define vec_zero() _mm_setzero_si128()
    #define vec_set_16(a) _mm_set1_epi16(a)
    #define vec_max_16(a, b) _mm_max_epi16(a, b)
    #define vec_min_16(a, b) _mm_min_epi16(a, b)
    #define vec_slli_16(a, b) _mm_slli_epi16(a, b)
    #define vec_srai_16(a, b) _mm_srai_epi16(a, b)
    #define vec_packus_16(a, b) _mm_packus_epi16(a, b)
    #define vec_set_8(a) _mm_set1_epi8(a)
    #define vec_unpacklo_8(a, b) _mm_unpacklo_epi8(a, b)
    #define vec_unpackhi_8(a, b) _mm_unpackhi_epi8(a, b)
    #define vec_xor(a, b) _mm_xor_si128(a, b)
    #ifdef USE_SSSE3
        #define vec_maddubs_16(a, b) _mm_maddubs_epi16(a, b)
        #define vec_nnz(a) \
            _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(a, _mm_setzero_si128())))
    #endif

    #ifdef __i386__
inline __m128i _mm_cvtsi64_si128(i64 val) {
    return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&val));
}
    #endif

    #ifdef USE_SSE41
        #ifdef __wasm__
            #define vec_convert_8_16(a) wasm_i16x8_load8x8(reinterpret_cast<const void*>(&a))
        #else
            #define vec_convert_8_16(a) _mm_cvtepi8_epi16(_mm_cvtsi64_si128(static_cast<i64>(a)))
        #endif
    #else
// Credit: Yoshie2000
// SSE2では符号ビットを展開して8bit整数を16bitへ拡張する。
inline __m128i vec_convert_8_16(u64 x) {
    __m128i v8   = _mm_cvtsi64_si128(static_cast<i64>(x));
    __m128i sign = _mm_cmpgt_epi8(_mm_setzero_si128(), v8);
    return _mm_unpacklo_epi8(v8, sign);
}
    #endif

#if STOCKFISH
    #define NumRegistersSIMD (Is64Bit ? 12 : 6)
#else
#define NumRegistersSIMD (Is64Bit ? 16 : 8)
#endif
    #define MaxChunkSize 16

#elif USE_NEON
#if STOCKFISH
using vec_i8x8_t __attribute__((may_alias))  = int8x8_t;
using vec_i16x8_t __attribute__((may_alias)) = int16x8_t;
using vec_i8x16_t __attribute__((may_alias)) = int8x16_t;
using vec_u16x8_t __attribute__((may_alias)) = uint16x8_t;
using vec_i32x4_t __attribute__((may_alias)) = int32x4_t;
#else
#if defined(_MSC_VER) && !defined(__clang__)
using vec_i8x8_t  = int8x8_t;
using vec_i16x8_t = int16x8_t;
using vec_i8x16_t = int8x16_t;
using vec_u16x8_t = uint16x8_t;
using vec_i32x4_t = int32x4_t;
#else
using vec_i8x8_t __attribute__((may_alias))  = int8x8_t;
using vec_i16x8_t __attribute__((may_alias)) = int16x8_t;
using vec_i8x16_t __attribute__((may_alias)) = int8x16_t;
using vec_u16x8_t __attribute__((may_alias)) = uint16x8_t;
using vec_i32x4_t __attribute__((may_alias)) = int32x4_t;
#endif
#endif

#if STOCKFISH
using vec_t __attribute__((may_alias))    = int16x8_t;
using vec_i8_t __attribute__((may_alias)) = int8x16_t;
#else
// 現在の将棋版の累積値アクセスでは、既存のエイリアス条件を維持する。
using vec_t = int16x8_t;
#if defined(_MSC_VER) && !defined(__clang__)
using vec_i8_t = int8x16_t;
#else
using vec_i8_t __attribute__((may_alias)) = int8x16_t;
#endif
#endif
#if !STOCKFISH
#if USE_NEON >= 8
// Nonzero masks use the same 32-bit chunks as the x86 sparse input path.
// x86の疎な入力経路と同じ32bitチャンク単位で非ゼロ判定する。
inline unsigned neon_vec_nnz(vec_t a) {
    static constexpr u32 Mask[4] = {1, 2, 4, 8};
    const auto chunks = vreinterpretq_u32_s16(a);
    return vaddvq_u32(vandq_u32(vtstq_u32(chunks, chunks), vld1q_u32(Mask)));
}
#define vec_nnz(a) SIMD::neon_vec_nnz(a)
#endif
#endif
    #define vec_load(a) (*(a))
    #define vec_store(a, b) *(a) = (b)
    #define vec_add_16(a, b) vaddq_s16(a, b)
    #define vec_sub_16(a, b) vsubq_s16(a, b)
    #define vec_mulhi_16(a, b) vqdmulhq_s16(a, b)
    #define vec_zero() vec_t{0}
    #define vec_set_16(a) vdupq_n_s16(a)
    #define vec_max_16(a, b) vmaxq_s16(a, b)
    #define vec_min_16(a, b) vminq_s16(a, b)
    #define vec_slli_16(a, b) vshlq_s16(a, vec_set_16(b))
    #define vec_packus_16(a, b) reinterpret_cast<vec_t>(vcombine_u8(vqmovun_s16(a), vqmovun_s16(b)))
    #define NumRegistersSIMD 16
    #define MaxChunkSize 16

#if STOCKFISH
#ifndef __aarch64__
// Instructions that don't exist on 32-bit ARM
// 32bit ARMにはない高位側の演算を、既存のNEON命令で補う。
inline int16x8_t vaddw_high_s8(int16x8_t a, int8x16_t b) { return vaddw_s8(a, vget_high_s8(b)); }
inline int16x8_t vsubw_high_s8(int16x8_t a, int8x16_t b) { return vsubw_s8(a, vget_high_s8(b)); }
#endif
#else
#if !defined(__aarch64__) && !defined(_M_ARM64)
// Instructions that don't exist on 32-bit ARM
// 32bit ARMにはない高位側の演算を、既存のNEON命令で補う。
inline int16x8_t vaddw_high_s8(int16x8_t a, int8x16_t b) { return vaddw_s8(a, vget_high_s8(b)); }
inline int16x8_t vsubw_high_s8(int16x8_t a, int8x16_t b) { return vsubw_s8(a, vget_high_s8(b)); }
#endif
#endif

#elif USE_LASX
using vec_t    = __m256i;
using vec_i8_t = __m128i;

inline __m256i lasx_load256(const __m256i* a) {
    return __lasx_xvld(reinterpret_cast<const void*>(a), 0);
}

inline void lasx_store256(__m256i* a, __m256i b) { __lasx_xvst(b, reinterpret_cast<void*>(a), 0); }

inline __m256i lasx_packus_16(__m256i a, __m256i b) {
    #if defined(__clang__) && defined(__has_builtin) && __has_builtin(__builtin_lasx_xvssrani_bu_h)
    return (__m256i) __builtin_lasx_xvssrani_bu_h((v32i8) b, (v32i8) a, 0);
    #else
    return __lasx_xvssrani_bu_h(b, a, 0);
    #endif
}

inline __m256i lasx_packus_32(__m256i a, __m256i b) {
    #if defined(__clang__) && defined(__has_builtin) && __has_builtin(__builtin_lasx_xvssrani_hu_w)
    return (__m256i) __builtin_lasx_xvssrani_hu_w((v16i16) b, (v16i16) a, 0);
    #else
    return __lasx_xvssrani_hu_w(b, a, 0);
    #endif
}

    #define vec_load(a) lasx_load256(a)
    #define vec_store(a, b) lasx_store256(a, b)
    #define vec_add_16(a, b) __lasx_xvadd_h(a, b)
    #define vec_sub_16(a, b) __lasx_xvsub_h(a, b)
    #define vec_mulhi_16(a, b) __lasx_xvmuh_h(a, b)
    #define vec_zero() __lasx_xvldi(0)
    #define vec_set_16(a) __lasx_xvreplgr2vr_h(a)
    #define vec_max_16(a, b) __lasx_xvmax_h(a, b)
    #define vec_min_16(a, b) __lasx_xvmin_h(a, b)
    #define vec_slli_16(a, b) __lasx_xvslli_h(a, b)
    // Inverse permuted at load time
    // Stockfishでは読み込み時に逆順列を適用する。
    // 将棋版はこのマクロを使わず、専用の特徴量変換で出力順を整える。
    #define vec_packus_16(a, b) lasx_packus_16(a, b)
    #define vec_nnz(a) lasx_vec_nnz(a)
    #define vec_convert_8_16(a) lasx_cvtepi8_epi16(a)
    #define vec_mulhi_8 __lasx_xvmuh_bu
    #define vec_srli_8 __lasx_xvsrli_b

    #define NumRegistersSIMD 24
    #define MaxChunkSize 32

#if !STOCKFISH
// 将棋版は既存のLoongArch専用経路を使い、汎用VECTOR経路へ切り替えない。
#undef VECTOR
#endif

inline __m256i lasx_cvtepi8_epi16(__m128i a) {
    #if defined(__has_builtin) && __has_builtin(__builtin_lasx_cast_128)
    return __lasx_vext2xv_h_b(__lasx_cast_128(a));
    #elif defined(__GNUC__) && !defined(__clang__)
    __m256i out;
    __asm__("vext2xv.h.b %u0, %u1" : "=f"(out) : "f"(a));
    return out;
    #else
    i64     lo = (i64) __lsx_vpickve2gr_d(a, 0);
    i64     hi = (i64) __lsx_vpickve2gr_d(a, 1);
    __m256i v  = __lasx_xvldi(0);
    v          = __lasx_xvinsgr2vr_d(v, lo, 0);
    v          = __lasx_xvinsgr2vr_d(v, hi, 2);
    return __lasx_xvsllwil_h_b(v, 0);
    #endif
}

inline int lasx_vec_nnz(__m256i a) {
    const __m256i cmp = __lasx_xvslt_w(__lasx_xvldi(0), a);
    const __m256i msk = __lasx_xvmskltz_w(cmp);
    return ((int) __lasx_xvpickve2gr_w(msk, 0)) | (((int) __lasx_xvpickve2gr_w(msk, 4)) << 4);
}

#elif USE_LSX
using vec_t    = __m128i;
using vec_i8_t = u64;

inline __m128i lsx_packus_16(__m128i a, __m128i b) {
    #if defined(__clang__) && defined(__has_builtin) && __has_builtin(__builtin_lsx_vssrani_bu_h)
    return (__m128i) __builtin_lsx_vssrani_bu_h((v16i8) b, (v16i8) a, 0);
    #else
    return __lsx_vssrani_bu_h(b, a, 0);
    #endif
}

inline __m128i lsx_packus_32(__m128i a, __m128i b) {
    #if defined(__clang__) && defined(__has_builtin) && __has_builtin(__builtin_lsx_vssrani_hu_w)
    return (__m128i) __builtin_lsx_vssrani_hu_w((v8i16) b, (v8i16) a, 0);
    #else
    return __lsx_vssrani_hu_w(b, a, 0);
    #endif
}

    #define vec_load(a) (*(a))
    #define vec_store(a, b) *(a) = (b)
    #define vec_add_16(a, b) __lsx_vadd_h(a, b)
    #define vec_sub_16(a, b) __lsx_vsub_h(a, b)
    #define vec_mulhi_16(a, b) __lsx_vmuh_h(a, b)
    #define vec_zero() __lsx_vldi(0)
    #define vec_set_16(a) __lsx_vreplgr2vr_h(a)
    #define vec_max_16(a, b) __lsx_vmax_h(a, b)
    #define vec_min_16(a, b) __lsx_vmin_h(a, b)
    #define vec_slli_16(a, b) __lsx_vslli_h(a, b)
    // Inverse permuted at load time
    // Stockfishでは読み込み時に逆順列を適用する。
    // 将棋版はこのマクロを使わず、専用の特徴量変換で出力順を整える。
    #define vec_packus_16(a, b) lsx_packus_16(a, b)

inline int lsx_vec_nnz(__m128i a) {
    const __m128i cmp = __lsx_vslt_w(__lsx_vldi(0), a);
    const __m128i msk = __lsx_vmskltz_w(cmp);
    return ((int) __lsx_vpickve2gr_w(msk, 0));
}
    #define vec_nnz(a) lsx_vec_nnz(a)

inline __m128i vec_convert_8_16(u64 x) {
    __m128i v = __lsx_vldrepl_d(reinterpret_cast<const void*>(&x), 0);
    return __lsx_vsllwil_h_b(v, 0);
}

    #define vec_mulhi_8 __lsx_vmuh_bu
    #define vec_srli_8 __lsx_vsrli_b

    #define NumRegistersSIMD 24
    #define MaxChunkSize 16

#if !STOCKFISH
// 将棋版は既存のLoongArch専用経路を使い、汎用VECTOR経路へ切り替えない。
#undef VECTOR
#endif

#else
    #undef VECTOR

#endif

#ifdef VECTOR
static_assert(MaxChunkSize == sizeof(vec_t), "MaxChunkSize must equal one vector.");
#endif

#if defined(USE_AVX512)

[[maybe_unused]] static int m512_hadd(__m512i sum, int bias) {
    return _mm512_reduce_add_epi32(sum) + bias;
}

[[maybe_unused]] static void m512_add_dpbusd_epi32(__m512i& acc, __m512i a, __m512i b) {

#if STOCKFISH
    #if defined(USE_VNNI)
    acc = _mm512_dpbusd_epi32(acc, a, b);
    #else
    __m512i product0 = _mm512_maddubs_epi16(a, b);
    product0         = _mm512_madd_epi16(product0, _mm512_set1_epi16(1));
    acc              = _mm512_add_epi32(acc, product0);
    #endif
#else
    // SFNN2 selects VNNI independently of the legacy SFNN H1=7 tuning.
    #if defined(USE_NNUE_VNNI) || (defined(NNUE_SFNN2) && defined(USE_VNNI))
    acc = _mm512_dpbusd_epi32(acc, a, b);
    #else
    __m512i product0 = _mm512_maddubs_epi16(a, b);
    product0         = _mm512_madd_epi16(product0, _mm512_set1_epi16(1));
    acc              = _mm512_add_epi32(acc, product0);
    #endif
#endif
}

#endif

#if defined(USE_AVX2)

[[maybe_unused]] static int m256_hadd(__m256i sum, int bias) {
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    sum128         = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_PERM_BADC));
    sum128         = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_PERM_CDAB));
    return _mm_cvtsi128_si32(sum128) + bias;
}

[[maybe_unused]] static void m256_add_dpbusd_epi32(__m256i& acc, __m256i a, __m256i b) {

#if STOCKFISH
    #if defined(USE_VNNI)
    acc = _mm256_dpbusd_epi32(acc, a, b);
    #else
    __m256i product0 = _mm256_maddubs_epi16(a, b);
    product0         = _mm256_madd_epi16(product0, _mm256_set1_epi16(1));
    acc              = _mm256_add_epi32(acc, product0);
    #endif
#else
    #if defined(USE_NNUE_VNNI)
    acc = _mm256_dpbusd_epi32(acc, a, b);
    #else
    __m256i product0 = _mm256_maddubs_epi16(a, b);
    product0         = _mm256_madd_epi16(product0, _mm256_set1_epi16(1));
    acc              = _mm256_add_epi32(acc, product0);
    #endif
#endif
}

#endif

#if defined(USE_SSSE3)

[[maybe_unused]] static int m128_hadd(__m128i sum, int bias) {
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));  //_MM_PERM_BADC
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));  //_MM_PERM_CDAB
    return _mm_cvtsi128_si32(sum) + bias;
}

[[maybe_unused]] static void m128_add_dpbusd_epi32(__m128i& acc, __m128i a, __m128i b) {
#if STOCKFISH
    #if defined(__wasm_relaxed_simd__)
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(b, a, acc);
    #else
    __m128i product0 = _mm_maddubs_epi16(a, b);
    product0         = _mm_madd_epi16(product0, _mm_set1_epi16(1));
    acc              = _mm_add_epi32(acc, product0);
    #endif
#else
    __m128i product0 = _mm_maddubs_epi16(a, b);
    product0         = _mm_madd_epi16(product0, _mm_set1_epi16(1));
    acc              = _mm_add_epi32(acc, product0);
#endif
}

#endif

#if defined(USE_NEON_DOTPROD)

[[maybe_unused]] static void
dotprod_m128_add_dpbusd_epi32(int32x4_t& acc, int8x16_t a, int8x16_t b) {

    acc = vdotq_s32(acc, a, b);
}
#endif

#if defined(USE_NEON)

[[maybe_unused]] static int neon_m128_reduce_add_epi32(int32x4_t s) {
    #if USE_NEON >= 8
    return vaddvq_s32(s);
    #else
    return s[0] + s[1] + s[2] + s[3];
    #endif
}

[[maybe_unused]] static int neon_m128_hadd(int32x4_t sum, int bias) {
    return neon_m128_reduce_add_epi32(sum) + bias;
}

#endif

#if USE_NEON >= 8
[[maybe_unused]] static void neon_m128_add_dpbusd_epi32(int32x4_t& acc, int8x16_t a, int8x16_t b) {

    int16x8_t product0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t product1 = vmull_high_s8(a, b);
    int16x8_t sum      = vpaddq_s16(product0, product1);
    acc                = vpadalq_s16(acc, sum);
}

#endif

#if defined(USE_LASX)

[[maybe_unused]] static int lasx_m256_hadd(__m256i sum, int bias) {
    __m256i v  = sum;
    v          = __lasx_xvadd_w(v, __lasx_xvshuf4i_w(v, 0x4E));  // [C,D,A,B] per lane
    // 各128bitレーンで32bit要素を[C,D,A,B]に並べ替えて加算する。
    v          = __lasx_xvadd_w(v, __lasx_xvshuf4i_w(v, 0xB1));  // [B,A,D,C] per lane
    // 各128bitレーンで32bit要素を[B,A,D,C]に並べ替えて加算する。
    int lo_sum = (int) __lasx_xvpickve2gr_w(v, 0);
    int hi_sum = (int) __lasx_xvpickve2gr_w(v, 4);
    return lo_sum + hi_sum + bias;
}

[[maybe_unused]] static void lasx_m256_add_dpbusd_epi32(__m256i& acc, __m256i a, __m256i b) {
    __m256i tmp = __lasx_xvmulwev_h_bu_b(a, b);
    tmp         = __lasx_xvmaddwod_h_bu_b(tmp, a, b);
    acc         = __lasx_xvadd_w(acc, __lasx_xvhaddw_w_h(tmp, tmp));
}

#endif  // USE_LASX

#if defined(USE_LSX)

[[maybe_unused]] static int lsx_m128_hadd(__m128i sum, int bias) {
    sum = __lsx_vadd_w(sum, __lsx_vshuf4i_w(sum, 0x4E));  // [C,D,A,B]
    // 32bit要素を[C,D,A,B]に並べ替えて加算する。
    sum = __lsx_vadd_w(sum, __lsx_vshuf4i_w(sum, 0xB1));  // [B,A,D,C]
    // 32bit要素を[B,A,D,C]に並べ替えて加算する。
    return __lsx_vpickve2gr_w(sum, 0) + bias;
}

[[maybe_unused]] static void lsx_m128_add_dpbusd_epi32(__m128i& acc, __m128i a, __m128i b) {
    // tmp[i] = a[2i]*b[2i] + a[2i+1]*b[2i+1]
    // 隣接する2組の積を足し、16bit要素ごとに格納する。
    __m128i tmp = __lsx_vmulwev_h_bu_b(a, b);
    tmp         = __lsx_vmaddwod_h_bu_b(tmp, a, b);
    acc         = __lsx_vadd_w(acc, __lsx_vhaddw_w_h(tmp, tmp));
}

#endif  // USE_LSX

#if STOCKFISH || defined(EVAL_SFNN) || defined(EVAL_NNUE)
// Compute optimal SIMD register count for feature transformer accumulation.
// 特徴量変換の累積値更新に使うSIMDレジスター数を求める。
template<IndexType TransformedFeatureWidth, IndexType HalfDimensions>
class SIMDTiling {
#ifdef VECTOR
        // We use __m* types as template arguments, which causes GCC to emit warnings
        // about losing some attribute information. This is irrelevant to us as we
        // only take their size, so the following pragma are harmless.
        // __m*型のテンプレート引数によるGCCの属性警告を抑制する。ここではサイズのみ使う。
    #if defined(__GNUC__)
        #pragma GCC diagnostic push
        #pragma GCC diagnostic ignored "-Wignored-attributes"
    #endif

    template<typename SIMDRegisterType, typename LaneType, int NumLanes, int MaxRegisters>
    static constexpr int BestRegisterCount() {
        constexpr usize RegisterSize = sizeof(SIMDRegisterType);
        constexpr usize LaneSize     = sizeof(LaneType);

        static_assert(RegisterSize >= LaneSize);
        static_assert(MaxRegisters <= NumRegistersSIMD);
        static_assert(MaxRegisters > 0);
        static_assert(NumRegistersSIMD > 0);
        static_assert(RegisterSize % LaneSize == 0);
        static_assert((NumLanes * LaneSize) % RegisterSize == 0);

        const int ideal = (NumLanes * LaneSize) / RegisterSize;
        if (ideal <= MaxRegisters)
            return ideal;

        // Look for the largest divisor of the ideal register count that is smaller than MaxRegisters
        // idealの約数のうち、上限以下で最大の値を探す。
        for (int divisor = MaxRegisters; divisor > 1; --divisor)
            if (ideal % divisor == 0)
                return divisor;

        return 1;
    }

    #if defined(__GNUC__)
        #pragma GCC diagnostic pop
    #endif

   public:
    static constexpr int NumRegs =
      BestRegisterCount<vec_t, WeightType, TransformedFeatureWidth, NumRegistersSIMD>();

    static constexpr IndexType TileHeight = NumRegs * sizeof(vec_t) / 2;

    static_assert(HalfDimensions % TileHeight == 0, "TileHeight must divide HalfDimensions");
#endif
};
#endif


} // namespace YaneuraOu::Eval::NNUE::SIMD

#endif // NNUE_SIMD_H_INCLUDED
