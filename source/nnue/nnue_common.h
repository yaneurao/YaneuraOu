// Constants used in NNUE evaluation function
// NNUE評価関数で用いる定数など

#ifndef NNUE_COMMON_H_INCLUDED
#define NNUE_COMMON_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <type_traits>

#include "../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#include "../misc.h"
#include "../types.h"

#if defined(USE_AVX2)
    #include <immintrin.h>

#elif defined(USE_SSE41)
    #include <smmintrin.h>

#elif defined(USE_SSSE3)
    #include <tmmintrin.h>

#elif defined(USE_SSE2)
    #include <emmintrin.h>

#elif defined(USE_LASX)
    #include <lasxintrin.h>
    #include <lsxintrin.h>

#elif defined(USE_LSX)
    #include <lsxintrin.h>

#elif defined(USE_NEON)
    #include <arm_neon.h>
#endif

namespace YaneuraOu::Eval::NNUE {

using BiasType         = i16;
#if STOCKFISH
using ThreatWeightType = i8;
using WeightType       = i8;
#else
// StockfishのFT重み型はi8だが、将棋用nn.binはi16を使う。SPARSE8でもファイル形式は変えない。
using WeightType = i16;
#endif
using IndexType        = u32;

// Version of the evaluation file
// 評価関数ファイルのバージョン。
#if STOCKFISH
constexpr u32 Version = 0x6A448AFAu;
#else
// 既存の将棋用nn.binとの互換性を保つ。
#if defined(ENABLE_SFNN_16BIT_WEIGHT)
constexpr u32 Version = 0x7AF32F17u;
#else
constexpr u32 Version = 0x7AF32F16u;
#endif
#endif

// Constant used in evaluation value calculation
// 評価値の計算で利用する定数。
// 将棋版の可変のFV_SCALEはnetwork.hで宣言する。
#if STOCKFISH
constexpr int OutputScale     = 16;
#endif
constexpr int WeightScaleBits = 6;
#if STOCKFISH
constexpr int FtMaxVal        = 255;
constexpr int HiddenOneVal    = 128;
#endif

// Size of cache line (in bytes)
// キャッシュラインのサイズ（バイト単位）
constexpr usize CacheLineSize = 64;

#if STOCKFISH
// clang-format off
// Orient a square according to perspective
// Reflect kings on files a..d, so that it lands on e..h
// 視点に応じて升の向きを変える。
// 玉がa～d筋にある場合は左右反転し、e～h筋に配置する。
alignas(CacheLineSize) inline constexpr u8 OrientTBL[SQUARE_NB] = {
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
};
// clang-format on
#endif

constexpr usize MaxSimdWidth = 32;

// Type of input feature after conversion
// 変換後の入力特徴量の型
using TransformedFeatureType = u8;

// Round n up to be a multiple of base
// n以上で最小のbaseの倍数を求める。
template<typename IntType>
constexpr IntType ceil_to_multiple(IntType n, IntType base) {
    return (n + base - 1) / base * base;
}


// Utility to read an integer (signed or unsigned, any size)
// from a stream in little-endian order. We swap the byte order after the read if
// necessary to return a result with the byte ordering of the compiling machine.
// little-endianで整数を読み込み、実行環境のバイト順に変換して返す。
template<typename IntType>
inline IntType read_little_endian(std::istream& stream) {
    IntType result;

    if (IsLittleEndian)
        stream.read(reinterpret_cast<char*>(&result), sizeof(IntType));
    else
    {
        u8                            u[sizeof(IntType)];
        std::make_unsigned_t<IntType> v = 0;

        stream.read(reinterpret_cast<char*>(u), sizeof(IntType));
        for (usize i = 0; i < sizeof(IntType); ++i)
            v = (v << 8) | u[sizeof(IntType) - i - 1];

        std::memcpy(&result, &v, sizeof(IntType));
    }

    return result;
}


// Utility to write an integer (signed or unsigned, any size)
// to a stream in little-endian order. We swap the byte order before the write if
// necessary to always write in little-endian order, independently of the byte
// ordering of the compiling machine.
// 整数をlittle-endianへ変換して書き込む。実行環境のバイト順には依存しない。
template<typename IntType>
inline void write_little_endian(std::ostream& stream, IntType value) {

    if (IsLittleEndian)
        stream.write(reinterpret_cast<const char*>(&value), sizeof(IntType));
    else
    {
        u8                            u[sizeof(IntType)];
        std::make_unsigned_t<IntType> v = value;

        usize i = 0;
        // if constexpr to silence the warning about shift by 8
        // 1byte型では8bitシフトを実体化せず、警告を避ける。
        if constexpr (sizeof(IntType) > 1)
        {
            for (; i + 1 < sizeof(IntType); ++i)
            {
                u[i] = u8(v);
                v >>= 8;
            }
        }
        u[i] = u8(v);

        stream.write(reinterpret_cast<char*>(u), sizeof(IntType));
    }
}


// Read integers in bulk from a little-endian stream.
// This reads N integers from stream s and puts them in array out.
// little-endianの整数をまとめて読み込み、配列outへ格納する。
template<typename IntType>
inline void read_little_endian(std::istream& stream, IntType* out, usize count) {
    if (IsLittleEndian)
        stream.read(reinterpret_cast<char*>(out), sizeof(IntType) * count);
    else
        for (usize i = 0; i < count; ++i)
            out[i] = read_little_endian<IntType>(stream);
}


// Write integers in bulk to a little-endian stream.
// This takes N integers from array values and writes them on stream s.
// 配列valuesの整数をまとめてlittle-endianで書き込む。
template<typename IntType>
inline void write_little_endian(std::ostream& stream, const IntType* values, usize count) {
    if (IsLittleEndian)
        stream.write(reinterpret_cast<const char*>(values), sizeof(IntType) * count);
    else
        for (usize i = 0; i < count; ++i)
            write_little_endian<IntType>(stream, values[i]);
}

#if !STOCKFISH
// Compatibility reader for existing shogi SFNN files; current Stockfish no longer uses LEB128.
// 既存の将棋用SFNNファイルとの互換性を保つ読み込み処理。現行StockfishではLEB128を使わない。
// LEB128圧縮データを識別するためのmagic string。
inline constexpr char Leb128MagicString[] = "COMPRESSED_LEB128";
inline constexpr usize Leb128MagicStringSize = sizeof(Leb128MagicString) - 1;

// 将棋用FTファイルのsigned LEB128形式を読み込む。
template<typename IntType>
inline void read_leb_128(std::istream& stream, IntType* out, usize count) {
    static_assert(std::is_signed_v<IntType>, "Not implemented for unsigned types");
    static_assert(sizeof(IntType) <= 4, "Not implemented for types larger than 32 bit");

    // Stockfishの旧LEB128リーダーと同様に、識別文字列と読み込めた長さを確認する。
    char leb128MagicString[Leb128MagicStringSize];
    stream.read(leb128MagicString, Leb128MagicStringSize);
    if (stream.gcount() != Leb128MagicStringSize
        || std::strncmp(Leb128MagicString, leb128MagicString, Leb128MagicStringSize) != 0)
    {
        stream.setstate(std::ios::failbit);
        return;
    }

    // 短い長さフィールドも、未初期化の値を使わず読み込みエラーにする。
    std::array<u8, 4> sizeBytes{};
    stream.read(reinterpret_cast<char*>(sizeBytes.data()), sizeBytes.size());
    if (!stream)
        return;
    u32 bytes_left = u32(sizeBytes[0]) | (u32(sizeBytes[1]) << 8)
                   | (u32(sizeBytes[2]) << 16) | (u32(sizeBytes[3]) << 24);
    std::array<u8, 8192> buf;
    u32 buf_pos = 0, buf_end = 0, result = 0;
    usize shift = 0, i = 0;

    while (i < count)
    {
        if (buf_pos == buf_end)
        {
            stream.read(reinterpret_cast<char*>(buf.data()), std::min(usize(bytes_left), buf.size()));
            buf_pos = 0;
            buf_end = u32(stream.gcount());
            if (buf_end == 0)
            {
                stream.setstate(std::ios::failbit);
                return;
            }
        }
        const u8 byte = buf[buf_pos++];
        --bytes_left;
        result |= u32(byte & 0x7f) << (shift % 32);
        shift += 7;
        if ((byte & 0x80) == 0)
        {
            out[i++] = IntType((shift >= 32 || (byte & 0x40) == 0)
                                 ? result : result | ~((u32(1) << shift) - 1));
            result = 0;
            shift = 0;
        }
    }
    if (bytes_left != 0)
        stream.setstate(std::ios::failbit);
}
#endif

} // namespace YaneuraOu::Eval::NNUE
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // #ifndef NNUE_COMMON_H_INCLUDED
