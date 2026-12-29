// Compare the SFNN2 implementation with an independent scalar calculation.
#include "nnue/architectures/sfnn2_network.h"
#include "nnue/sfnn2_feature_transform.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#include <sstream>
#include <limits>

using namespace YaneuraOu;
using namespace YaneuraOu::Eval::NNUE;

// Expected four-byte lane order from SIMD pack operations, independent of
// the network's packed-weight index calculation.
#if defined(USE_AVX512)
int canonical_test_block(int block) {
    constexpr int order[] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    return block / 16 * 16 + order[block % 16];
}
#elif defined(USE_AVX2)
int canonical_test_block(int block) {
    constexpr int order[] = {0, 1, 4, 5, 2, 3, 6, 7};
    return block / 8 * 8 + order[block % 8];
}
#endif


// Check both activation layers at saturation and integer-limit boundaries.
template<int W, int H2>
void check_activation_boundaries() {
    constexpr int H1 = 16;
    const i32 values[] = {std::numeric_limits<i32>::min() + 1, -16385, -16384,
                          -16383, -8193, -8192, -8191, -129, -128, -127, -1,
                          0, 1, 63, 64, 127, 128, 8191, 8192, 8193,
                          16383, 16384, 16385, std::numeric_limits<i32>::max()};
    std::array<u8, W> input{};
    for (int layer : {1, 2}) for (bool linear : {false, true}) for (i32 value : values) {
        std::array<i32, H1> b1{};
        std::array<i32, H2> b2{};
        std::array<i8, H1 * W> w1{};
        std::array<i8, H2 * H1 * 2> w2{};
        std::array<i8, (H1 + H2) * 2> w3{};
        // Exercise the last lane of the second SIMD tile for 64 outputs.
        constexpr int lane = H2 == 64 ? 63 : 0;
        (layer == 1 ? b1[0] : b2[lane]) = value;
        w3[(layer == 1 ? 0 : H1 * 2 + lane) + (linear ? (layer == 1 ? H1 : H2) : 0)] = 1;
        std::stringstream data(std::ios::in | std::ios::out | std::ios::binary);
        write_little_endian(data, b1.data(), b1.size());
        data.write(reinterpret_cast<const char*>(w1.data()), w1.size());
        write_little_endian(data, b2.data(), b2.size());
        data.write(reinterpret_cast<const char*>(w2.data()), w2.size());
        write_little_endian(data, i32(0));
        data.write(reinterpret_cast<const char*>(w3.data()), w3.size());
        Sfnn2Network<W, H1, H2> net;
        assert(net.read_parameters(data));
        alignas(64) char buffer[Sfnn2Network<W, H1, H2>::BufferSize];
        const int shift = layer == 1 ? 7 : 6;
        const i64 expected = linear ? std::clamp<i64>(i64(value) >> shift, 0, 127)
                                    : std::min<i64>(127, (i64(value) * value) >> (2 * shift + 7));
        assert(*net.propagate(input.data(), buffer) == expected);
    }
}

template<int Width, int H1, int H2, int Common = 0, int Shard = 0, int Groups = 1>
void check_forward(std::mt19937& rng, int trials) {
    for (int trial = 0; trial < trials; ++trial) {
        std::array<i32, H1> b1;
        std::array<i32, H2> b2;
        std::array<i8, H1 * Width> w1;
        std::array<i8, H2 * H1 * 2> w2;
        std::array<i8, (H1 + H2) * 2> w3;
        std::array<u8, Width> x;
        for (auto& v : b1) v = int(rng() % 100001) - 50000;
        for (auto& v : b2) v = int(rng() % 100001) - 50000;
        for (auto& v : w1) v = int(rng() % 255) - 127;
        for (auto& v : w2) v = int(rng() % 255) - 127;
        for (auto& v : w3) v = int(rng() % 255) - 127;
        for (auto& v : x) v = rng() % 128;
        if (trial % 3 == 2)
            for (auto& v : x)
                if (rng() % 5) v = 0;
        if (trial == 0) {
            x.fill(127);
            w1.fill(-127);
        }
        if (trial == 1) {
            w1.fill(0);
            w2.fill(0);
            b1[0] = -INT32_MAX;
            b2[0] = INT32_MAX;
        }
        if (trial == 2) x.fill(0);
        if constexpr (Width == 2304) {
            // Exercise short NNZ tails, including an empty first perspective and
            // the last chunk of the second perspective.
            if (trial >= 100 && trial <= 106) {
                x.fill(0);
                for (int j = 0; j < trial - 99; ++j)
                    x[Width - 1 - j * 4] = u8(127 - j);
            }
        }
        if constexpr (Width == 1536) {
            // Straddle the dense cutoff and include both full and partial AVX2 masks.
            if (trial == 3 || trial == 4) {
                x.fill(0);
                std::fill_n(x.begin(), Width * 7 / 8 - (trial == 3 ? 4 : 0), 91);
            }
        }
        i32 b3 = int(rng() % 20001) - 10000;
        if constexpr (H1 == 16 && (H2 == 32 || H2 == 64)) {
            // Both exact i32 endpoints must remain valid.
            if (trial == 7 || trial == 8) {
                constexpr i32 margin = 2 * H1 * 127 * 127;
                w1.fill(0);
                b1.fill(16384);
                w2.fill(trial == 7 ? 127 : -127);
                b2.fill(trial == 7 ? INT32_MAX - margin : INT32_MIN + margin);
            }
            if (trial == 9 || trial == 10) {
                constexpr i32 margin = Width * 127 * 127;
                x.fill(127);
                w1.fill(trial == 9 ? 127 : -127);
                b1.fill(trial == 9 ? INT32_MAX - margin : INT32_MIN + margin);
            }
            // Intermediate sums may wrap when starting with a large bias.
            // Opposite halves cancel, so only the final sum matters.
            if (trial == 11 || trial == 12) {
                x.fill(127);
                const int sign = trial == 11 ? 1 : -1;
                b1.fill(sign * INT32_MAX);
                for (int j = 0; j < H1 * Width; ++j)
                    w1[j] = sign * (j % Width < Width / 2 ? 127 : -127);
            }
            // All output inputs saturate at 127. Exercise both signs of the
            // largest packed dot product and a bias near the opposite limit.
            if (trial == 5 || trial == 6) {
                w1.fill(0);
                w2.fill(0);
                b1.fill(16384);
                b2.fill(8192);
                w3.fill(trial == 5 ? 127 : -127);
                b3 = trial == 5 ? -INT32_MAX : INT32_MAX;
            }
        }
        std::stringstream data(std::ios::in | std::ios::out | std::ios::binary);
        write_little_endian(data, b1.data(), b1.size());
        data.write(reinterpret_cast<const char*>(w1.data()), w1.size());
        write_little_endian(data, b2.data(), b2.size());
        data.write(reinterpret_cast<const char*>(w2.data()), w2.size());
        write_little_endian(data, b3);
        data.write(reinterpret_cast<const char*>(w3.data()), w3.size());
        const auto original = data.str();
        Sfnn2Network<Width, H1, H2, Common, Shard, Groups> net;
        assert(net.read_parameters(data));
        std::ostringstream saved(std::ios::binary);
        assert(net.write_parameters(saved));
        assert(saved.str() == original);
        if (trial == 0) {
            auto invalid = original;
            invalid[H1 * sizeof(i32)] = char(0x80);
            std::istringstream bad_weight(invalid, std::ios::binary);
            assert(!net.read_parameters(bad_weight));
            for (const usize offset : {usize(H1 * sizeof(i32) + H1 * Width + H2 * sizeof(i32)),
                                       usize(H1 * sizeof(i32) + H1 * Width + H2 * sizeof(i32)
                                             + H2 * H1 * 2 + sizeof(i32))}) {
                invalid = original;
                invalid[offset] = char(0x80);
                std::istringstream bad_later_weight(invalid, std::ios::binary);
                assert(!net.read_parameters(bad_later_weight));
            }
            invalid = original;
            invalid[0] = invalid[1] = invalid[2] = 0;
            invalid[3] = char(0x80);
            std::istringstream bad_bias(invalid, std::ios::binary);
            assert(!net.read_parameters(bad_bias));
            std::istringstream reload(original, std::ios::binary);
            assert(net.read_parameters(reload));
        }

        auto affine = [](const i8* weights, const u8* in, int n, i32 bias) {
            i64 value = bias;
            for (int j = 0; j < n; ++j) value += i64(weights[j]) * in[j];
            assert(value >= INT32_MIN && value <= INT32_MAX);
            return i32(value);
        };
        auto activation = [](i32 v, int shift, u8& square, u8& linear) {
            square = u8(std::min<i64>(127, (i64(v) * v) >> (2 * shift + 7)));
            linear = u8(std::clamp<i64>(i64(v) >> shift, 0, 127));
        };
        i32 h1[H1];
        u8 a1[H1 * 2], a2[H2 * 2];
        for (int i = 0; i < H1; ++i) {
            if constexpr (Groups == 1)
                h1[i] = affine(w1.data() + i * Width, x.data(), Width, b1[i]);
            else {
                const int start = Common + (i / (H1 / Groups)) * Shard;
                h1[i] = affine(w1.data() + i * Width + start, x.data() + start, Shard,
                               affine(w1.data() + i * Width, x.data(), Common, b1[i]));
            }
            activation(h1[i], 7, a1[i], a1[H1 + i]);
        }
        for (int i = 0; i < H2; ++i) {
            const i32 h2 = affine(w2.data() + i * H1 * 2, a1, H1 * 2, b2[i]);
            activation(h2, 6, a2[i], a2[H2 + i]);
        }
        const i64 expected = i64(affine(w3.data(), a1, H1 * 2, b3))
                           + affine(w3.data() + H1 * 2, a2, H2 * 2, 0)
                           + h1[H1 - 2] - h1[H1 - 1];
        alignas(64) char buffer[Sfnn2Network<Width, H1, H2, Common, Shard, Groups>::BufferSize];
        assert(*net.propagate(x.data(), buffer) == expected);
#if defined(USE_AVX2) && !defined(USE_AVX512)
        if constexpr (decltype(net)::SupportsNnz) {
            NNZInfo<Width> nnz;
            std::array<u8, Width> packed{};
            for (int j = 0; j < Width / 4; ++j)
                std::copy_n(x.data() + canonical_test_block(j) * 4, 4, packed.data() + j * 4);
            for (int perspective = 0; perspective < 2; ++perspective) {
                auto cursor = nnz.make_cursor(perspective);
                for (int j = perspective * Width / 2; j < (perspective + 1) * Width / 2; j += 64)
                    cursor.record2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed.data() + j)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed.data() + j + 32)));
            }
            for (int j = 0; j < Width / 4; ++j) {
                const bool expected_nnz = packed[4*j] || packed[4*j+1] || packed[4*j+2] || packed[4*j+3];
                assert(bool(nnz.bitset[j / 8] & (1u << (j % 8))) == expected_nnz);
            }
            assert(*net.propagate(packed.data(), buffer, &nnz) == expected);
        }
#endif
#if defined(USE_AVX512)
        if constexpr (decltype(net)::SupportsNnz) {
            NNZInfo<Width> nnz;
            std::array<u8, Width> packed{};
            for (int j = 0; j < Width / 4; ++j)
                std::copy_n(x.data() + canonical_test_block(j) * 4, 4, packed.data() + j * 4);
            for (int perspective = 0; perspective < 2; ++perspective) {
                auto cursor = nnz.make_cursor(perspective);
                for (int j = perspective * Width / 2; j < (perspective + 1) * Width / 2; j += 128) {
                    const auto lo = _mm512_loadu_si512(packed.data() + j);
                    const auto hi = _mm512_loadu_si512(packed.data() + j + 64);
                    cursor.record2(lo, hi);
                }
            }
            unsigned count = 0;
            std::array<typename NNZInfo<Width>::ChunkIndex, Width / 4> indices{};
            std::copy_n(nnz.nnz, nnz.count, indices.data());
            std::sort(indices.begin(), indices.begin() + nnz.count);
            for (int j = 0; j < Width / 4; ++j)
                if (packed[4*j] || packed[4*j+1] || packed[4*j+2] || packed[4*j+3])
                    assert(indices[count++] == j * NNZInfo<Width>::IndexStride);
            assert(nnz.count == count);
            if constexpr (NNZInfo<Width>::PackValues)
                for (unsigned k = 0; k < nnz.count; ++k)
                {
                    const auto block = nnz.nnz[k] / NNZInfo<Width>::IndexStride;
                    assert(std::memcmp(&nnz.values[k], packed.data() + 4 * block, 4) == 0);
                }
            assert(*net.propagate(packed.data(), buffer, &nnz) == expected);
#if defined(USE_VNNI)
            if constexpr (decltype(net)::SupportsDirectFT) {
                // Recover accumulator pairs whose clipped product gives x exactly.
                alignas(64) i16 acc[2][Width];
                for (int p = 0; p < 2; ++p)
                    for (int j = 0; j < Width / 2; ++j) {
                        const int value = x[p * Width / 2 + j];
                        acc[p][j] = 255;
                        acc[p][Width / 2 + j] = i16((value * 512 + 254) / 255);
                    }
                assert(*net.propagate_direct(acc[0], acc[1], buffer) == expected);
            }
#endif
        }
#endif
    }
}

// Exercise overflow detection in each optimized affine layer in a subprocess.
void trigger_overflow(int mode) {
    constexpr int W = 1024, H1 = 16, H2 = 32;
    std::array<i32, H1> b1{};
    std::array<i32, H2> b2{};
    std::array<i8, H1 * W> w1{};
    std::array<i8, H2 * H1 * 2> w2{};
    std::array<i8, (H1 + H2) * 2> w3{};
    std::array<u8, W> input{};
    input[0] = 127;
    const bool negative = mode % 2 != 0;
    if (mode >= 6) {
        // Exercise the high half of the first layer, one beyond each i32 limit.
        constexpr i32 margin = W * 127 * 127;
        input.fill(127);
        b1.back() = negative ? INT32_MIN + margin - 1 : INT32_MAX - margin + 1;
        w1.fill(negative ? -127 : 127);
    } else if (mode >= 4) {
        // Only the last bias is one unit outside the safe range. Saturate all
        // first-layer activations so the last lane really overflows by one.
        constexpr i32 margin = 2 * H1 * 127 * 127;
        b1.fill(16384);
        b2.back() = negative ? INT32_MIN + margin - 1 : INT32_MAX - margin + 1;
        w2.fill(negative ? -127 : 127);
    } else if (mode >= 2) {
        b1[0] = 16384;
        b2[0] = negative ? -INT32_MAX : INT32_MAX;
        w2[0] = negative ? -127 : 127;
    } else {
        b1[0] = negative ? -INT32_MAX : INT32_MAX;
        w1[0] = negative ? -127 : 127;
    }
    std::stringstream data(std::ios::in | std::ios::out | std::ios::binary);
    write_little_endian(data, b1.data(), b1.size());
    data.write(reinterpret_cast<const char*>(w1.data()), w1.size());
    write_little_endian(data, b2.data(), b2.size());
    data.write(reinterpret_cast<const char*>(w2.data()), w2.size());
    write_little_endian(data, i32(0));
    data.write(reinterpret_cast<const char*>(w3.data()), w3.size());
    Sfnn2Network<W, H1, H2> net;
    assert(net.read_parameters(data));
    alignas(64) char buffer[Sfnn2Network<W, H1, H2>::BufferSize];
    net.propagate(input.data(), buffer);
}

int main(int argc, char** argv) {
    if (argc == 2) {
        const int mode = std::atoi(argv[1]);
        trigger_overflow(mode);
        return 0;
    }
    std::mt19937 rng(20261207);
#if defined(USE_AVX2) && !defined(USE_AVX512)
    const i16 boundaries[] = {-32768, -257, -1, 0, 1, 254, 255, 256, 32767};
    std::array<i16, 32> x{}, y{};
    std::array<u8, 32> result{};
    for (int trial = 0; trial < 10000; ++trial) {
        for (int i = 0; i < 32; ++i) {
            x[i] = trial < 100 ? boundaries[rng() % std::size(boundaries)] : i16(rng());
            y[i] = trial < 100 ? boundaries[rng() % std::size(boundaries)] : i16(rng());
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(result.data()), sfnn2_transform(x.data(), y.data()));
        for (int i = 0; i < 32; ++i) {
            const int canonical = canonical_test_block(i / 4) * 4 + i % 4;
            assert(result[i] == (std::clamp<int>(x[canonical], 0, 255)
                               * std::clamp<int>(y[canonical], 0, 255) >> 9));
        }
    }
#endif
#if defined(USE_AVX512)
    const i16 boundaries[] = {-32768, -257, -1, 0, 1, 254, 255, 256, 32767};
    std::array<i16, 64> x{}, y{};
    std::array<u8, 64> result{};
    for (int trial = 0; trial < 10000; ++trial) {
        for (int i = 0; i < 64; ++i) {
            x[i] = trial < 100 ? boundaries[rng() % std::size(boundaries)] : i16(rng());
            y[i] = trial < 100 ? boundaries[rng() % std::size(boundaries)] : i16(rng());
        }
        _mm512_storeu_si512(result.data(), sfnn2_transform(x.data(), y.data()));
        for (int i = 0; i < 64; ++i) {
            const int canonical = canonical_test_block(i / 4) * 4 + i % 4;
            assert(result[i] == (std::clamp<int>(x[canonical], 0, 255)
                               * std::clamp<int>(y[canonical], 0, 255) >> 9));
        }
    }
#endif
    check_activation_boundaries<1024, 32>();
    check_activation_boundaries<1536, 64>();
    check_forward<1024, 16, 32>(rng, 200);
    check_forward<1536, 16, 64>(rng, 100);
    check_forward<2304, 16, 64>(rng, 107);
    check_forward<4096, 16, 64>(rng, 20);
    check_forward<66, 3, 5>(rng, 200);
    check_forward<128, 7, 5>(rng, 100);
    check_forward<128, 17, 33>(rng, 100);
    check_forward<4160, 3, 5>(rng, 20);
    check_forward<66, 4, 5, 2, 16, 4>(rng, 100);
}
