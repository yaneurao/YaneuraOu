// Generic SFNN2 transformer for all existing feature sets and even FT widths.
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <limits>

#include "../position.h"
#include "features/index_list.h"
#include "nnue_accumulator.h"
#include "nnue_architecture.h"
#include "nnue_common.h"

namespace YaneuraOu::Eval::NNUE {

class FeatureTransformer {
  public:
    static constexpr int HalfDimensions = kTransformedFeatureDimensions;
    static constexpr int InputDimensions = RawFeatures::Dimensions;
    static constexpr int BufferSize = HalfDimensions;
    static constexpr u32 get_hash_value() { return 0x5f134ab8u; }

    bool read_parameters(std::istream& in) {
        read_little_endian(in, biases.data(), biases.size());
        in.read(reinterpret_cast<char*>(weights.data()), weights.size());
        return bool(in)
            && std::find(biases.begin(), biases.end(), std::numeric_limits<i16>::min()) == biases.end()
            && std::find(weights.begin(), weights.end(), std::numeric_limits<i8>::min()) == weights.end();
    }

    bool write_parameters(std::ostream& out) const {
        write_little_endian(out, biases.data(), biases.size());
        out.write(reinterpret_cast<const char*>(weights.data()), weights.size());
        return bool(out);
    }

    void ensure_accumulator(const Position& pos, bool refresh, AccumulatorState* state,
                            AccumulatorCaches&) const {
        if (refresh || !state->computed_accumulation)
            update(pos, state, refresh ? nullptr : state->previous);
    }

    bool update_accumulator_if_possible(const Position& pos, AccumulatorState* state,
                                        AccumulatorCaches&) const {
        if (state->computed_accumulation) return true;
        if (!state->previous || !state->previous->computed_accumulation) return false;
        update(pos, state, state->previous);
        return true;
    }

    void refresh_accumulator_for_test(const Position& pos, AccumulatorState* state) const {
        update(pos, state, nullptr);
    }

    void transform(const Position& pos, TransformedFeatureType* out, bool refresh,
                   AccumulatorState* state, AccumulatorCaches& cache) const {
        ensure_accumulator(pos, refresh, state, cache);
        for (Color view : {pos.side_to_move(), ~pos.side_to_move()}) {
            const auto* values = state->accumulation[view][0];
            for (int i = 0; i < HalfDimensions / 2; ++i)
                out[i] = std::clamp<int>(values[i], 0, 255)
                       * std::clamp<int>(values[i + HalfDimensions / 2], 0, 255) >> 9;
            out += HalfDimensions / 2;
        }
    }

  private:
    void add_row(i16* accumulator, IndexType index, int sign) const {
        const i8* row = weights.data() + usize(index) * HalfDimensions;
        for (int i = 0; i < HalfDimensions; ++i) {
            const u16 result = u16(u16(accumulator[i]) + sign * int(row[i]));
            std::memcpy(accumulator + i, &result, sizeof(result));
        }
    }

    void update(const Position& pos, AccumulatorState* state, const AccumulatorState* previous) const {
#if defined(NNUE_SFNN2_FULL_REFRESH)
        previous = nullptr;
#endif
        if (previous && !previous->computed_accumulation) previous = nullptr;
        bool refresh[COLOR_NB] = {!previous, !previous};
        if (previous) {
            for (Color c : {BLACK, WHITE})
                std::copy_n(previous->accumulation[c][0], HalfDimensions, state->accumulation[c][0]);
            for (auto trigger : kRefreshTriggers) {
                Features::IndexList removed[COLOR_NB], added[COLOR_NB];
                bool reset[COLOR_NB]{};
                RawFeatures::append_changed_indices(pos, trigger, removed, added, reset, state->dirtyPiece);
                for (Color c : {BLACK, WHITE}) {
                    if (reset[c]) {
                        refresh[c] = true;
                        continue;
                    }
                    for (auto index : removed[c]) add_row(state->accumulation[c][0], index, -1);
                    for (auto index : added[c]) add_row(state->accumulation[c][0], index, 1);
                }
            }
        }
        if (refresh[BLACK] || refresh[WHITE]) {
            for (Color c : {BLACK, WHITE})
                if (refresh[c]) std::copy(biases.begin(), biases.end(), state->accumulation[c][0]);
            for (auto trigger : kRefreshTriggers) {
                Features::IndexList active[COLOR_NB];
                RawFeatures::append_active_indices(pos, trigger, active);
                for (Color c : {BLACK, WHITE})
                    if (refresh[c])
                        for (auto index : active[c]) add_row(state->accumulation[c][0], index, 1);
            }
        }
        state->computed_accumulation = true;
    }

    alignas(CacheLineSize) std::array<i16, HalfDimensions> biases{};
    alignas(CacheLineSize) std::array<i8, usize(InputDimensions) * HalfDimensions> weights{};
};

} // namespace YaneuraOu::Eval::NNUE
