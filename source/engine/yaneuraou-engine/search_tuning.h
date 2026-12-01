#ifndef YANEURAOU_SEARCH_TUNING_H_INCLUDED
#define YANEURAOU_SEARCH_TUNING_H_INCLUDED

#include <array>

#include "../../types.h"

namespace YaneuraOu::Search {

// SPSA の生成コードと探索パラメーターは yaneuraou-search.cpp に置く。
void register_tuning_options();
void apply_tuning_values();
void initialize_reductions(std::array<int, MAX_MOVES>& reductions);

} // namespace YaneuraOu::Search

#endif // YANEURAOU_SEARCH_TUNING_H_INCLUDED
