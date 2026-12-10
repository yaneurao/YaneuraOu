#include "tt.h"

#include <type_traits>

using YaneuraOu::TranspositionTable;

static_assert(std::is_default_constructible_v<TranspositionTable>);
static_assert(!std::is_copy_constructible_v<TranspositionTable>);
static_assert(!std::is_copy_assignable_v<TranspositionTable>);
static_assert(!std::is_move_constructible_v<TranspositionTable>);
static_assert(!std::is_move_assignable_v<TranspositionTable>);
