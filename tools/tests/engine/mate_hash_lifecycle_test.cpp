#include "mate/mate.h"

#include <limits>
#include <type_traits>

int main() {
    using YaneuraOu::Mate::MateHashTable;
    static_assert(!std::is_copy_constructible_v<MateHashTable>);
    static_assert(!std::is_copy_assignable_v<MateHashTable>);
    static_assert(sizeof(YaneuraOu::Mate::MateHashEntry) == 16);

    for (int i = 0; i < 3; ++i) {
        MateHashTable table;
        table.resize(1);
        const auto* first = table.first_entry(0, YaneuraOu::BLACK);
        const auto* last = table.first_entry(std::numeric_limits<YaneuraOu::u64>::max(), YaneuraOu::WHITE);
        if (last - first != 1024 * 1024 / sizeof(YaneuraOu::Mate::MateHashEntry) - 1)
            return 1;
        table.resize(2);
        table.resize(1);
    }
}
