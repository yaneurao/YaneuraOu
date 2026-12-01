#include "mate/mate.h"

#include <type_traits>

int main() {
    using YaneuraOu::Mate::MateHashTable;
    static_assert(!std::is_copy_constructible_v<MateHashTable>);
    static_assert(!std::is_copy_assignable_v<MateHashTable>);

    for (int i = 0; i < 3; ++i) {
        MateHashTable table;
        table.resize(1);
        table.resize(2);
        table.resize(1);
    }
}
