// Exercise the actual partial sorter, including the upper bits of shogi moves.
#include "../../../source/movepick.cpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <vector>

int main() {
    using namespace YaneuraOu;
    std::mt19937 random(78123);
    for (int trial = 0; trial < 20000; ++trial) {
        const int count = trial % 150;
        const int limit = int(random() % 41) - 20;
        std::vector<ExtMove> moves(count), expected;
        for (int i = 0; i < count; ++i) {
            moves[i] = Move((u32(i + 1) << 16) | u32(random() & 0xffff));
            moves[i].value = int(random() % 81) - 40;
            if (moves[i].value >= limit) expected.push_back(moves[i]);
        }
        std::stable_sort(expected.begin(), expected.end(),
                         [](const ExtMove& a, const ExtMove& b) { return a.value > b.value; });
        partial_insertion_sort(moves.data(), moves.data() + moves.size(), limit);
        for (size_t i = 0; i < expected.size(); ++i)
            if (moves[i].value != expected[i].value || moves[i].to_u32() != expected[i].to_u32()) {
                std::cerr << "sort mismatch at trial " << trial << " position " << i << '\n';
                return 1;
            }
        std::vector<bool> seen(count);
        for (const auto& move : moves) {
            const auto index = (move.to_u32() >> 16) - 1;
            if (index >= seen.size() || seen[index]) return 2;
            seen[index] = true;
        }
    }
}
