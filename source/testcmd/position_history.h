#ifndef TESTCMD_POSITION_HISTORY_H_INCLUDED
#define TESTCMD_POSITION_HISTORY_H_INCLUDED

#include <iostream>
#include <optional>
#include <sstream>
#include <string>

#include "../usi.h"

namespace YaneuraOu::Test {

// テスト中に変更された開始局面と手順を、保存したUSI形式から戻す。
inline void restore_position_history(IEngine& engine, const std::optional<std::string>& history) {
    if (!history)
        return;
    std::istringstream input(*history);
    std::string command;
    input >> command; // "position"
    if (auto error = USIEngine::set_position(engine, input))
        std::cout << "Error: cannot restore position history: " << error->what() << std::endl;
}

} // namespace YaneuraOu::Test

#endif // TESTCMD_POSITION_HISTORY_H_INCLUDED
