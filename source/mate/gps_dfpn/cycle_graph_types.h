// Graph types shared by experimental GPS cycle solvers.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CYCLE_GRAPH_TYPES_H_INCLUDED
#define GPS_DFPN_CYCLE_GRAPH_TYPES_H_INCLUDED

#include <cstddef>
#include <limits>
#include <vector>

namespace YaneuraOu::Mate::GpsDfpn {

inline constexpr std::size_t UnknownGraphEdge = std::numeric_limits<std::size_t>::max();

struct CycleGraphNode {
    bool attacking = false;
    bool expanded = false;
    std::vector<std::size_t> children;
};

enum class CycleGraphStatus { NoMate, Unknown, Invalid, Stopped };

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CYCLE_GRAPH_TYPES_H_INCLUDED
