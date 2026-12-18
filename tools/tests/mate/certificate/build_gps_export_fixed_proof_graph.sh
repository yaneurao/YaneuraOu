#!/usr/bin/env bash
# Linux/AVX2 diagnostic build. Use a dedicated object directory.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: $0 OUTPUT_EXECUTABLE DEDICATED_OBJECT_DIRECTORY" >&2
    exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
output=$(realpath -m "$1")
mkdir -p "$2"
objdir=$(cd "$2" && pwd)
flags='-DGPS_DFPN_RESEARCH_OPTIONS -DGPS_DFPN_GRAPH_EXPORT_STUDY -DGPS_PACKED_EFFECT_STUDY -DGPS_LAZY_PROBE_STUDY'
make -C "$repo/source" -j1 normal COMPILER=clang++ YANEURAOU_EDITION=YANEURAOU_MATE_ENGINE \
    TARGET_CPU=AVX2 OBJDIR="$objdir" TARGET="$objdir/diagnostic-mate-engine" EXTRA_CPPFLAGS="$flags"
mapfile -d '' objects < <(find "$objdir" -name '*.o' ! -name main.o -print0)
clang++ -std=c++17 -O3 -flto -fuse-ld=lld -pthread -fno-exceptions -fno-rtti -ffast-math \
    -DNDEBUG -D_LINUX -DUNICODE -DNO_EXCEPTIONS -DYANEURAOU_MATE_ENGINE \
    -DUSE_AVX2 -DUSE_BMI2 -mbmi -mbmi2 -mavx2 -march=corei7-avx \
    -DGPS_DFPN_RESEARCH_OPTIONS -DGPS_DFPN_GRAPH_EXPORT_STUDY \
    -DGPS_PACKED_EFFECT_STUDY -DGPS_LAZY_PROBE_STUDY \
    "$repo/tools/tests/mate/certificate/gps_export_fixed_proof_graph.cpp" "${objects[@]}" -o "$output"
