#include "mate/gps_dfpn/path_encoding.h"

#include <cassert>

using namespace YaneuraOu;
using YaneuraOu::Mate::GpsDfpn::PathEncoding;

int main() {
    const Move m76 = make_move(SQ_77, SQ_76, BLACK, PAWN);
    const Move m26 = make_move(SQ_27, SQ_26, BLACK, PAWN);
    const Move m34 = make_move(SQ_33, SQ_34, WHITE, PAWN);
    PathEncoding path(BLACK), other(BLACK);
    assert(path == other && path.turn() == BLACK && path.depth() == 0);
    path.push(m76);
    assert(path != other && path.turn() == WHITE && path.depth() == 1);
    // cshogi OslDfPn (5e9e03d8) と同じ初期表による参照値。
    assert(path.value() == UINT64_C(17986274613688863569));
    other.push(m76);
    assert(path == other);
    path.push(m34);
    assert(path.turn() == BLACK && path.depth() == 2 && path != other);
    assert(path.value() == UINT64_C(6389839643742308498));
    const Move referencePromote = make_move_promote(SQ_53, SQ_52, BLACK, PAWN);
    const Move referenceDrop = make_move_drop(PAWN, SQ_52, BLACK);
    path.push(referencePromote);
    assert(path.value() == UINT64_C(15632841548768612879));
    path.pop(referencePromote);
    path.push(referenceDrop);
    assert(path.value() == UINT64_C(10132473980189462027));
    path.pop(referenceDrop);
    path.pop(m34);
    assert(path == other && path.turn() == WHITE);
    path.pop(m76);
    other.pop(m76);
    assert(path == other && path.turn() == BLACK && path.depth() == 0);

    // 同じ手でも、順番が違えば異なる手順として識別する。
    path.push(m76); path.push(m34); path.push(m26);
    other.push(m26); other.push(m34); other.push(m76);
    assert(path.depth() == other.depth() && path != other);

    // 成り・不成と打駒の情報も区別し、巻き戻すと元の値に戻る。
    PathEncoding promote(BLACK), plain(BLACK);
    const Move p = make_move_promote(SQ_53, SQ_52, BLACK, PAWN);
    const Move n = make_move(SQ_53, SQ_52, BLACK, PAWN);
    const Move drop = make_move_drop(PAWN, SQ_52, BLACK);
    promote.push(p); plain.push(n);
    assert(promote != plain);
    promote.pop(p); plain.pop(n);
    promote.push(drop); plain.push(n);
    assert(promote != plain);
    promote.pop(drop); plain.pop(n);
    assert(promote == plain);

    // 表は256手で循環し、深さ256以降もpush/popできる。
    for (int i = 0; i < 260; ++i)
        path.push(path.turn() == BLACK ? m76 : m34);
    for (int i = 0; i < 260; ++i)
        path.pop(path.turn() == BLACK ? m34 : m76);
    PathEncoding expected(BLACK);
    expected.push(m76); expected.push(m34); expected.push(m26);
    assert(path == expected && path.depth() == 3);
}
