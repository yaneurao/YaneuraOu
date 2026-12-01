#ifndef ALL_H_INCLUDED
#define ALL_H_INCLUDED

// すべてのheaderを読み込むheader
// 実験時などで手っ取り早くすべてのheaderを読み込んでしまいたいときに使う。
// (ビルドが遅くなるので最終的には使わないように)

#include <sstream>
#include <iostream>
#include <fstream>

#include "../types.h"
#include "../attacks.h"
#include "../bitboard.h"
#include "../position.h"
#include "../search.h"
#if defined(YANEURAOU_DIRECT_WORKER)
#include "../thread.h"
#endif // defined(YANEURAOU_DIRECT_WORKER)
#include "generic_thread.h"
#include "../misc.h"
#include "../tt.h"
#include "../usi.h"
#include "long_effect.h"
#include "sfen_packer.h"
#include "../book/book.h"
#include "../mate/mate.h"
#include "../evaluate.h"
#include "../engine.h"
#include "../movegen.h"

// これもおまけしておく。
using namespace std;

#endif // ndef ALL_H_INCLUDED
