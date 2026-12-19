#include "position.h"

#if defined(YANEURAOU_MATE_ENGINE) && defined(GPS_DFPN_RESEARCH_OPTIONS)
#include "mate/gps_dfpn/osl_hash_key_study_impl.h"
#endif

#include <algorithm>
#if defined(GPS_MOVE_COUNT_STUDY)
#include <atomic>
#endif
#include <array>
#include <cassert>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string_view>
#include <type_traits>

#if !STOCKFISH
#include "attacks.h"
#endif
#include "bitboard.h"
#include "history.h"
#include "misc.h"
#include "movegen.h"
#if STOCKFISH
#include "syzygy/tbprobe.h"
#include "uci.h"
#endif

#if !STOCKFISH
#include "evaluate.h"
#include "extra/tools.h"
#include "tt.h"
#include "mate/mate.h"
#endif

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#include "nnue/nnue_accumulator.h"
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

using std::string;

namespace YaneuraOu {

#if defined(GPS_MOVE_COUNT_STUDY) && defined(YANEURAOU_MATE_ENGINE)
// 計測専用。下見を含む通常着手を数え、探索ノード上限には使用しない。
std::atomic<std::uint64_t> gps_move_count{0};
#endif

using namespace Attacks;

#if !STOCKFISH
using namespace Effect8;
using namespace Eval;

// 手駒の枚数だけを更新する。合成Bitboardなど盤上の状態には触れない。
void Position::put_hand_piece(Color c, PieceType pr) { add_hand(hand[c], pr); }
void Position::remove_hand_piece(Color c, PieceType pr) { sub_hand(hand[c], pr); }

// minor pieceは、盤上の香・桂・銀・金と、と・成香・成桂・成銀とする。
constexpr bool minor_piece_table[PIECE_NB] = {
  false,         false /*歩*/, true /*香*/,  true /*桂*/,      true /*銀*/,   false /*角*/,
  false /*飛*/,  true /*金*/,  false /*玉*/, true /*と*/,      true /*成香*/, true /*成桂*/,
  true /*成銀*/, false /*馬*/, false /*龍*/, false /*未使用*/,

  false,         false /*歩*/, true /*香*/,  true /*桂*/,      true /*銀*/,   false /*角*/,
  false /*飛*/,  true /*金*/,  false /*玉*/, true /*と*/,      true /*成香*/, true /*成桂*/,
  true /*成銀*/, false /*馬*/, false /*龍*/, false /*未使用*/,
};

// minor pieceかを判定する。
constexpr bool is_minor_piece(Piece pc) { return minor_piece_table[pc]; }

#endif

// 局面のhash keyを求めるときに用いるZobrist key
// 💡 board_keyはZobrist::psqをxorしていく。hand_keyはZobrist::handを加算していく。key = board_key ^ hand_key。
namespace Zobrist {

#if STOCKFISH

// constexpr-generated Zobrist constants
// constexprで生成するZobrist定数。
struct Keys {
    Key psq[PIECE_NB][SQUARE_NB];
    Key enpassant[FILE_NB];
    Key castling[CASTLING_RIGHT_NB];
};

constexpr Keys generate_keys() {
    Keys k{};
    u64  s    = 1070372;
    auto next = [&s] {
        s ^= s >> 12;
        s ^= (s << 25) & 0xFFFFFFFFFFFFFFFFULL;
        s ^= s >> 27;
        return Key((s * 2685821657736338717ULL) & 0xFFFFFFFFFFFFFFFFULL);
    };
    for (Piece pc : {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING, B_PAWN, B_KNIGHT,
                     B_BISHOP, B_ROOK, B_QUEEN, B_KING})
        for (Square sq = SQ_A1; sq <= SQ_H8; ++sq)
            k.psq[pc][sq] = next() << 1;
    // Pawns on these squares will promote: keep the impossible placements zero
    // この段へ到達した歩は昇格するため、存在しない配置のキーは0のままにする。
    for (Square sq = SQ_A8; sq <= SQ_H8; ++sq)
        k.psq[W_PAWN][sq] = Key(0);
    for (Square sq = SQ_A1; sq <= SQ_H1; ++sq)
        k.psq[B_PAWN][sq] = Key(0);
    for (auto& e : k.enpassant)
        e = next() << 1;
    for (auto& c : k.castling)
        c = next() << 1;
    return k;
}

constexpr Keys keys = generate_keys();

constexpr auto& psq       = keys.psq;
constexpr auto& enpassant = keys.enpassant;
constexpr auto& castling  = keys.castling;
// The least significant bit of keys is used to store the side to move.
// The psq, enpassant and castling keys should have that bit set to zero.
// キーの最下位bitは手番に使う。psq・enpassant・castlingでは、このbitを0にする。
constexpr Key side = 1ULL;

// No combination of ep and castling key components may cancel, so that a
// matching piecePlacement and Zobrist key guarantee a unique position.
// 駒配置とZobristキーが一致すれば局面も一意に定まるよう、
// en passantとキャスリングのキー成分が相殺する組み合わせを許さない。
static_assert(
  [] {
      for (int a = 0; a < CASTLING_RIGHT_NB; ++a)
          for (int b = a; b < CASTLING_RIGHT_NB; ++b)
              for (int f1 = 0; f1 <= FILE_NB; ++f1)  // 0 means no ep component
                  // 0はen passantの成分がないことを表す。
                  for (int f2 = f1; f2 <= FILE_NB; ++f2)
                  {
                      Key cr = castling[a] ^ castling[b];
                      Key ep = (f1 ? enpassant[f1 - 1] : 0) ^ (f2 ? enpassant[f2 - 1] : 0);
                      if (a == b && f1 == f2)
                          continue;  // identical components
                          // 同一の成分同士は検査しない。
                      if ((cr ^ ep) == 0)
                          return false;  // a cancellation exists
                          // 相殺する組み合わせが存在する。
                  }
      return true;
  }(),
  "Zobrist ep/castling keys must not cancel: matching piecePlacement "
  "and key guarantee a unique position");

// the least significant bit is reserved for the side to move
// 最下位bitは手番専用に予約する。
static_assert(
  [] {
      bool any = false;
      for (auto& row : psq)
          for (Key e : row)
              any |= (e & 1ULL);
      for (Key e : castling)
          any |= (e & 1ULL);
      for (Key e : enpassant)
          any |= (e & 1ULL);
      return !any;
  }(),
  "Least significant bit of psq, castling and ep keys must be zero");

#else

// 💡 Stockfishでは、Keyはuint64_tなので zeroは単に 0と書けるが、
//     やねうら王は、HASH_KEYは64,128,256bitに拡張しているので…。
HASH_KEY zero;

// 手番
HASH_KEY side;

// 駒pcが盤上sqに配置されているときのZobrist HASH_KEY
// 💡 玉などは盤上にない場合、SQ_NBになるのでSQ_NB_PLUS1で確保する。
HASH_KEY psq[PIECE_NB][SQ_NB_PLUS1];

// c側の手駒prが一枚増えるごとにこれを加算するZobristKey
// 枚数ごとにhash keyのtableを用意するのは嫌なので、加算型にしてある。
HASH_KEY hand[COLOR_NB][PIECE_HAND_NB];

#endif
};

// ----------------------------------
//       Zorbrist keyの初期化
// ----------------------------------

// 将棋版は既存のseed・生成順と可変長HASH_KEYを維持するため、起動時に初期化する。
#if !STOCKFISH
void Position::init() {
	PRNG rng(20151225); // 開発開始日 == 電王トーナメント2015,最終日

	// 乱数で初期化するコード
	auto set_rand = [&](HASH_KEY& h) {
        // Reserve the least significant bit for the side to move.
        // 最下位bitを手番用に空ける。手駒キーを加減算しても、このbitは変化しない。
        // HASH_KEYの幅によらず4語分の乱数を同じ順で消費する。
        auto r1 = rng.rand<u64>() << 1;
        auto r2 = rng.rand<u64>();
        auto r3 = rng.rand<u64>();
        auto r4 = rng.rand<u64>();
        SET_HASH(h, r1, r2, r3, r4);
    };

	SET_HASH(Zobrist::zero, 0, 0, 0, 0);

    SET_HASH(Zobrist::side, 1, 0, 0, 0);

	// 64bit hash keyは256bit hash keyの下位64bitという解釈をすることで、256bitと64bitのときとでhash keyの下位64bitは合致するようにしておく。
	// これは定跡DBなどで使うときにこの性質が欲しいからである。
	// またpc==NO_PIECEのときは0であることを保証したいのでSET_HASHしない。
	// psqは、C++の規約上、事前にゼロであることは保証される。
	for (auto pc : Piece())
		for (auto sq : SQ)
			if (pc)
                set_rand(Zobrist::psq[pc][sq]);
	
	// またpr==NO_PIECEのときは0であることを保証したいのでSET_HASHしない。
	for (auto c : COLOR)
		for (PieceType pr = NO_PIECE_TYPE; pr < PIECE_HAND_NB; ++pr)
			if (pr)
                set_rand(Zobrist::hand[c][pr]);

}
#endif

// ----------------------------------
//  Partial Keyの更新のためのヘルパー
// ----------------------------------

namespace {
#if STOCKFISH
constexpr std::string_view PieceToChar(" PNBRQK  pnbrqk");

static constexpr Piece Pieces[] = {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
                                   B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING};

// Pack pieces into nibbles: lower half of the board to even nibbles, upper half to odd nibbles
// 盤面の前半と後半の駒を、それぞれ偶数番目と奇数番目の4ビットに格納する。
inline std::array<u8, 32> pack_pieces(const std::array<Piece, SQUARE_NB>& arr) {
    std::array<u8, 32> p;
    for (int k = 0; k < 32; k += 8)
    {
        u64 a, b;
        memcpy(&a, &arr[k], 8);
        memcpy(&b, &arr[k + 32], 8);
        a |= b << 4;
        memcpy(&p[k], &a, 8);
    }
    return p;
}
#endif

inline void xor_piece_for_partial_key(StateInfo* st, Piece pc, Square s) {
#if defined(USE_PARTIAL_KEY)
    /*
		🤔 手駒も含めたPARTIAL KEYにしたほうがいいかも知れないが、
			手駒は足し算にしているので、それに対応するのは容易ではない。
			盤上が同じで手駒違いの兄弟局面が現れることはレアケースなので
			気にしないことにする。

		📓 通常のhash keyのほうも、この関数内で更新したほうが一元化できて良いのだが、
		    通常のhash keyはdo_move()のなかでなるべく早いタイミングで確定させ、
			それを用いてprefetchしたいという意味があるので、このなかでやるわけにはいかない。
	*/
    if (type_of(pc) == PAWN)
    {
        st->pawnKey ^= Zobrist::psq[pc][s];
    }
    else
    {
        if (is_minor_piece(pc))
            st->minorPieceKey ^= Zobrist::psq[pc][s];

        st->nonPawnKey[color_of(pc)] ^= Zobrist::psq[pc][s];
    }
#endif
}

inline void put_piece_for_partial_key(StateInfo* st, Piece pc, Square s) {
#if defined(USE_PARTIAL_KEY)
    xor_piece_for_partial_key(st, pc, s);
    // 🌈 materialKeyは足し算にする。これで、pieceCount()が不要になる。
    st->materialKey += Zobrist::psq[pc][8];
#endif
}

inline void remove_piece_for_partial_key(StateInfo* st, Piece pc, Square s) {
#if defined(USE_PARTIAL_KEY)
    xor_piece_for_partial_key(st, pc, s);
    st->materialKey -= Zobrist::psq[pc][8];
#endif
}
} // namespace

// ----------------------------------
//  Position::set()とその逆変換sfen()
// ----------------------------------

// Pieceを綺麗に出力する(USI形式ではない) 先手の駒は大文字、後手の駒は小文字、成り駒は先頭に+がつく。盤面表示に使う。
#if !defined (PRETTY_JP)
std::string pretty(Piece pc) { return std::string(USI_PIECE).substr(pc * 2, 2); }
#else
// "□"(四角)は文字フォントによっては半分の幅しかない。"口"(くち)にする。
std::string USI_PIECE_KANJI[] = {
	" 口"," 歩"," 香"," 桂"," 銀"," 角"," 飛"," 金"," 玉"," と"," 杏"," 圭"," 全"," 馬"," 龍"," 菌"," 王",
		  "^歩","^香","^桂","^銀","^角","^飛","^金","^玉","^と","^杏","^圭","^全","^馬","^龍","^菌","^王"
};
std::string pretty(Piece pc) {
	return USI_PIECE_KANJI[pc];
}
#endif



#if STOCKFISH
// Helper function used to set castling
// rights given the corresponding color and the rook starting square.
// 色とルークの開始位置からキャスリング権を設定するヘルパー関数。
void Position::set_castling_right(Color c, Square rfrom) {

    Square         kfrom = square<KING>(c);
    CastlingRights cr    = c & (kfrom < rfrom ? KING_SIDE : QUEEN_SIDE);

    st->castlingRights |= cr;
    castlingRightsMask[kfrom] |= cr;
    castlingRightsMask[rfrom] |= cr;
    castlingRookSquare[cr] = rfrom;

    Square kto = relative_square(c, cr & KING_SIDE ? SQ_G1 : SQ_C1);
    Square rto = relative_square(c, cr & KING_SIDE ? SQ_F1 : SQ_D1);

    castlingPath[cr] = (between_bb(rfrom, rto) | between_bb(kfrom, kto)) & ~(kfrom | rfrom);
}
#endif

// Sets pinners and where stm can give check. Squares threatened by ~stm are
// computed lazily by compute_threats().
// ピンしている駒と、手番側の駒が王手できる升を設定する。
// Stockfishでは非手番側の利きをcompute_threats()で遅延計算する。
// 将棋側も非手番側の利きは遅延計算する。
#if STOCKFISH
void Position::set_extra_bitboards() const {

    update_slider_blockers(WHITE);
    update_slider_blockers(BLACK);

    Square ksq                              = square<KING>(~sideToMove);
    const auto [bishopAttacks, rookAttacks] = both_attacks_bb(ksq, pieces());

    st->checkSquares[PAWN]   = attacks_bb(PAWN, ksq, ~sideToMove);
    st->checkSquares[KNIGHT] = attacks_bb(KNIGHT, ksq);
    st->checkSquares[BISHOP] = bishopAttacks;
    st->checkSquares[ROOK]   = rookAttacks;
    st->checkSquares[QUEEN]  = st->checkSquares[BISHOP] | st->checkSquares[ROOK];
    st->checkSquares[KING]   = 0;

    st->threats[ALL_PIECES] = 0;
}
#else
// 先後の振り分けも局面実装内に置く。呼び出し元はこのファイル内だけ。
template<bool doNullMove>
inline void Position::set_extra_bitboards() const {
    st->threats[ALL_PIECES] = Bitboard(ZERO);
    sideToMove == BLACK ? set_extra_bitboards<doNullMove, BLACK>()
                       : set_extra_bitboards<doNullMove, WHITE>();
}

template<bool doNullMove, Color Us>
void Position::set_extra_bitboards() const {

    // 🌈　やねうら王独自の改良
    //      null moveのときは前の局面でこの情報は設定されているので更新する必要がない。
    if (!doNullMove)
    {
        update_slider_blockers(WHITE);
        update_slider_blockers(BLACK);
    }

    constexpr Color Them = ~Us;

    Square ksq = square<KING>(Them);

    // 駒種Xによって敵玉に王手となる升のbitboard

    // 歩なら、敵玉ksqから敵側Themの歩の利きを求めると、
    // 自分の歩でその敵玉を王手できる升が得られるため、pawnEffect<Them>(ksq)を使う。

    Bitboard occ = pieces();
    const auto [bishopAttacks, rookAttacks] = both_attacks_bb(ksq, occ);

    // この指し手が二歩でないかは、この時点でテストしない。指し手生成で除外する。なるべくこの手のチェックは遅延させる。
    st->checkSquares[PAWN]   = pawnEffect<Them>(ksq);
    st->checkSquares[KNIGHT] = knightEffect<Them>(ksq);
    st->checkSquares[SILVER] = silverEffect<Them>(ksq);
    st->checkSquares[BISHOP] = bishopAttacks;
    st->checkSquares[ROOK]   = rookAttacks;
    st->checkSquares[GOLD]   = goldEffect<Them>(ksq);

    // 香で王手になる升は利きを求め直さずに飛車で王手になる升を香のstep effectでマスクしたものを使う。
    st->checkSquares[LANCE] = st->checkSquares[ROOK] & lanceStepEffect<Them>(ksq);

    // 王を移動させて直接王手になることはない。それは自殺手である。
    st->checkSquares[KING] = Bitboard(ZERO);

    // 成り駒。この初期化は馬鹿らしいようだが、gives_check()は指し手ごとに呼び出されるので、その処理を軽くしたいので
    // ここでの初期化は許容できる。(このコードはdo_move()に対して1回呼び出されるだけなので)
    st->checkSquares[PRO_PAWN]   = st->checkSquares[GOLD];
    st->checkSquares[PRO_LANCE]  = st->checkSquares[GOLD];
    st->checkSquares[PRO_KNIGHT] = st->checkSquares[GOLD];
    st->checkSquares[PRO_SILVER] = st->checkSquares[GOLD];
    st->checkSquares[HORSE]      = st->checkSquares[BISHOP] | kingEffect(ksq);
    st->checkSquares[DRAGON]     = st->checkSquares[ROOK] | kingEffect(ksq);
}
#endif

#if !STOCKFISH
// 色と駒種をコンパイル時に確定し、駒ごとの利き計算での分岐を減らす。
template<Color Them, PieceType Pt>
static inline Bitboard shogi_threats_by(const Position& pos, const Bitboard& occupied) {
    if constexpr (Pt == PAWN)
        return pawn_attacks_bb<Them>(pos.pieces(Them, PAWN));
    else {
        Bitboard result(ZERO);
        Bitboard attackers = pos.pieces(Them, Pt);
        while (attackers) {
            const Square sq = attackers.pop_lsb();
            if constexpr (Pt == LANCE)
                result |= lanceEffect<Them>(sq, occupied);
            else if constexpr (Pt == KNIGHT)
                result |= knightEffect<Them>(sq);
            else if constexpr (Pt == SILVER)
                result |= silverEffect<Them>(sq);
            else if constexpr (Pt == GOLDS)
                result |= goldEffect<Them>(sq);
            else if constexpr (Pt == BISHOP)
                result |= bishopEffect(sq, occupied);
            else if constexpr (Pt == ROOK)
                result |= rookEffect(sq, occupied);
            else if constexpr (Pt == HORSE)
                result |= horseEffect(sq, occupied);
            else if constexpr (Pt == DRAGON)
                result |= dragonEffect(sq, occupied);
            else if constexpr (Pt == KING)
                result |= kingEffect(sq);
        }
        return result;
    }
}

template<Color Them>
static inline void compute_shogi_threats(const Position& pos, Bitboard* threats) {
    // 自玉を透過した敵の飛び利きも含む。片玉でも安全に自玉を除ける。
    const Bitboard occ = pos.pieces() & ~pos.pieces(~Them, KING);
    Bitboard all(ZERO);
    const auto add = [&](auto tag) {
        constexpr PieceType pt = decltype(tag)::value;
        threats[pt] = shogi_threats_by<Them, pt>(pos, occ);
        all |= threats[pt];
    };
    add(std::integral_constant<PieceType, PAWN>{});
    add(std::integral_constant<PieceType, LANCE>{});
    add(std::integral_constant<PieceType, KNIGHT>{});
    add(std::integral_constant<PieceType, SILVER>{});
    add(std::integral_constant<PieceType, BISHOP>{});
    add(std::integral_constant<PieceType, ROOK>{});
    add(std::integral_constant<PieceType, GOLDS>{});
    add(std::integral_constant<PieceType, KING>{});
    add(std::integral_constant<PieceType, HORSE>{});
    add(std::integral_constant<PieceType, DRAGON>{});
    threats[ALL_PIECES] = all;
}

#endif // !STOCKFISH

void Position::compute_threats() const {
#if STOCKFISH

    Bitboard occ            = pieces() ^ square<KING>(sideToMove);
    st->threats[ALL_PIECES] = st->threats[PAWN]    = xattacks_by(PAWN, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[KNIGHT] = xattacks_by(KNIGHT, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[BISHOP] = xattacks_by(BISHOP, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[ROOK]   = xattacks_by(ROOK, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[QUEEN]  = xattacks_by(QUEEN, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[KING]   = xattacks_by(KING, ~sideToMove, occ);
#else

    if (sideToMove == BLACK)
        compute_shogi_threats<WHITE>(*this, st->threats);
    else
        compute_shogi_threats<BLACK>(*this, st->threats);
#endif
}

// Computes the hash keys of the position, and other
// data that once computed is updated incrementally as moves are made.
// The function is only used when a new position is set up

// 局面のハッシュキーおよび、
// 一度計算すればその後は指し手に応じてインクリメンタルに更新される
// その他のデータを計算する。
// この関数は新しい局面をセットアップするときだけ使われる。

#include "mate/gps_dfpn/packed_effect_study_impl.h"

void Position::set_state() const {

#if STOCKFISH

    st->key               = sideToMove;
    st->minorPieceKey     = 0ULL;
    st->nonPawnKey[WHITE] = st->nonPawnKey[BLACK] = 0ULL;
    st->pawnKey                                   = 0ULL;
    st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = VALUE_ZERO;
    st->checkersBB = attackers_to(square<KING>(sideToMove)) & pieces(~sideToMove);

    set_extra_bitboards();

#else

    // 🌈 やねうら王では、st->keyはboard_keyとhand_keyに分かれる。
    st->board_key = Zobrist::zero;
    st->hand_key  = Zobrist::zero;

#if defined(USE_PARTIAL_KEY)

    st->materialKey       = Zobrist::zero;
    st->minorPieceKey     = Zobrist::zero;
    st->nonPawnKey[WHITE] = st->nonPawnKey[BLACK] = Zobrist::zero;
    st->pawnKey                                   = Zobrist::zero;

#endif
    // 歩以外の駒の価値（nonPawnMaterial）は将棋版では使わない。

    // この局面で自玉に王手している敵駒
    st->checkersBB = attackers_to(square<KING>(sideToMove)) & pieces(~sideToMove);

    // 王手情報の初期化
    set_extra_bitboards<false>();
#endif


#if STOCKFISH
    for (Bitboard b = pieces(); b;)
    {
        Square s  = pop_lsb(b);
        Piece  pc = piece_on(s);
        st->key ^= Zobrist::psq[pc][s];

        if (type_of(pc) == PAWN)
            st->pawnKey ^= Zobrist::psq[pc][s];

        else
        {
            st->nonPawnKey[color_of(pc)] ^= Zobrist::psq[pc][s];

            if (type_of(pc) != KING)
            {
                st->nonPawnMaterial[color_of(pc)] += PieceValue[pc];

                // 📝 StockfishはKNIGHTとBISHOPをminor pieceとして扱っているっぽい。

                if (type_of(pc) <= BISHOP)
                    st->minorPieceKey ^= Zobrist::psq[pc][s];
            }
        }
    }
#else
    for (auto s : pieces())
    {
        auto pc = piece_on(s);

        st->board_key ^= Zobrist::psq[pc][s];

		// やねうら王では、partial keyの更新はこの関数に一元化されている。
        put_piece_for_partial_key(st, pc, s);
    }

    for (auto c : COLOR)
        for (PieceType pr = PAWN; pr < PIECE_HAND_NB; ++pr)
            st->hand_key +=
              Zobrist::hand[c][pr]
              * (i64) hand_count(hand[c], pr);  // 手駒はaddにする(差分計算が楽になるため)

    // --- hand

    st->hand = hand[sideToMove];

#endif

#if STOCKFISH
    if (st->epSquare != SQ_NONE)
        st->key ^= Zobrist::enpassant[file_of(st->epSquare)];

    st->key ^= Zobrist::castling[st->castlingRights];
    st->materialKey = compute_material_key();
    st->piecePlacement = pack_pieces(board);

#else

    // 🌈 将棋では、WHITEが後手番なので、WHITEのほうをZobrist::sideにしておく。
    if (sideToMove == WHITE)
        st->board_key ^= Zobrist::side;

#if defined(GPS_OSL_HASH_STUDY)
    gps_osl_hash_key_ = Mate::GpsDfpn::OslHashKeyStudy::from_position(*this);
#endif

	// st->materialKeyは、put_piece_for_partial_key()で更新済み。
#if defined(GPS_PACKED_EFFECT_STUDY)
    gps_effect_board.init(*this);
#endif
#endif
}

#if STOCKFISH
Key Position::compute_material_key() const {
    Key k = 0;
    for (Piece pc : Pieces)
        for (int cnt = 0; cnt < pieceCount[pc]; ++cnt)
            k ^= Zobrist::psq[pc][8 + cnt];
    return k;
}
#endif


#if !STOCKFISH
// 局面の本体と最初の状態だけを初期化し、未使用の履歴領域は触らない。
void Position::reset_state() {
    std::memset(static_cast<void*>(this), 0, offsetof(Position, stateIdx));
    stateIdx = 0;
    st = &stateInfos[0];
    std::memset(static_cast<void*>(st), 0, sizeof(StateInfo));
}

StateInfo* Position::push_state() {
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    // 探索側で上限を制限する。入力手順などから超過した場合も配列外へ書かない。
    if (stateIdx + 1 >= MAX_HIST)
    {
        sync_cout << "info string StateInfo capacity exceeded (2048 states)" << sync_endl;
        Tools::exit();
    }
    ++stateIdx;
#else
    ++stateIdx;
#endif
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    return &stateInfos[stateIdx];
#else
    return &stateInfos[stateIdx & (MAX_HIST - 1)];
#endif
}

void Position::pop_state() {
    assert(stateIdx > 0);
    --stateIdx;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    st = &stateInfos[stateIdx];
#else
    st = &stateInfos[stateIdx & (MAX_HIST - 1)];
#endif
}

StateInfo* Position::previous_state(usize distance) const {
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    assert(distance <= stateIdx);
    return const_cast<StateInfo*>(&stateInfos[stateIdx - distance]);
#else
    assert(distance < MAX_HIST);
    return const_cast<StateInfo*>(&stateInfos[(stateIdx - distance) & (MAX_HIST - 1)]);
#endif
}

#if defined(USE_MATE_DFPN)
bool Position::mate_history_key(int distance, HASH_KEY& result) const {
    if (distance < 0 || distance > rep_window() || usize(distance) >= MAX_HIST)
        return false;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (usize(distance) > stateIdx) return false;
#endif
    result = previous_state(static_cast<usize>(distance))->key();
    return true;
}
bool Position::mate_history_key_and_check(int distance, HASH_KEY& result, bool& checked) const {
    if (distance < 0 || distance > rep_window() || usize(distance) >= MAX_HIST)
        return false;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (usize(distance) > stateIdx) return false;
#endif
    const auto* state = previous_state(static_cast<usize>(distance));
    result = state->key();
    checked = bool(state->checkersBB);
    return true;
}
#endif // defined(USE_MATE_DFPN)
#endif

void Position::copy_state_infos(const Position& other) {
#if STOCKFISH
    std::memcpy(stateInfos, other.stateInfos, sizeof(stateInfos));
    stateIdx = other.stateIdx;
    st       = &stateInfos[stateIdx];
#else
    assert(this != &other);
    usize stateCount = std::min(other.stateIdx + 1, usize(std::max(16, MAX_REPETITION_PLY)) + 1);
    stateCount = std::min(stateCount, MAX_HIST);
    stateIdx = stateCount - 1;
    for (usize i = 0; i < stateCount; ++i)
    {
        auto& state = stateInfos[stateIdx - i];
        state = *other.previous_state(i);
        // コピー元の履歴を切り詰めるため、各状態から実際に遡れる手数へ補正する。
        // Stockfishは履歴配列全体をコピーするので、この補正を必要としない。
        state.repWindow = std::min(state.repWindow, int(stateIdx - i));
    }
    st = &stateInfos[stateIdx];
#endif
}

#if !STOCKFISH
void Position::copy_from(const Position& other) {
    assert(this != &other);
    std::memcpy(static_cast<void*>(this), &other, offsetof(Position, stateIdx));
    copy_state_infos(other);
}

#if defined(USE_MATE_DFPN)
bool Position::copy_mate_root_from(const Position& other, usize future_states) {
    if (this == &other || future_states >= MAX_HIST)
        return false;
    std::memcpy(static_cast<void*>(this), &other, offsetof(Position, stateIdx));
    stateIdx = 0;
    stateInfos[0] = *other.st;
    st = &stateInfos[0];
    st->repWindow = 0;
    st->continuousCheck[BLACK] = st->continuousCheck[WHITE] = 0;
    st->repetition = 0;
#if !ENABLE_QUICK_DRAW
    st->repetition_times = 0;
#endif
    st->repetition_type = REPETITION_NONE;
    return true;
}

bool Position::copy_mate_history_from(const Position& other, usize history_limit, usize future_states) {
    const int available = other.rep_window();
    if (this == &other || available < 0)
        return false;
    const usize history = static_cast<usize>(available);
    if (history > history_limit || history >= MAX_HIST
        || future_states >= MAX_HIST - history)
        return false;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (history > other.stateIdx) return false;
#endif
    std::memcpy(static_cast<void*>(this), &other, offsetof(Position, stateIdx));
    stateIdx = history;
    for (usize distance = 0; distance <= history; ++distance)
    {
        auto& state = stateInfos[stateIdx - distance];
        state = *other.previous_state(distance);
        state.repWindow = std::min(state.repWindow, int(stateIdx - distance));
    }
    st = &stateInfos[stateIdx];
    return true;
}

void Position::reset_to_mate_root(const Position& root) {
    assert(this != &root && root.rep_window() >= 0 && usize(root.rep_window()) < MAX_HIST);
#if !defined(YANEURAOU_MATE_ENGINE) && !defined(TANUKI_MATE_ENGINE)
    // リングを折り返すほど進んだプレイアウトは、元の履歴を上書きしている。
    // その場合だけルートの履歴をもう一度コピーする。
    const auto plies = std::int64_t(game_ply()) - std::int64_t(root.game_ply());
    if (plies < 0 || plies >= std::int64_t(MAX_HIST - usize(root.rep_window()))) {
        const bool copied = copy_mate_history_from(root, MAX_HIST, 0);
        ASSERT_LV3(copied);
        (void) copied;
        return;
    }
#endif
    std::memcpy(static_cast<void*>(this), &root, offsetof(Position, stateIdx));
    stateIdx = static_cast<usize>(root.rep_window());
    st = &stateInfos[stateIdx];
}
#endif // defined(USE_MATE_DFPN)

void Position::reset_to_root(const Position& root) {
    // copy_from(root) must have prepared the immutable root history once.
    // copy_from(root)で、書き換えないルート以前の履歴を先に準備しておく。
    std::memcpy(static_cast<void*>(this), &root, offsetof(Position, stateIdx));
    const usize stateCount = std::min(root.stateIdx + 1, usize(std::max(16, MAX_REPETITION_PLY)) + 1);
    stateIdx = stateCount - 1;
    st = &stateInfos[stateIdx];
}
#endif

// Initializes the position object with the given FEN string.
// The FEN string is strictly validated; if it is invalid or inconsistent,
// a PositionSetError describing the problem is returned, otherwise std::nullopt.
// StockfishではFENを検証し、不正な場合はPositionSetErrorを返す。
// 将棋版はSFENの盤面・手番・手駒などの形式を検査し、不正を検出するとPositionSetErrorを返す。
// 将棋版の検査は局面の合法性すべてを保証するものではない。

// sfen文字列で盤面を設定する。
std::optional<PositionSetError> Position::set_hirate() { return set(StartSFEN); }

std::optional<PositionSetError> Position::set(const std::string& sfen) {
    reset_state();

    // --- 盤面

    // 盤面左上から。Square型のレイアウトに依らずに処理を進めたいため、Square型は使わない。
    File f = FILE_9;
    Rank r = RANK_1;

    std::istringstream ss(sfen);
    // 盤面を読むときにスペースが盤面と手番とのセパレーターなのでそこを読み飛ばさないようにnoskipwsを指定しておく。
    ss >> std::noskipws;

    u8 token;
    bool    promote = false;
    usize   idx;


    kingSquare[BLACK] = kingSquare[WHITE] = SQ_NB;

    // 1. Piece placement
    // 1. 駒の配置

    for (;;)
    {
        if (!(ss >> token))
            return PositionSetError("Invalid SFEN. Unexpected end of stream.");

        if (std::isspace(token))
            break;

        // 数字は、空の升の数なのでその分だけ筋(File)を進める
        if (std::isdigit(token))
        {
            int skip = token - '0';
            if (skip < 1 || skip > 9)
                return PositionSetError("Invalid SFEN. Invalid number of squares to skip.");
            if (int(f) - skip < int(FILE_1) - 1)
                return PositionSetError("Invalid SFEN. Invalid file reached.");
            if (promote)
                return PositionSetError("Invalid SFEN. Unexpected promoted marker.");
            f -= File(skip);
        }
        // '/'は次の段を意味する
        else if (token == '/')
        {
            if (f != File(int(FILE_1) - 1))
                return PositionSetError("Invalid SFEN. Trying to end rank when not at the end of it.");
            if (r == RANK_9)
                return PositionSetError("Invalid SFEN. Invalid rank reached.");
            if (promote)
                return PositionSetError("Invalid SFEN. Unexpected promoted marker.");

            f = FILE_9;
            ++r;
        }
        // '+'は次の駒が成駒であることを意味する
        else if (token == '+')
        {
            if (promote)
                return PositionSetError("Invalid SFEN. Unexpected promoted marker.");
            promote = true;
        }
        // 駒文字列か？
        else if ((idx = PieceToCharBW.find(token)) != string::npos)
        {
            if (!is_ok(f) || !is_ok(r))
                return PositionSetError("Invalid SFEN. Invalid file reached.");

            // 盤面の(f,r)の駒を設定する
            auto sq = f | r;
            auto pc = Piece(idx);
            if (promote)
            {
                if (is_non_promotable_piece(pc))
                    return PositionSetError("Invalid SFEN. Invalid promoted piece.");
                pc = make_promoted_piece(pc);
            }
            put_piece(pc, sq);


            // 1升進める
            --f;

            // 成りフラグ、戻しておく。
            promote = false;
        }
        else
            return PositionSetError(std::string("Invalid SFEN. Invalid piece: ")
                                    + std::string(1, char(token)));
    }

    if (r != RANK_9 || f != File(int(FILE_1) - 1))
        return PositionSetError("Invalid SFEN. Board state encoding ended but cursor not at end.");

    if (promote)
        return PositionSetError("Invalid SFEN. Unexpected promoted marker.");

    // put_piece()を使ったので更新しておく。
    // set_state()で駒種別のbitboardを参照するのでそれまでにこの関数を呼び出す必要がある。
    update_bitboards();

    // kingSquare[]の更新
    update_kingSquare();

    // 2. Active color
    // 2. 手番

    if (!(ss >> token))
        return PositionSetError("Invalid SFEN. Unexpected end of stream.");
    if (token != 'b' && token != 'w')
        return PositionSetError(std::string("Invalid SFEN. Invalid side to move: ")
                                + std::string(1, char(token)));
    sideToMove = token == 'w' ? WHITE : BLACK;
    if (!(ss >> token) || !std::isspace(token))
        return PositionSetError("Invalid SFEN. Expected whitespace after side to move.");

    //    手駒

    hand[BLACK] = hand[WHITE] = (Hand) 0;
    int ct                    = 0;
    bool hand_token_read      = false;
    for (;;)
    {
        if (!(ss >> token))
        {
            if (hand_token_read)
                break;
            return PositionSetError("Invalid SFEN. Unexpected end of stream.");
        }

        hand_token_read = true;

        if (std::isspace(token))
            break;

        // 手駒なし
        if (token == '-')
            break;

        if (std::isdigit(token))
            // 駒の枚数。歩だと18枚とかあるので前の値を10倍して足していく。
            ct = (token - '0') + ct * 10;
        else if ((idx = PieceToCharBW.find(token)) != string::npos)
        {
            // 個数が省略されていれば1という扱いをする。
            ct = std::max(ct, 1);
            Piece pc = Piece(idx);
            PieceType rpc = raw_type_of(Piece(idx));
            if (rpc < PIECE_HAND_ZERO || PIECE_HAND_NB <= rpc || is_promoted(pc))
                return PositionSetError(std::string("Invalid SFEN. Invalid hand piece: ")
                                        + std::string(1, char(token)));

            // FV38などではこの個数分だけpieceListに突っ込まないといけない。
            for (int i = 0; i < ct; ++i)
            {
				// 手駒を1枚増やす。
                put_hand_piece(color_of(pc), rpc);

            }
            ct = 0;
        }
        else
            return PositionSetError(std::string("Invalid SFEN. Invalid hand piece: ")
                                    + std::string(1, char(token)));
    }

    if (ct != 0)
        return PositionSetError("Invalid SFEN. Missing hand piece after count.");

#if STOCKFISH
    // 3. Castling availability. Compatible with 3 standards: Normal FEN standard,
    // Shredder-FEN that uses the letters of the columns on which the rooks began
    // the game instead of KQkq and also X-FEN standard that, in case of Chess960,
    // if an inner rook is associated with the castling right, the castling tag is
    // replaced by the file letter of the involved rook, as for the Shredder-FEN.
    // 3. キャスリング権。通常のFEN、ルークの開始筋を使うShredder-FEN、
    // Chess960で内側のルークを指定するときに筋の文字を使うX-FENに対応する。
    //
    // NOTE: Due to the prevalence of incorrect (or missing) castling rights the
    // validation is less strict. However, incorrect castling rights are still sanitized.
    // 注: 不正または欠落したキャスリング権の指定が多いため、検証は厳格にしすぎない。
    // ただし、成立しないキャスリング権は取り除く。
    int num_castling_rights = 0;
    for (;;)
    {
        if (!(ss >> token))
            break;

        if (isspace(token))
            break;

        if (num_castling_rights == 0 && token == '-')
        {
            ss >> std::ws;
            break;
        }

        if (++num_castling_rights > 4)
            return PositionSetError("Invalid FEN. Maximum of 4 castling rights can be specified.");

        char upper = toupper(token);
        if (upper != 'K' && upper != 'Q' && (upper < 'A' || upper > 'H'))
            return PositionSetError(std::string("Invalid FEN. Expected castling rights. Got: ")
                                    + std::string(1, token));

        Color  c   = islower(token) ? BLACK : WHITE;
        Square ksq = square<KING>(c);

        if (rank_of(ksq) != relative_rank(c, RANK_1) || file_of(ksq) == FILE_A
            || file_of(ksq) == FILE_H)
            continue;

        Bitboard rooks = pieces(c, ROOK);
        if (upper == 'K')
            rooks &= between_bb(ksq, relative_square(c, SQ_H1));
        else if (upper == 'Q')
            rooks &= between_bb(ksq, relative_square(c, SQ_A1));
        else
            rooks &=
              square_bb(make_square(static_cast<File>(upper - 'A'), relative_rank(c, RANK_1)));

        if (rooks)
        {
            Square rsq = upper == 'K' ? msb(rooks) : lsb(rooks);
            set_castling_right(c, rsq);
        }
    }

    // 4. En passant square.
    // Ignore if square is invalid or not on side to move relative rank 6.
    // 4. アンパッサンの升。無効な升や、手番側から見て6段目でない升は無視する。
    bool          legalEP = false;
    unsigned char col     = '-', row;
    ss >> col;
    if (col != '-')
    {
        if (!(ss >> row))
            return PositionSetError("Invalid FEN. Unexpected end of stream.");

        if ((col >= 'a' && col <= 'h') && (row == (sideToMove == WHITE ? '6' : '3')))
        {
            st->epSquare = make_square(File(col - 'a'), Rank(row - '1'));

            Bitboard pawns = attacks_bb(PAWN, st->epSquare, ~sideToMove) & pieces(sideToMove, PAWN);
            Bitboard target = pieces(~sideToMove, PAWN) & (st->epSquare + pawn_push(~sideToMove));
            Bitboard occ    = pieces() ^ target ^ st->epSquare;

            // En passant square will be considered only if
            // a) side to move have a pawn threatening epSquare
            // b) there is an enemy pawn in front of epSquare
            // c) there is no piece on epSquare or behind epSquare
            // アンパッサンの升は、次の条件をすべて満たす場合にのみ有効とする。
            // a) 手番側のポーンがその升に利いている。
            // b) その升の前に相手のポーンがある。
            // c) その升とその後ろの升に駒がない。
            const bool enpassant =
              pawns && target
              && !(pieces() & (st->epSquare | (st->epSquare + pawn_push(sideToMove))));

            // If no pawn can execute the en passant capture without leaving the king in check, don't record the epSquare
            // 王手を放置せずにアンパッサンできるポーンがなければ、その升を記録しない。
            while (enpassant && pawns && !legalEP)
                legalEP = !(attackers_to(square<KING>(sideToMove), occ ^ pop_lsb(pawns))
                            & pieces(~sideToMove) & ~target);
        }
        else
            return PositionSetError("Invalid FEN. Invalid en-passant square.");
    }

    if (!legalEP)
        st->epSquare = SQ_NONE;

#endif

    // 5-6. Halfmove clock and fullmove number
    // 5-6. 手数(平手の初期局面からの手数)

#if STOCKFISH
    // 📝 Stockfishの場合、rule50とgamePlyが渡される。
    //     このgamePlyは自分が指した回数なのでこれを2倍して、現在の手番(先手なら+0、後手なら+1)を
    //     足してやる必要がある。

    ss >> std::skipws >> st->rule50 >> gamePly;

    // Normally values larger than 99 would be pointless but we do support ignoring 50 move rule for TB purposes.
    // Limit at 2**15 as it's used multiplicatively with position evaluation during search.
    // 通常は99を超える値に意味はないが、テーブルベースで50手ルールを無視する場合にも対応する。
    // 探索中に局面の評価値との乗算に使うため、上限を2の15乗とする。
    if (st->rule50 < 0 || st->rule50 > 32767)
        return PositionSetError("Unsupported position. Rule50 counter out of range.");

    if (gamePly < 0 || gamePly > 100000)
        return PositionSetError("Unsupported position. Game ply out of range.");

    // Convert from fullmove starting from 1 to gamePly starting from 0,
    // handle also common incorrect FEN with fullmove = 0.
    // 1から始まるfullmoveを0から始まるgamePlyに変換する。
    // fullmoveが0という、よくある不正なFENにも対応する。
    gamePly = std::max(2 * (gamePly - 1), 0) + (sideToMove == BLACK);

    chess960 = isChess960;

#else

    // gamePlyとして将棋所では(検討モードなどにおいて)ここで常に1が渡されている。

    // 検討モードにおいても棋譜上の手数を渡して欲しい気がするし、棋譜上の手数がないなら0を渡して欲しい気はする。
    // ここで渡されてきた局面をもとに探索してその指し手を定跡DBに登録しようとするときに、ここの手数が不正確であるのは困る。
    gamePly = 0;
    ss >> std::skipws >> gamePly;

#endif

    // --- StateInfoの更新

    set_state();

	// SFENには直前までの指し手履歴がないため、連続王手の手数はreset_state()で0に初期化する。
	// この局面以降の指し手については、do_move()で連続王手の手数を更新する。

    // --- long effect

#if defined(LONG_EFFECT_LIBRARY)
    // 利きの全計算による更新
    LongEffect::calc_effect(*this);
#endif

    // --- evaluate

#if defined(USE_MATERIAL_VALUE)
    st->materialValue = Eval::material(*this);
#endif

#if defined(USE_CLASSIC_EVAL) && !defined(EVAL_NNUE) && !defined(EVAL_KPPT) && !defined(EVAL_KPP_KKPT)
    Eval::compute_eval(*this);
#endif

    // --- validation

#if STOCKFISH
    assert(pos_is_ok());
#else

#if ASSERT_LV >= 3
    // これassertにしてしまうと、先手玉のいない局面や駒落ちの局面で落ちて困る。
    if (!pos_is_ok())
        std::cout << "info string Illigal Position?" << std::endl;
		// ⚠ UnitTestで駒落ちのテストをするので、そのときに引っかかるが…。
#endif
#endif

    return std::nullopt;
}

#if STOCKFISH
// Overload to initialize the position object with the given endgame code string
// like "KBPKN". It's mainly a helper to get the material key out of an endgame code.
// "KBPKN"のようなエンドゲームの駒構成文字列から局面を初期化する。
// 主に、駒構成文字列からmaterial keyを取得するための補助関数。
std::optional<PositionSetError> Position::set(const string& code, Color c) {

    assert(code[0] == 'K');

    string sides[] = {code.substr(code.find('K', 1)),                                // Weak
                      code.substr(0, std::min(code.find('v'), code.find('K', 1)))};  // Strong
    // sides[0]は弱い側、sides[1]は強い側の駒構成。

    assert(sides[0].length() > 0 && sides[0].length() < 8);
    assert(sides[1].length() > 0 && sides[1].length() < 8);

    std::transform(sides[c].begin(), sides[c].end(), sides[c].begin(), tolower);

    string fenStr = "8/" + sides[0] + char(8 - sides[0].length() + '0') + "/8/8/8/8/" + sides[1]
                  + char(8 - sides[1].length() + '0') + "/8 w - - 0 10";

    return set(fenStr, false);
}
#endif

// Returns a FEN representation of the position. In case of
// Chess960 the Shredder-FEN notation is used. This is mainly a debugging function.
// 局面のFEN表現を返します。Chess960の場合はShredder-FEN表記が使われます。
// これは主にデバッグ用の関数です。

// 📝 局面のsfen文字列を取得する。Position::set()の逆変換。

#if STOCKFISH

string Position::fen() const {

    int                emptyCnt;
    std::ostringstream ss;

    for (Rank r = RANK_8;; --r)
    {
        for (File f = FILE_A; f <= FILE_H; ++f)
        {
            for (emptyCnt = 0; f <= FILE_H && empty(make_square(f, r)); ++f)
                ++emptyCnt;

            if (emptyCnt)
                ss << emptyCnt;

            if (f <= FILE_H)
                ss << PieceToChar[piece_on(make_square(f, r))];
        }

        if (r == RANK_1)
            break;
        ss << '/';
    }

    ss << (sideToMove == WHITE ? " w " : " b ");

    if (can_castle(WHITE_OO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OO))) : 'K');

    if (can_castle(WHITE_OOO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OOO))) : 'Q');

    if (can_castle(BLACK_OO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OO))) : 'k');

    if (can_castle(BLACK_OOO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OOO))) : 'q');

    if (!can_castle(ANY_CASTLING))
        ss << '-';

    ss << (ep_square() == SQ_NONE ? " - " : " " + UCIEngine::square(ep_square()) + " ")
       << st->rule50 << " " << 1 + (gamePly - (sideToMove == BLACK)) / 2;

    return ss.str();
}

#else

std::string Position::sfen() const { return sfen(game_ply()); }

std::string Position::sfen(int gamePly_) const
{
	std::ostringstream ss;

	// --- 盤面
	int emptyCnt;
	for (Rank r = RANK_1; r <= RANK_9; ++r)
	{
		for (File f = FILE_9; f >= FILE_1; --f)
		{
			// それぞれの升に対して駒がないなら
			// その段の、そのあとの駒のない升をカウントする
			for (emptyCnt = 0; f >= FILE_1 && piece_on(f | r) == NO_PIECE; --f)
				++emptyCnt;

			// 駒のなかった升の数を出力
			if (emptyCnt)
				ss << emptyCnt;

			// 駒があったなら、それに対応する駒文字列を出力
			if (f >= FILE_1)
				ss << (piece_on(f | r));
		}

		// 最下段以外では次の行があるのでセパレーターである'/'を出力する。
		if (r < RANK_9)
			ss << '/';
	}

	// --- 手番
	ss << (sideToMove == WHITE ? " w " : " b ");

	// --- 手駒(UCIプロトコルにはないがUSIプロトコルにはある)
	int n;
	bool found = false;
	for (Color c = BLACK; c <= WHITE; ++c)
		for (int pn = 0 ; pn < 7; ++ pn)
		{
			// 手駒の出力順はUSIプロトコルでは規定されていないが、
			// USI原案によると、飛、角、金、銀、桂、香、歩の順である。
			// sfen文字列を一意にしておかないと定跡データーをsfen文字列で書き出したときに
			// 他のソフトで文字列が一致しなくて困るので、この順に倣うことにする。

			const PieceType USI_Hand[7] = { ROOK,BISHOP,GOLD,SILVER,KNIGHT,LANCE,PAWN };
			auto p = USI_Hand[pn];

			// その種類の手駒の枚数
			n = hand_count(hand[c], p);
			// その種類の手駒を持っているか
			if (n != 0)
			{
				// 手駒が1枚でも見つかった
				found = true;

				// その種類の駒の枚数。1ならば出力を省略
				if (n != 1)
					ss << n;

				ss << PieceToCharBW[make_piece(c, p)];
			}
		}

	// 手駒がない場合はハイフンを出力
	if (!found)
		ss << '-';

	// --- 初期局面からの手数

	// ※　裏技 : gamePlyが負なら、sfen文字列末尾の手数を出力しない。
	if (gamePly_ >= 0)
		ss << ' ' << gamePly_;

	return ss.str();
}
#endif


// Calculates st->blockersForKing[c] and st->pinners[~c],
// which store respectively the pieces preventing king of color c from being in check
// and the slider pieces of color ~c pinning pieces of color c to the king.

// st->blockersForKing[c] と st->pinners[~c] を計算します。
// これらはそれぞれ、色 c のキングがチェックされるのを防いでいる駒、
// および、色 ~c のスライダー駒で、色 c の駒をキングに対してピンしている駒を格納します。

void Position::update_slider_blockers(Color c) const {

    Square ksq = square<KING>(c);

#if STOCKFISH
    st->blockersForKing[c] = 0;
    st->pinners[~c]        = 0;
#else
    // 計算途中の値は他で参照しない。ループ中はレジスターに集計し、最後に一度だけ書き戻す。
    Bitboard blockersForKing(ZERO), pinners(ZERO);
#endif

    // Snipers are sliders that attack 's' when a piece and other snipers are removed
    // snipersは、間の駒と他のsnipersを取り除くと玉の升へ利く長い利きの駒。
    // この候補集合から、他のsnipersを除いた盤面で遮る駒が1個のものを調べる。

#if STOCKFISH
    Bitboard snipers = ((attacks_bb(ROOK, ksq) & pieces(QUEEN, ROOK))
                        | (attacks_bb(BISHOP, ksq) & pieces(QUEEN, BISHOP)))
                     & pieces(~c);
#else

    // cは現在の手番ではなく、遮る駒を調べる対象の玉の色。Stockfishも同じ意味で受け取る。
    // 将棋では、c側の玉へ利く敵の香の方向を決めるためにも用いる。

    Bitboard snipers =
      ((pieces(ROOK_DRAGON) & rookStepEffect(ksq))
       | (pieces(BISHOP_HORSE) & bishopStepEffect(ksq))
       // 香に関しては先手玉へのsniperなら、玉より上側をサーチして、そこにある後手の香を探す必要がある。
       | (pieces(LANCE) & lanceStepEffect(c, ksq)))
      & pieces(~c);
#endif

    // snipersを取り除いた障害物(駒)
    Bitboard occupancy = pieces() ^ snipers;

    /*
		1.
			王 歩 ^角 ^飛
			のようなケースはない(王から見て斜め方向にいる角しか列挙していないのでsnipersのbitboardは王の横方向に角がいることはない。)

		2.
		    王 歩 ^飛 ^飛
			のようなケースにおいては、この両方の飛車がpinnersとして列挙されて欲しい。(SEEの処理でこういう列挙がなされて欲しいので)
	*/

    while (snipers)
    {
#if STOCKFISH
        Square   sniperSq = pop_lsb(snipers);
        Bitboard b        = between_bb(ksq, sniperSq) & occupancy;
#else
        Square   sniperSq = snipers.pop_lsb();
        // occupancyから全snipersを除いてあるので、終点sniperSqは必ずANDで消える。
        // Stockfishと同じ結果のまま、終点を追加するORとそのマスクの読み出しを省く。
        Bitboard b        = between_exclusive_bb(ksq, sniperSq) & occupancy;
#endif

        // snipperと玉との間にある駒が1個であるなら。
#if STOCKFISH
        if (b && !more_than_one(b))
#else
        // bは玉とsniperを結ぶ直線上なので、2領域をmergeしてもbitは重ならない。
        // 非ゼロ判定と複数枚判定を、ちょうど1枚かの判定にまとめて分岐を省く。
        ASSERT_LV2(!b.cross_over());
        if (POPCNT64(b.merge()) == 1)
#endif
        {
#if STOCKFISH
            st->blockersForKing[c] |= b;
            if (b & pieces(c))
                st->pinners[~c] |= sniperSq;
#else
            blockersForKing |= b;
            if (b & pieces(c))
                pinners |= sniperSq;
#endif
        }
    }
#if !STOCKFISH
    StateInfo* const state = st;
    state->blockersForKing[c] = blockersForKing;
    state->pinners[~c]        = pinners;
#endif
}


// Computes a bitboard of all pieces which attack a given square.
// Slider attacks use the occupied bitboard to indicate occupancy.
// 指定された升に利く全ての駒のBitboardを求める。
// 長い利きの計算にはoccupiedを盤上の駒の配置として使う。

#if STOCKFISH
Bitboard Position::attackers_to(Square s, Bitboard occupied) const {

    const auto [bishopAttacks, rookAttacks] = both_attacks_bb(s, occupied);

    return (rookAttacks & pieces(ROOK, QUEEN)) | (bishopAttacks & pieces(BISHOP, QUEEN))
         | (attacks_bb(PAWN, s, BLACK) & pieces(WHITE, PAWN))
         | (attacks_bb(PAWN, s, WHITE) & pieces(BLACK, PAWN))
         | (attacks_bb(KNIGHT, s) & pieces(KNIGHT)) | (attacks_bb(KING, s) & pieces(KING));
}
#else
// sに利きのあるc側の駒を列挙する。先後両方。
// (occが指定されていなければ現在の盤面において。occが指定されていればそれをoccupied bitboardとして)

// 🌈 sq == SQ_NBでの呼び出しは合法。この時、Bitboard(ZERO)が返る。

Bitboard Position::attackers_to(Square s, const Bitboard& occupied) const {
    ASSERT_LV3(s <= SQ_NB);
    const auto [bishopAttacks, rookAttacks] = both_attacks_bb(s, occupied);

    // clang-format off

    // sqの地点に敵駒ptをおいて、その利きに自駒のptがあればsqに利いているということだ。
    return
      // 先手の歩・桂・銀・金・HDK
      ((  (pawnEffect<WHITE>(s)   & pieces(PAWN))
		| (knightEffect<WHITE>(s) & pieces(KNIGHT))
        | (silverEffect<WHITE>(s) & pieces(SILVER_HDK))
        | (goldEffect<WHITE>(s)   & pieces(GOLDS_HDK)))
       & pieces(BLACK))
      |

      // 後手の歩・桂・銀・金・HDK
      (((pawnEffect<BLACK>(s)     & pieces(PAWN))
		| (knightEffect<BLACK>(s) & pieces(KNIGHT))
        | (silverEffect<BLACK>(s) & pieces(SILVER_HDK))
        | (goldEffect<BLACK>(s)   & pieces(GOLDS_HDK)))
       & pieces(WHITE))

      // 先後の角・飛・香
      | (bishopAttacks     & pieces(BISHOP_HORSE))
      | (rookAttacks       & (pieces(ROOK_DRAGON) | (pieces(BLACK, LANCE) & lanceStepEffect<WHITE>(s))
      | (pieces(WHITE, LANCE)      & lanceStepEffect<BLACK>(s))
        // 香も、StepEffectでマスクしたあと飛車の利きを使ったほうが香の利きを求めなくて済んで速い。
    ));

	// clang-format on

}
#endif


#if !STOCKFISH
// 盤面を先後反転させた時のsfen文字列を取得する。
std::string Position::flipped_sfen() const { return flipped_sfen(game_ply()); }

std::string Position::flipped_sfen(int gamePly_) const
{
	std::ostringstream ss;

	// --- 盤面
	int emptyCnt;
	for (Rank r = RANK_9; r >= RANK_1; --r)
	{
		for (File f = FILE_1; f <= FILE_9; ++f)
		{
			// それぞれの升に対して駒がないなら
			// その段の、そのあとの駒のない升をカウントする
			for (emptyCnt = 0; f <= FILE_9 && piece_on(f | r) == NO_PIECE; ++f)
				++emptyCnt;

			// 駒のなかった升の数を出力
			if (emptyCnt)
				ss << emptyCnt;

			// 駒があったなら、それに対応する駒文字列を出力
			if (f <= FILE_9)
				// ※　flippedなのでこの駒、先後逆にしないといけないので PIECE_WHITEのbitを反転させる。
				ss << Piece(piece_on(f | r) ^ PIECE_WHITE);
		}

		// 最下段以外では次の行があるのでセパレーターである'/'を出力する。
		if (r > RANK_1)
			ss << '/';
	}

	// --- 手番
	// ※　flippedなのでsideToMoveの逆を出力
	ss << (~sideToMove == WHITE ? " w " : " b ");

	// --- 手駒(UCIプロトコルにはないがUSIプロトコルにはある)
	int n;
	bool found = false;
	for (Color c = BLACK; c <= WHITE; ++c)
		for (int pn = 0 ; pn < 7; ++ pn)
		{
			// 手駒の出力順はUSIプロトコルでは規定されていないが、
			// USI原案によると、飛、角、金、銀、桂、香、歩の順である。
			// sfen文字列を一意にしておかないと定跡データーをsfen文字列で書き出したときに
			// 他のソフトで文字列が一致しなくて困るので、この順に倣うことにする。

			const PieceType USI_Hand[7] = { ROOK,BISHOP,GOLD,SILVER,KNIGHT,LANCE,PAWN };
			auto p = USI_Hand[pn];

			// その種類の手駒の枚数
			// ※ flippedなので、ここをcではなく~c側を見ればflipしたことになる。
			n = hand_count(hand[~c], p);
			// その種類の手駒を持っているか
			if (n != 0)
			{
				// 手駒が1枚でも見つかった
				found = true;

				// その種類の駒の枚数。1ならば出力を省略
				if (n != 1)
					ss << n;

				ss << PieceToCharBW[make_piece(c, p)];
			}
		}

	// 手駒がない場合はハイフンを出力
	if (!found)
		ss << '-';

	// --- 初期局面からの手数

	// ※　裏技 : gamePlyが負なら、sfen文字列末尾の手数を出力しない。
	if (gamePly_ >= 0)
		ss << ' ' << gamePly_;

	return ss.str();
}

// sfen文字列をflip(先後反転)したsfen文字列に変換する。
std::string Position::sfen_to_flipped_sfen(std::string sfen)
{
	Position pos;

	pos.set(sfen);
	return pos.flipped_sfen();
}
#endif


#if !STOCKFISH
namespace {
// 不成の歩・香・桂は合成Bitboardに含まれないため、それらだけが変化する手では再計算を省ける。
// 成りや捕獲による変化を含め、移動前・移動後・捕獲された駒を調べる。
constexpr u32 UpdateBitboardsTypes = ~((1u << PAWN) | (1u << LANCE) | (1u << KNIGHT) | (1u << NO_PIECE_TYPE));

inline bool needs_update_bitboards(Piece a, Piece b, Piece c) {
    return (((1u << type_of(a)) | (1u << type_of(b)) | (1u << type_of(c))) & UpdateBitboardsTypes) != 0;
}
}

// put_piece(), remove_piece(), move_piece()で合成Bitboardに関わる駒を変更したあとに呼び出す。
// これらは指し手生成や1手詰め判定の時に用いる。
void Position::update_bitboards()
{
	// 王・馬・龍を合成したbitboard
	byTypeBB[HDK]			= pieces(KING , HORSE , DRAGON);

	// 金と同じ移動特性を持つ駒
	byTypeBB[GOLDS]			= pieces(GOLD , PRO_PAWN , PRO_LANCE , PRO_KNIGHT , PRO_SILVER);

	// 以下、attackers_to()で頻繁に用いるのでここで1回計算しておいても、トータルでは高速化する。

	// 角と馬
	byTypeBB[BISHOP_HORSE]	= pieces(BISHOP , HORSE);

	// 飛車と龍
	byTypeBB[ROOK_DRAGON]	= pieces(ROOK   , DRAGON);

	// 銀とHDK
	byTypeBB[SILVER_HDK]	= pieces(SILVER , HDK);

	// 金相当の駒とHDK
	byTypeBB[GOLDS_HDK]		= pieces(GOLDS  , HDK);
}

// このクラスが保持しているkingSquare[]の更新。
void Position::update_kingSquare()
{
	for (auto c : COLOR)
	{
		// 玉がいなければSQ_NBを設定しておいてやる。(片玉対応)
		auto b = pieces(c, KING);
		kingSquare[c] = b ? b.pop_lsb() : SQ_NB;
	}
}
#endif

// ----------------------------------
//           Positionの表示
// ----------------------------------

#if STOCKFISH
// Returns an ASCII representation of the position
// 局面をASCII形式で出力する。
std::ostream& operator<<(std::ostream& os, const Position& pos) {

    os << "\n +---+---+---+---+---+---+---+---+\n";

    for (Rank r = RANK_8;; --r)
    {
        for (File f = FILE_A; f <= FILE_H; ++f)
            os << " | " << PieceToChar[pos.piece_on(make_square(f, r))];

        os << " | " << (1 + r) << "\n +---+---+---+---+---+---+---+---+\n";

        if (r == RANK_1)
            break;
    }

    os << "   a   b   c   d   e   f   g   h\n"
       << "\nFen: " << pos.fen() << "\nKey: " << std::hex << std::uppercase << std::setfill('0')
       << std::setw(16) << pos.key() << std::setfill(' ') << std::dec << "\nCheckers: ";

    for (Bitboard b = pos.checkers(); b;)
        os << UCIEngine::square(pop_lsb(b)) << " ";

    if (Tablebases::MaxCardinality >= popcount(pos.pieces()) && !pos.can_castle(ANY_CASTLING))
    {
        std::unique_ptr<Position> p = std::make_unique<Position>();
        p->set(pos.fen(), pos.is_chess960());
        Tablebases::ProbeState s1, s2;
        Tablebases::WDLScore   wdl = Tablebases::probe_wdl(*p, &s1);
        int                    dtz = Tablebases::probe_dtz(*p, &s2);
        os << "\nTablebases WDL: " << std::setw(4) << wdl << " (" << s1 << ")"
           << "\nTablebases DTZ: " << std::setw(4) << dtz << " (" << s2 << ")";
    }

    return os;
}

#else
// 盤面を出力する。(USI形式ではない) デバッグ用。
std::ostream& operator<<(std::ostream& os, const Position& pos)
{
	// 盤面
	for (Rank r = RANK_1; r <= RANK_9; ++r)
	{
		for (File f = FILE_9; f >= FILE_1; --f)
			os << pretty(pos.board[f | r]);
		os << std::endl;
	}

#if !defined (PRETTY_JP)
	// 手駒
	os << "BLACK HAND : " << pos.hand[BLACK] << " , WHITE HAND : " << pos.hand[WHITE] << std::endl;

	// 手番
	os << "Turn = " << pos.sideToMove << std::endl;
#else
	os << "先手 手駒 : " << pos.hand[BLACK] << " , 後手 手駒 : " << pos.hand[WHITE] << std::endl;
	os << "手番 = " << pos.sideToMove << std::endl;
#endif

	// sfen文字列もおまけで表示させておく。(デバッグのときに便利)
	os << "sfen " << pos.sfen() << std::endl;

	return os;
}

#endif





#if !STOCKFISH
// 打ち歩詰め判定に使う。王に打ち歩された歩の升をpawn_sqとして、c側(王側)のpawn_sqへ利いている駒を列挙する。香が利いていないことは自明。
inline Bitboard Position::attackers_to_pawn(Color c, Square pawn_sq) const
{
	ASSERT_LV3(is_ok(c) && pawn_sq <= SQ_NB);

	Color them = ~c;
	const Bitboard& occ = pieces();
    const auto [bishopAttacks, rookAttacks] = both_attacks_bb(pawn_sq, occ);

	// 馬と龍
	const Bitboard bb_hd = /* kingEffect(pawn_sq) & */ pieces(HORSE,DRAGON);
	// 馬、龍の利きは考慮しないといけない。しかしここに玉が含まれるので玉は取り除く必要がある。
	// bb_hdは銀と金のところに加えてしまうことでテーブル参照を一回減らす。

	// sの地点に敵駒ptをおいて、その利きに自駒のptがあればsに利いているということだ。
	// 打ち歩詰め判定なので、その打たれた歩を歩、香、王で取れることはない。(王で取れないことは事前にチェック済)
	return
		(     (knightEffect(them, pawn_sq) &  pieces(KNIGHT)          )
			| (silverEffect(them, pawn_sq) & (pieces(SILVER) | bb_hd) )
			| (goldEffect(them, pawn_sq)   & (pieces(GOLDS)  | bb_hd) )
			| (bishopAttacks  &  pieces(BISHOP_HORSE)    )
			| (rookAttacks    &  pieces(ROOK_DRAGON)     )
			) & pieces(c);
}
#endif

// Tests whether a legal move gives a check
// 合法手が敵玉への王手になるかを判定する。

bool Position::gives_check(Move m) const {
#if STOCKFISH

    assert(m.is_ok());
    assert(color_of(moved_piece(m)) == sideToMove);

    Square from = m.from_sq();
    Square to   = m.to_sq();

    // Is there a direct check?
    // 直接王手になるか。
    if (check_squares(type_of(piece_on(from))) & to)
        return true;

    // Is there a discovered check?
    // 開き王手になるか。
    if (blockers_for_king(~sideToMove) & from)
        return !(line_bb(from, to) & pieces(~sideToMove, KING)) || m.type_of() == CASTLING;

    switch (m.type_of())
    {
    case NORMAL :
        return false;

    case PROMOTION :
        return attacks_bb(m.promotion_type(), to, pieces() ^ from) & pieces(~sideToMove, KING);

    // En passant capture with check? We have already handled the case of direct
    // checks and ordinary discovered check, so the only case we need to handle
    // is the unusual case of a discovered check through the captured pawn.
    // 直接王手と通常の開き王手は判定済みなので、取られたポーン越しの開き王手だけを調べる。
    case EN_PASSANT : {
        Square   capsq                          = make_square(file_of(to), rank_of(from));
        Bitboard b                              = (pieces() ^ from ^ capsq) | to;
        const auto [bishopAttacks, rookAttacks] = both_attacks_bb(square<KING>(~sideToMove), b);

        return (rookAttacks & pieces(sideToMove, QUEEN, ROOK))
             | (bishopAttacks & pieces(sideToMove, QUEEN, BISHOP));
    }
    default :  //CASTLING
    {
        // Castling is encoded as 'king captures the rook'
        // キャスリングはキングがルークを取る指し手として表現する。
        Square rto = relative_square(sideToMove, to > from ? SQ_F1 : SQ_D1);

        return check_squares(ROOK) & rto;
    }
    }
#else
	// 指し手がおかしくないか
	ASSERT_LV3(m.is_ok());

	// 移動先
	const Square to = m.to_sq();

	// 駒打ち・移動する指し手どちらであってもmoved_piece(m)で成り後の駒が取得できるので
	// 直接王手の処理は共通化できる。
	if (st->checkSquares[type_of(moved_piece(m))] & to)
		return true;

	// -- 移動する指し手ならば、これで開き王手になるかどうかの判定が必要。

	// 移動元
	const Square from = m.from_sq();

	// 開き王手になる駒の候補があるとして、fromにあるのがその駒で、fromからtoは玉と直線上にないなら
	// 前提条件より、fromにあるのが自駒であることは確定しているので、pieces(sideToMove)は不要。
	return  !m.is_drop()
		&& (((blockers_for_king(~sideToMove) /*& pieces(sideToMove)*/) & from)
		&&  !aligned(from, to, square<KING>(~sideToMove)));
#endif
}

#if !STOCKFISH
// 現局面に合法手がないかを判定する。指し手生成を伴うため、通常の探索では使わず、
// 最大手数超過時の詰み判定など、限られた経路で呼び出す。
bool Position::is_mated() const
{
	// 不成を省略しても合法手の有無は変わらないので、LEGAL_ALLである必要はない。
	return MoveList<LEGAL>(*this).size() == 0;
}

// ----------------------------------
//      指し手の合法性のテスト
// ----------------------------------

bool Position::legal_drop(const Square to) const
{
	const auto us = sideToMove;

	// 打とうとする歩の利きに相手玉がいることは前提条件としてクリアしているはず。
	ASSERT_LV3(pawnEffect(us, to) == square_bb(square<KING>(~us)));

	// この歩に利いている自駒(歩を打つほうの駒)がなければ詰みには程遠いのでtrue
	if (!effected_to(us, to))
		return true;

	// ここに利いている敵の駒があり、その駒で取れるなら打ち歩詰めではない
	// ここでは玉は除外されるし、香が利いていることもないし、そういう意味では、特化した関数が必要。
	Bitboard b = attackers_to_pawn(~us, to);

	// 敵玉に対するpinしている駒(自駒も含むが、bが敵駒なので問題ない。)
	Bitboard pinned = blockers_for_king(~us);

	// pinされていない駒が1つでもあるなら、相手はその駒で取って何事もない。
	if (b & (~pinned | file_bb(to)))
		return true;

	// 攻撃駒はすべてpinされていたということであり、
	// 王の頭に打たれた打ち歩をpinされている駒で取れるケースは、
	// いろいろあるが、例1),例2)のような場合であるから、例3)のケースを除き、
	// いずれも玉の頭方向以外のところからの玉頭方向への移動であるから、
	// pinされている方向への移動ということはありえない。
	// 例3)のケースを除くと、この歩は取れないことが確定する。
	// 例3)のケースを除外するために同じ筋のものはpinされていないものとして扱う。
	//    上のコードの　 " | FILE_BB[file_of(to)] " の部分がそれ。

	// 例1)
	// ^玉 ^角  飛
	//  歩

	// 例2)
	// ^玉
	//  歩 ^飛
	//          角

	// 例3)
	// ^玉
	//  歩
	// ^飛
	//  香

	// 玉の退路を探す
	// 自駒がなくて、かつ、to(はすでに調べたので)以外の地点

	// 相手玉の場所
	Square sq_king = square<KING>(~us);

#if !defined(LONG_EFFECT_LIBRARY)
	// LONG EFFECT LIBRARYがない場合、愚直に8方向のうち逃げられそうな場所を探すしかない。

	Bitboard escape_bb = kingEffect(sq_king) & ~pieces(~us);
	escape_bb ^= to;
	auto occ = pieces() ^ to; // toには歩をおく前提なので、ここには駒があるものとして、これでの利きの遮断は考えないといけない。
	while (escape_bb)
	{
		Square king_to = escape_bb.pop_lsb();
		if (!attackers_to(us, king_to, occ))
			return true; // 退路が見つかったので打ち歩詰めではない。
	}

	// すべての検査を抜けてきたのでこれは打ち歩詰めの条件を満たしている。
	return false;
#else
	// LONG EFFECT LIBRARYがあれば、玉の8近傍の利きなどを直列化して逃げ場所があるか調べるだけで良いはず。

	auto a8_effet_us = board_effect[us].around8(sq_king);
	// 玉の逃げ場所は、本来はEffect8::around8(escape_bb,sq_king)なのだが、どうせaround8が8近傍だけを直列化するので、
	// これが玉の利きと一致しているからこのkingEffect(sq_king)でマスクする必要がない。
	auto a8_them_movable = Effect8::around8(~pieces(~us), sq_king) & Effect8::board_mask(sq_king);

	// 打った歩での遮断を考える前の段階で、すでに歩を打つ側の利きがない升があり、
	// そこに移動できるのであれば、これは打ち歩詰めではない。
	if (~a8_effet_us & a8_them_movable)
		return true;

	// 困ったことに行けそうな升がなかったので打った歩による利きの遮断を考える。
	// いまから打つ歩による遮断される升の利きが2以上でなければそこに逃げられるはず。
	auto a8_long_effect_to = long_effect.directions_of(us, to);
	auto to_dir = (us == BLACK) ? DIRECT_D : DIRECT_U;  // 王から見た歩の方角
	auto a8_cutoff_dir = Effect8::cutoff_directions(to_dir, a8_long_effect_to);
	auto a8_target = a8_cutoff_dir & a8_them_movable & ~board_effect[us].around8_greater_than_one(sq_king);

	return a8_target != 0;
#endif
}

// 二歩でなく、かつ打ち歩詰めでないならtrueを返す。
bool Position::legal_pawn_drop(const Color us, const Square to) const
{
	return !((pieces(us, PAWN) & file_bb(to))                               // 二歩
		|| ((pawnEffect(us, to) == square_bb(square<KING>(~us)) && !legal_drop(to)))); // 打ち歩詰め
}

// mがpseudo_legalな指し手であるかを判定する。
// ※　pseudo_legalとは、擬似合法手(自殺手が含まれていて良い)
// 置換表の指し手でdo_move()して良いのかの事前判定のために使われる。
// 指し手生成ルーチンのテストなどにも使える。(指し手生成ルーチンはpseudo_legalな指し手を返すはずなので)
// killerのような兄弟局面の指し手がこの局面において合法かどうかにも使う。
// ※　置換表の検査だが、pseudo_legal()で擬似合法手かどうかを判定したあとlegal()で自殺手でないことを
// 確認しなくてはならない。このためpseudo_legal()とlegal()とで重複する自殺手チェックはしていない。
//
//
// Move::win()やMove::none()などの特殊なMove16は、to_move()が駒情報を補わずMoveに変換する。
// その結果をpseudo_legal()に渡した場合はfalseを返す。
//
// generate_all_legal_moves : これがtrueならば、歩の不成も合法手扱い。
bool Position::pseudo_legal(const Move m, bool generate_all_legal_moves) const {
	return generate_all_legal_moves ? pseudo_legal_s<true>(m) : pseudo_legal_s<false>(m);
}

// ※　mがこの局面においてpseudo_legalかどうかを判定するための関数。
template <bool All>
bool Position::pseudo_legal_s(const Move m) const {

	const Color  us = sideToMove;
	const Square to = m.to_sq(); // 移動先

	if (m.is_drop())
	{
		const PieceType pr = m.move_dropped_piece();
		// 置換表から取り出してきている以上、一度は指し手生成ルーチンで生成した指し手のはずであり、
		// KING打ちのような値であることはないと仮定できる。

		// Moveの上位16bitに含まれる移動後の駒と一致するかを確認する。
		if (moved_piece(m) != make_piece(us, pr))
			return false;

		ASSERT_LV3(PAWN <= pr && pr < KING);

		// 打つ先の升が埋まっていたり、その手駒を持っていなかったりしたら駄目。
		if (piece_on(to) != NO_PIECE || hand_count(hand[us], pr) == 0)
			return false;

		if (checkers())
		{
			// 王手されている局面なので合駒でなければならない
			Bitboard target = checkers();
			Square checksq = target.pop_lsb();

			// 王手している駒を1個取り除いて、もうひとつあるということは王手している駒が
			// 2つあったということであり、両王手なので合い利かず。
			if (target)
				return false;

			// 王と王手している駒との間の升に駒を打っていない場合、それは王手を回避していることに
			// ならないので、これは非合法手。
            // toが空升であることは確認済み。占有升checksqを足すORとマスク読み出しは不要。
			if (!(between_exclusive_bb(square<KING>(us), checksq) & to))
				return false;
		}

		// 歩のとき、二歩および打ち歩詰めであるなら非合法手
		if (pr == PAWN && !legal_pawn_drop(us, to))
			return false;

		// --- 移動できない升への歩・香・桂打ちについて

		// 打てない段に打つ歩・香・桂の指し手はそもそも生成されていない。
		// 置換表のhash衝突で、後手の指し手が先手の指し手にならないことは保証されている。
        // (hash keyのbit0を手番とし、TTもこのbitで先後のクラスタを分離しているので)

		// しかし、Counter Moveの手は手番に関係ないので(駒種を保持していないなら)取り違える可能性があるため
		// (しかも、その可能性はそこそこ高い)、ここで合法性をチェックする必要がある。
		// →　指し手生成の段階で駒種を保存するようにしたのでこのテスト不要。

	}
	else {

		const Square from = m.from_sq();
		const Piece pc    = piece_on(from);

		// 動かす駒が自駒でなければならない
		if (pc == NO_PIECE || color_of(pc) != us)
			return false;

		// toに移動できないといけない。
		if (!(attacks_bb(pc, from, pieces()) & to))
			return false;

		// toの地点に自駒があるといけない
		if (pieces(us) & to)
			return false;

		PieceType pt = type_of(pc);
		if (m.is_promote())
		{
			// --- 成る指し手

			// 成れない駒の成りではないことを確かめないといけない。
			if (is_non_promotable_piece(pc))
				return false;

			// Moveの上位16bitに含まれる移動後の駒と一致するかを確認する。
			if (moved_piece(m) != make_promoted_piece(pc))
				return false;
		}
		else {

			// --- 成らない指し手
			// ※　MOVE_WINやMOVE_NULLに対してfalseが返ることを保証しなければならないので以下の実装時に注意すること。

			// Moveの上位16bitに含まれる移動後の駒と一致するかを確認する。
			if (moved_piece(m) != pc)
				return false;

			// is_ok(m) == falseな指し手、具体的にはMOVE_WINやMOVE_NULLに対して本関数がfalseを返すことを保証する。
			// 
			// 特殊なMove16をto_move()で変換した場合、駒情報は補われないので、
			// moved_piece(m) == NO_PIECEであるが、from_sq(m)のPieceがたまたまNO_PIECEであった場合、
			// ここまで抜けてくるのでその場合、falseを返すことを保証しなければならない。
			if (pt == NO_PIECE_TYPE)
				return false;

			// 駒打ちのところに書いた理由により、不成で進めない升への指し手のチェックも不要。
			// 間違い　→　駒種をmoveに含めていないならこのチェック必要だわ。
			// 52から51銀のような指し手がkillerやcountermoveに登録されていたとして、52に歩があると
			// 51歩不成という指し手を生成してしまう…。
			// あと、歩や大駒が敵陣において成らない指し手も不要なのでは..。

			if (All)
			{
				// 歩と香に関しては1段目への不成は不可。
				// 桂は、桂飛びが出来る駒は桂しかないので
				// 移動元と移動先がこれであるかぎり、それは桂の指し手生成によって生成されたものだから
				// これが非合法手であることはない。

				if (pt == PAWN || pt == LANCE)
					if ((us == BLACK && rank_of(to) == RANK_1) || (us == WHITE && rank_of(to) == RANK_9))
						return false;
			}
			else {

				// 歩の不成と香の2段目への不成を禁止。
				// 大駒の不成を禁止
				switch (pt)
				{
				case PAWN:
					if (enemy_field(us) & to)
						return false;
					break;

				case LANCE:
					if ((us == BLACK && rank_of(to) <= RANK_2) || (us == WHITE && rank_of(to) >= RANK_8))
						return false;
					break;

				case BISHOP:
				case ROOK:
					if (enemy_field(us) & (square_bb(from) | square_bb(to)))
						return false;
					break;

				default:
					break;
				}
			}

		}

		// 王手している駒があるのか
		if (checkers())
		{
			// このとき、指し手生成のEVASIONで生成される指し手と同等以上の条件でなければならない。

			// 動かす駒は王以外か？
			if (type_of(pc) != KING)
			{
				// 両王手なら王の移動をさせなければならない。
				if (checkers().more_than_one())
					return false;

				// 指し手は、王手を遮断しているか、王手している駒の捕獲でなければならない。
				// ※　王手している駒と王の間に王手している駒の升を足した升が駒の移動先であるか。
				// 例) 王■■■^飛
				// となっているときに■の升か、^飛 のところが移動先であれば王手は回避できている。
				// (素抜きになる可能性はあるが、そのチェックはここでは不要)
                // 単独王手のbitboardを再利用し、終点の升マスクを表から作り直さない。
                const Bitboard checker = checkers();
                if (!((between_exclusive_bb(square<KING>(us), checker.lsb()) | checker) & to))
					return false;
			}

			// 玉の自殺手のチェックはlegal()のほうで調べているのでここではやらない。

		}
	}

	return true;
}
#endif

#if STOCKFISH
// Takes a random move and tests whether the move is legal. It is used to validate moves
// from TT that can be corrupted due to SMP concurrent access or hash position key aliasing.
// 任意の指し手の合法性を調べる。並行アクセスやハッシュキーの衝突で壊れ得る
// 置換表の指し手を検証するために使う。
bool Position::legal(Move m) const {

    Color  us   = sideToMove;
    Square from = m.from_sq();
    Square to   = m.to_sq();
    Piece  pc   = moved_piece(m);

    // Use a slower but simpler function for uncommon cases
    // まれな指し手には、低速だが単純な方法を使う。
    if (m.type_of() != NORMAL)
        return MoveList<ALL>(*this).contains(m);

    // Is not a promotion, so the promotion piece must be empty
    // 成りではないため、成り駒の指定はない。
    assert(m.promotion_type() - KNIGHT == NO_PIECE_TYPE);

    // If the 'from' square is not occupied by a piece belonging to the side to
    // move, the move is obviously not legal.
    // 移動元に手番側の駒がなければ合法手ではない。
    if (pc == NO_PIECE || color_of(pc) != us)
        return false;

    // The destination square cannot be occupied by a friendly piece
    // 移動先に自駒があってはならない。
    if (pieces(us) & to)
        return false;

    // Handle the special case of a pawn move
    // ポーンの指し手を個別に扱う。
    if (type_of(pc) == PAWN)
    {
        // We have already handled promotion moves, so destination cannot be on the 8th/1st rank
        // 成りは処理済みなので、移動先は最終段にはならない。
        if ((Rank8BB | Rank1BB) & to)
            return false;

        // Check if it's a valid capture, single push, or double push
        // 捕獲、1マス前進、2マス前進のいずれかが成立するか確認する。
        const bool isCapture    = bool(attacks_bb(PAWN, from, us) & pieces(~us) & to);
        const bool isSinglePush = (from + pawn_push(us) == to) && empty(to);
        const bool isDoublePush = (from + 2 * pawn_push(us) == to)
                               && (relative_rank(us, from) == RANK_2) && empty(to)
                               && empty(to - pawn_push(us));

        if (!(isCapture || isSinglePush || isDoublePush))
            return false;
    }
    else if (!(attacks_bb(type_of(pc), from, pieces()) & to))
        return false;


    if (type_of(pc) != KING)
    {
        if (checkers())
        {
            // In double check, only a king move can evade
            // 両王手はキングの移動でのみ回避できる。
            if (more_than_one(checkers()))
                return false;

            // The move must block the check or capture the checker
            // 王手を遮るか、王手している駒を取る必要がある。
            if (!(between_bb(square<KING>(us), lsb(checkers())) & to))
                return false;
        }
        // When not in check, a non-king move is legal if and only if it is not pinned
        // or it is moving along the ray towards or away from the king.
        // 王手されていない場合、キング以外の手はピンされていないか、ピンの直線上を移動する必要がある。
        return !(blockers_for_king(us) & from) || line_bb(from, to) & pieces(us, KING);
    }
    else
        // If the moving piece is a king, check whether the destination square is
        // attacked by the opponent.
        // キングの移動先に相手の利きがないことを確認する。
        return !(to & threats_by(ALL_PIECES));
}

#else
// 疑似合法手を前提に、自玉への王手が残らないかを判定する。
// 駒打ちのルールや王手回避など、疑似合法性の確認は呼び出し側で済ませる。
bool Position::legal(Move m) const
{
	if (m.is_drop())
		// 打ち歩詰めは指し手生成で除外されている。
		return true;
	else
	{
		Color us    = sideToMove;
		Square from = m.from_sq();

		ASSERT_LV5(color_of(piece_on(m.from_sq())) == us);
		ASSERT_LV5(piece_on(square<KING>(us)) == make_piece(us, KING));

		// もし移動させる駒が玉であるなら、行き先の升に相手側の利きがないかをチェックする。
		if (type_of(piece_on(from)) == KING)
			return !effected_to(~us, m.to_sq(), from);

		// blockers_for_king()は、pinされている駒(自駒・敵駒)を表現するが、fromにある駒は自駒であることは
		// わかっているのでこれで良い。
		return !(blockers_for_king(us) & from)
			 || aligned(from, m.to_sq(), square<KING>(us));
	}
}

#endif

#if !STOCKFISH
// legal()では、成れるかどうかのチェックをしていない。
// (先手の指し手を後手の指し手と混同しない限り、指し手生成された段階で
// 成れるという条件は満たしているはずだから)
// しかし、先手の指し手を後手の指し手と取り違えた場合、この前提が崩れるので
// これをチェックするための関数。成れる条件を満たしていない場合、falseが返る。
bool Position::legal_promote(Move m) const
{
	// 成りの指し手にしか関与しない
	if (!m.is_promote())
		return true;

	Color us = sideToMove;
	Square from = m.from_sq();
	Square to   = m.to_sq();

	// 移動元か移動先が敵陣でなければ成れる条件を満たしていない。
	return enemy_field(us) & (square_bb(from) | square_bb(to));
}

// 置換表から取り出したMoveを32bit化する。
Move Position::to_move(Move16 m16) const
{
	// Move16には特殊な指し手も含まれるため、is_ok()を前提にしない。
	// 32bitのMoveに変換した時点では、上位16bitの駒情報はまだ0。
	Move m = (Move)m16.to_u16();

	// 特殊な指し手は駒情報を補わずそのまま返す。
	// TTに保存されたMOVE_WINは、探索側で宣言勝ちを再確認する。
	if (!m.is_ok())
		return m;

	if (m.is_drop())
		return Move(m.to_u16() + (u32(make_piece(side_to_move(), m.move_dropped_piece())) << 16));

	// 移動元にある駒が、現在の手番の駒であることを保証する。
	// 現在の手番の駒でないか、駒がなければMOVE_NONEを返す。
	Piece moved_piece = piece_on(m.from_sq());
	if (color_of(moved_piece) != side_to_move() || moved_piece == NO_PIECE)
		return Move::none();

	// promoteで成ろうとしている駒は成れる駒であることを保証する。
	if (m.is_promote())
	{
		// 成駒や金・玉であるなら、これ以上成れない。これは非合法手である。
		if (is_non_promotable_piece(moved_piece))
			return Move::none();

		return Move(m.to_u16() + (u32(make_promoted_piece(moved_piece)) << 16));
	}

	// 通常の移動
	return Move(m.to_u16() + (u32(moved_piece) << 16));
}
#endif


// ----------------------------------
//      局面を進める/戻す
// ----------------------------------

// Makes a move, and saves all information necessary
// to a StateInfo object. The move is assumed to be legal.
// If a pointer to the shared histories is passed, their entries for the
// new position will be prefetched.
// 合法手で盤面を1手進め、戻すために必要な情報をStateInfoへ保存する。
// 共有履歴へのポインタを渡した場合は、新局面の履歴エントリーを先読みする。
// ⚠ m として Move::none()はもちろん、Move::null() , Move::resign()などお断り。
template<Color Us, typename T>
void Position::do_move_impl(Move m, bool givesCheck, const T* tt,
                            [[maybe_unused]] const SharedHistories* history
#if defined(EVAL_SFNN) || defined(EVAL_NNUE) || defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
                            , Eval::DirtyPiece* dirty
#endif
                            ) {

#if defined(GPS_MOVE_COUNT_STUDY) && defined(YANEURAOU_MATE_ENGINE)
    gps_move_count.fetch_add(1, std::memory_order_relaxed);
#endif

    ASSERT_LV3(m.is_ok());
#if defined(GPS_PACKED_EFFECT_STUDY)
    const std::uint64_t gps_previous_changed[COLOR_NB] = {
      gps_effect_board.effected_changed[BLACK], gps_effect_board.effected_changed[WHITE]};
    const std::uint64_t gps_previous_mask[COLOR_NB] = {
      gps_effect_board.effected_mask[BLACK], gps_effect_board.effected_mask[WHITE]};
    std::uint64_t gps_previous_pin[COLOR_NB];
    std::uint64_t gps_previous_king8[COLOR_NB];
    std::uint8_t gps_previous_mobility[COLOR_NB][8];
    std::memcpy(gps_previous_pin, gps_effect_board.pin_or_open, sizeof(gps_previous_pin));
    std::memcpy(gps_previous_king8, gps_effect_board.king8_info, sizeof(gps_previous_king8));
    std::memcpy(gps_previous_mobility, gps_effect_board.king_mobility, sizeof(gps_previous_mobility));
    std::uint8_t gps_moving = 255, gps_taken = 255;
    if (gps_effect_valid()) gps_effect_board.forward(m, Us, gps_moving, gps_taken);
#endif


    // ----------------------
    //  StateInfoの更新
    // ----------------------

#if !STOCKFISH
    // 現局面の盤面キーを基に次局面のキーを更新する。
    // 将棋版は盤面と手駒を別々に計算し、StateInfo::board_keyとhand_keyへ格納する。
    HASH_KEY k = st->board_key ^ Zobrist::side;

    // 🌈 将棋だと手駒がある。手駒用のhash keyを別途用意
    HASH_KEY h = st->hand_key;
#endif

    // Copy some fields of the old state to our new StateInfo object except the
    // ones which are going to be recalculated from scratch anyway

    // 古い状態の一部のフィールドを新しいStateInfoオブジェクトにコピーする。
    // ただし、最初から再計算されるフィールドは除外する。

    /* 📓 StateInfoのmemcpy()について

		StateInfoの先頭から再計算するキーの直前までをコピーする。
		将棋版のコピー境界はboard_key、Stockfish版はkeyである。
		こうしたほうが、in-placeで書き換えができるのでプログラムがすっきりする。

		undo_moveではリング内の位置を戻すだけで、以前のStateInfoを再利用できるので
		細かい更新処理が必要なものはここに載せておけばundoが速くなる。
	*/

    StateInfo* previousSt = st;
#if STOCKFISH
    stateIdx              = (stateIdx + 1) & (MAX_HIST - 1);
    st                    = &stateInfos[stateIdx];
    std::memcpy(st, previousSt, offsetof(StateInfo, key));

    Key k = previousSt->key ^ Zobrist::side;
#else
    st = push_state();
    std::memcpy(static_cast<void*>(st), previousSt, offsetof(StateInfo, board_key));
#if defined(GPS_PACKED_EFFECT_STUDY)
    st->gps_moving_id = gps_moving; st->gps_captured_id = gps_taken;
    st->gps_previous_effected_changed[BLACK] = gps_previous_changed[BLACK];
    st->gps_previous_effected_changed[WHITE] = gps_previous_changed[WHITE];
    st->gps_previous_effected_mask[BLACK] = gps_previous_mask[BLACK];
    st->gps_previous_effected_mask[WHITE] = gps_previous_mask[WHITE];
    std::memcpy(st->gps_previous_pin_or_open, gps_previous_pin, sizeof(gps_previous_pin));
    std::memcpy(st->gps_previous_king8_info, gps_previous_king8, sizeof(gps_previous_king8));
    std::memcpy(st->gps_previous_king_mobility, gps_previous_mobility, sizeof(gps_previous_mobility));
#endif
#endif

    // --- 手数がらみのカウンターのインクリメント

    // Increment ply counters. In particular, rule50 will be reset to zero later on
    // in case of a capture or a pawn move.

    // 手数カウンタをインクリメントする。
    // 特に、キャプチャやポーンの手の場合は、後でrule50が0にリセットされる。

    ++gamePly;

#if STOCKFISH
    ++st->rule50;
    st->repWindow = std::min(st->repWindow + 1, MAX_HIST - 1);
#else
    // 将棋では捕獲・歩の移動でも以前の局面へ戻り得るので、そこで0には戻さない。
    // 保持領域の上限までで打ち止めにし、千日手検査時の保持手数との比較を省く。
    st->repWindow = std::min(st->repWindow + 1, int(MAX_HIST - 1));
#endif

#if STOCKFISH
    Color us   = sideToMove;
    Color them = ~us;
#else
    // 🌈 やねうら王では手番がtemplate引数になっている。
    constexpr Color them = ~Us;
#endif


#if defined(USE_BOARD_EFFECT_PREV)
    // NNUE-HalfKPE9
    // 現局面のboard_effectをコピー
    std::memcpy(board_effect_prev, board_effect, sizeof(board_effect));
    board_effect_prev_valid = true;
#endif


    // ----------------------
    //    盤面の更新処理
    // ----------------------

	/*
		📓
			1. drop(駒打ち)
			2. 通常移動
				a. capture(移動先で駒を取る場合)
				b. promote(移動させる駒を成る場合)

				a. b. は独立。
				promoteしなければ、通常移動。

			以下のような処理フローになる。

			if (drop) {
				remove_hand_piece(us, pr);
				put_piece(to, pc);
			} else {
				if (captured) {
					remove_piece(to);
				}
				if (promote) {
					remove_piece(from);
					put_piece(to, promoted_pc);
				} else {
					move_piece(from,to);
				}
			}

			🤔 promoteのところを分けるの面倒くさいな…。
	*/


#if STOCKFISH
    Square from     = m.from_sq();
    Square to       = m.to_sq();
    Piece  pc       = piece_on(from);
    Piece  captured = m.type_of() == EN_PASSANT ? make_piece(them, PAWN) : piece_on(to);
#else
    // 将棋だと手駒から打てるのでこの時点ではfromとpcは確定できない。

    // 移動先の升
    Square to = m.to_sq();
    ASSERT_LV2(is_ok(to));

    // 捕獲される駒
    Piece captured = piece_on(to);

#if defined(GPS_OSL_HASH_STUDY)
    gps_osl_hash_key_ = gps_osl_hash_key_.after(m, captured);
#endif

    // 玉を取る指し手が実現することはない。この直前の局面で玉を逃げる指し手しか合法手ではないし、
    // 玉を逃げる指し手がないのだとしたら、それは詰みの局面であるから。

    ASSERT_LV3(type_of(captured) != KING);

#endif

#if defined(USE_MATERIAL_VALUE)
    // 駒割りの差分計算用
    int materialDiff;
#endif

#if defined(EVAL_SFNN) || defined(EVAL_NNUE) || defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
    if (dirty) {
        dirty->pc = moved_piece_before(m);
        dirty->after = moved_piece(m);
        dirty->captured = captured;
        dirty->from = m.is_drop() ? SQ_NONE : m.from_sq();
        dirty->to = to;
        dirty->handSlot = m.is_drop() ? hand_count(hand[Us], raw_type_of(dirty->pc)) - 1
                         : captured ? hand_count(hand[Us], raw_type_of(captured)) : 0;
    }
#endif

    if (m.is_drop())
    {
        // --- 駒打ち

        // 移動先の升は空のはず
        ASSERT_LV3(empty(to));

        Piece     pc = moved_piece(m);
        PieceType pr = raw_type_of(pc);
        ASSERT_LV3(PAWN <= pr && pr < PIECE_HAND_NB);

        // Zobrist keyの更新
        h -= Zobrist::hand[Us][pr];
        k ^= Zobrist::psq[pc][to];

        // なるべく早い段階でのTTに対するprefetch
        // 駒打ちのときはこの時点でTT entryのアドレスが確定できる
        if constexpr (std::is_same_v<T, TranspositionTable>)
        {
            const auto key = k ^ h;
            prefetch(tt->get_cluster(key));
        }

        put_piece(pc, to);
        put_piece_for_partial_key(st, pc, to);


        remove_hand_piece(Us, pr);

        // 王手している駒のbitboardを更新する。
        // 駒打ちなのでこの駒で王手になったに違いない。
		// 駒打ちで両王手はありえないので王手している駒はいまtoに置いた駒のみ。
        if (givesCheck)
        {
            st->checkersBB = square_bb(to);
            st->continuousCheck[Us] += 2;
        }
        else
        {
            st->checkersBB          = Bitboard(ZERO);
            st->continuousCheck[Us] = 0;
        }

        // 駒打ちは捕獲した駒がない。
        st->capturedPiece = NO_PIECE;

        // put_piece()などを用いたのでupdateする
        if (needs_update_bitboards(pc, pc, NO_PIECE))
            update_bitboards();

#if defined(USE_MATERIAL_VALUE)
        // 駒打ちなので駒割りの変動なし。
        materialDiff = 0;
#endif

#if defined(LONG_EFFECT_LIBRARY)
        // 駒打ちによる利きの更新処理
        LongEffect::update_by_dropping_piece<Us>(*this, to, pc);
#endif
    }
    else
    {
        // -- 駒の移動

		Square from = m.from_sq();
        ASSERT_LV2(is_ok(from));

        // 移動させる駒
        Piece moved_pc = piece_on(from);
        ASSERT_LV2(moved_pc != NO_PIECE);

        // 移動先に駒の配置
        // もし成る指し手であるなら、成った後の駒を配置する。
        Piece moved_after_pc = moved_piece(m);

#if defined(USE_MATERIAL_VALUE)
        materialDiff = m.is_promote() ? Eval::ProDiffPieceValue[moved_pc] : 0;
#endif
        // 📌 ここから下はStockfishのdo_move()のコードの一部 📌

		// 駒を取るのか？
        if (captured)
        {
            // --- capture(駒の捕獲)

			// 取られた駒のあったマス        	
            Square capsq = to;

#if defined(LONG_EFFECT_LIBRARY)
            // 移動先で駒を捕獲するときの利きの更新
            LongEffect::update_by_capturing_piece<Us>(*this, from, to, moved_pc, moved_after_pc,
                                                      captured);
#endif

			PieceType pr = raw_type_of(captured);


            // 駒取りなら現在の手番側の駒が増える。
            put_hand_piece(Us, pr);



	        // Update board and piece lists
            // 捕獲される駒の除去
            remove_piece(to);
            remove_piece_for_partial_key(st, captured, to);

            // 捕獲された駒が盤上から消えるので局面のhash keyを更新する
            k ^= Zobrist::psq[captured][capsq];
#if !STOCKFISH
            h += Zobrist::hand[Us][pr];
#endif

#if defined(USE_MATERIAL_VALUE)
            // 評価関数で使う駒割りの値も更新
            materialDiff += Eval::CapturePieceValue[captured];
#endif

			// 捕獲した駒をStateInfoに保存しておく。(undo_moveのため)
            st->capturedPiece = captured;
        }
        else
        {
            // 駒を取らない指し手

            st->capturedPiece = NO_PIECE;

#if defined(LONG_EFFECT_LIBRARY)
            // 移動先で駒を捕獲しないときの利きの更新
            LongEffect::update_by_no_capturing_piece<Us>(*this, from, to, moved_pc, moved_after_pc);
#endif
        }

        // fromにあったmoved_pcがtoにmoved_after_pcとして移動した。

        k ^= Zobrist::psq[moved_pc][from] ^ Zobrist::psq[moved_after_pc][to];

        // 💪 これでdo_move()後のhash keyが確定したのでprefetchしておく。

        if constexpr (std::is_same_v<T, TranspositionTable>)
        {
            const auto key = k ^ h;
            prefetch(tt->get_cluster(key));
        }


        // 移動元の升からの駒の除去
        remove_piece(from);
        remove_piece_for_partial_key(st, moved_pc, from);

        // 移動先の升に駒を配置
        put_piece(moved_after_pc, to);
        put_piece_for_partial_key(st, moved_after_pc, to);


        // 王を移動させる手であるなら、kingSquareを更新しておく。
        // ⚠ これを更新しておかないとsquare<KING>()が使えなくなってしまう。
        //     王は駒打できないのでdropの指し手に含まれていることはないから
        //     dropのときにはkingSquareを更新する必要はない。

        if (type_of(moved_pc) == KING)
            kingSquare[Us] = to;

        // put_piece()などを用いたのでupdateする。
        // ROOK_DRAGONなどをこの直後で用いるのでここより後ろにやるわけにはいかない。
        if (needs_update_bitboards(moved_pc, moved_after_pc, st->capturedPiece))
            update_bitboards();

        // 王手している駒のbitboardを更新する。
        if (givesCheck)
        {
            // 高速化のために差分更新する時用

            const StateInfo* prevSt = previousSt;

            // 1) 直接王手であるかどうかは、移動によって王手になる駒別のBitboardを調べればわかる。
            st->checkersBB = prevSt->checkSquares[type_of(moved_after_pc)] & to;

            // 2) 開き王手になるのか
            const Square ksq = square<KING>(them);
            // stは着手後へ切り替わっているので、着手前のblockersForKingはprevStから読む。
            // 自駒の候補だけを調べるが、移動した駒はすでにpieces(Us)のfromから消えているため、
            // 着手前にその駒があったfromの升でマスクする。

            if (discovered(from, to, ksq, prevSt->blockersForKing[them] & from))
            {
                // fromと敵玉とは同じ筋にあり、かつfromから駒を移動させて空き王手になる。
                // つまりfromから上下を見ると、敵玉と、自分の開き王手をしている遠方駒(飛車 or 香)があるはずなのでこれを追加する。
                // 敵玉はpieces(Us)なので含まれないはずであり、結果として自分の開き王手している駒だけが足される。

                // rookEffect()を用いると、香での王手に対応するのが難しくなるので、
                // 利きの方向ごとに場合分けするほうが簡単

                //   玉
                //   □
                //   駒 ← 今回動かした駒のfrom
                //   □
                //   香
                // のようになっているとして、玉から見て駒のfromが(DIRECT_D)にあるということは、
                // 駒のfromの下に王手している駒があって、それによって開き王手になったということ。

                st->checkersBB |= directEffect(from, direct_of(ksq, from), pieces()) & pieces(Us);
            }

            // 差分更新したcheckersBBが正しく更新されているかをテストするためのassert
            ASSERT_LV3(st->checkersBB == attackers_to<Us>(square<KING>(them)));

            // 手番側は2手前のものからの継続。
            st->continuousCheck[Us] += 2;
        }
        else
        {

            st->checkersBB          = Bitboard(ZERO);
            st->continuousCheck[Us] = 0;
        }
    }
    // 非手番側のcontinuousCheckは、memcpy()によって前ノードから引き継がれる。

#if defined(USE_MATERIAL_VALUE)
    st->materialValue =
      (Value) (previousSt->materialValue + (Us == BLACK ? materialDiff : -materialDiff));
    //ASSERT_LV5(st->materialValue == Eval::material(*this));
#endif

    // 相手番に変更する。
    sideToMove = them;

    // 更新されたhash keyをStateInfoに書き戻す。
    st->board_key = k;
    st->hand_key  = h;

    st->hand = hand[them];
#if defined(NNUE_FT_SPARSE8) && defined(USE_AVX512) && defined(EVAL_SFNN) && !defined(NO_PREFETCH)
    // 次局面のキーが確定したので、王手情報・千日手の計算中に履歴を先読みする。
    if (history) {
        const auto pc = moved_piece(m);
        const auto to = m.to_sq();
        _mm_prefetch(reinterpret_cast<const char*>(&history->pawn_entry(*this)[pc][to]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&history->pawn_correction_entry(*this)), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&history->minor_piece_correction_entry(*this)), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&history->nonpawn_correction_entry<WHITE>(*this)), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&history->nonpawn_correction_entry<BLACK>(*this)), _MM_HINT_T0);
    }
#endif


#if STOCKFISH
    // Update king attacks used for fast check detection
    // 王手の高速な判定に使う玉周辺の利き情報を更新する。
    set_extra_bitboards();

    st->piecePlacement = pack_pieces(board);
#else
    // このタイミングで王手関係の情報を更新しておいてやる。
    set_extra_bitboards<false>();
#endif

    // Calculate the repetition info. It is the ply distance from the previous
    // occurrence of the same position, negative in the 3-fold case, or zero
    // if the position was not repeated.

    // Stockfishでは同一局面の前回からの手数を記録する。
    // 同一局面の2回目の出現では正、3回目以降では負、繰り返しがなければ0。
#if STOCKFISH
    st->repetition = 0;
    for (int i = 4; i <= st->repWindow; i += 2)
    {
        StateInfo* stp = &stateInfos[(stateIdx - i) & (MAX_HIST - 1)];
        if (stp->key == st->key && stp->piecePlacement == st->piecePlacement)
        {
            st->repetition = stp->repetition ? -i : i;
            break;
        }
    }
#else
    // 最も近い反復の距離と種類を着手時に記録する。
    st->repetition       = 0;
#if !ENABLE_QUICK_DRAW
    st->repetition_times = 0;
#endif
    st->repetition_type  = REPETITION_NONE;

    int end = std::min(MAX_REPETITION_PLY, st->repWindow);  // repWindowはnull moveと保持履歴で制限済み。設定上限を適用する。

    // ※　チェスは終局までの平均手数が100手程度らしいが、将棋AIの対局では平均手数は160手以上で
    // 　長い手数の対局では300手以上になることも珍しくはないので、初手まで千日手判定のために遡ると
    //   ここで非常に時間がかかり、R40程度弱くなってしまう。

    // 最低でも4手はないと同一局面に戻ってこない。
    if (end >= 4)
    {
        StateInfo* stp;
        for (int i = 4; i <= end; i += 2)
        {
            stp = previous_state(i);
            if (stp->board_key == st->board_key)
            {
                // 手駒が一致するなら同一局面である。(2手ずつ遡っているので手番は同じである)
                if (stp->hand == st->hand)
                {
                    // 同一局面が見つかった。

                    // 以下、Stockfishのコードは利用せず、将棋風に書き換えてある。

#if ENABLE_QUICK_DRAW
                    // 簡易判定は直近の一致区間だけで判定する。
                    st->repetition = i;
#else
                    // 繰り返し回数のカウント
                    st->repetition_times = stp->repetition_times + 1;

                    // (同一局面の)3回目までは正(4回目以降は負)の手数にする。
                    // ※　st->repetition_timesは、4回目の時点において、3になっている。
                    // これにより、
                    //  if (st->repetition && st->repetition < ply)
                    // のようなif式は必ず成立するようになる。(plyはrootからの手数とする)
                    //
                    st->repetition = st->repetition_times >= 3 ? -i : i;
#endif

                    // 自分が王手をしている連続王手の千日手なのか？
                    // 相手が王手をしている連続王手の千日手なのか？
                    st->repetition_type = (i <= st->continuousCheck[sideToMove])  ? REPETITION_LOSE
                                        : (i <= st->continuousCheck[~sideToMove]) ? REPETITION_WIN
                                                                                  : REPETITION_DRAW;

#if !ENABLE_QUICK_DRAW
                    // 途中が連続王手でない場合、4回目の同一局面で連続王手の千日手は成立せず、普通の千日手となる。
                    //
                    // よって、例えば、3..4回目までの間が連続王手であっても、前回(2..3回目までの間)がREPETITION_DRAW
                    // であれば、今回をREPETITION_DRAWとして扱わなければならない。
                    //
                    // これは、『将棋ガイドブック』P.14に以下のように書かれている。
                    //
                    // > 一局中同一局面の最初と4回目出現の局面の間の一方の指し手が王手の連続であった時、
                    // > 連続王手をしていた側にとって4回目の同一局面が出現した時

                    // 同様の理屈により、1..2回目が先手の連続王手で、2..3回目が後手の連続王手のような場合も、
                    // このまま4回目に達した場合、これは普通の千日手局面である。
                    // ゆえに、3回目以降の同一局面の出現において、
                    // 前回のrepetition_typeと今回のrepetition_typeが異なるならば、今回のrepetition_typeを
                    // 普通の千日手(REPETITION_DRAW)として扱わなければならない。

                    if (stp->repetition_times && st->repetition_type != stp->repetition_type)
                        st->repetition_type = REPETITION_DRAW;
#endif
                    break;
                }
                else
                {

                    // 盤上の駒は一致したが、手駒が一致しないケース。

                    // 優等局面か劣等局面であるか。(手番が相手番になっている場合はいま考えない)

                    if (hand_is_equal_or_superior(st->hand, stp->hand))
                    {
                        st->repetition_type = REPETITION_SUPERIOR;
                        st->repetition      = i;
                        // 劣等局面かつ千日手局面とかもありうるのだが、超レアケースなので考えないことにする。
                        break;
                    }

                    if (hand_is_equal_or_superior(stp->hand, st->hand))
                    {
                        st->repetition_type = REPETITION_INFERIOR;
                        st->repetition      = i;
                        break;
                    }

                    // 上記のどちらにも該当しない場合は、盤上の駒がたまたま一致しただけの局面。
                }
            }
        }
    }
#endif

#if defined(GPS_PACKED_EFFECT_STUDY) && defined(GPS_PACKED_EFFECT_VERIFY)
    if (gps_effect_valid()) gps_effect_board.verify(*this);
#endif
	ASSERT_LV5(pos_is_ok());
}

#if STOCKFISH
Key Position::prefetch_key(Move m) const {
    Square from     = m.from_sq();
    Square to       = m.to_sq();
    Piece  pc       = piece_on(from);
    Piece  captured = piece_on(to);
    Key    k        = st->key ^ Zobrist::side;

    k ^= Zobrist::psq[captured][to] ^ Zobrist::psq[pc][to] ^ Zobrist::psq[pc][from];

    if (captured || type_of(pc) == PAWN)
        return k;

    return adjust_key50<true>(k);
}
#else
// ある指し手を指した後のhash keyを返す。
HASH_KEY Position::key_after(Move m) const {

    Color Us = side_to_move();
    auto  k  = st->board_key ^ Zobrist::side;
    auto  h  = st->hand_key;

    // 移動先の升
    Square to = m.to_sq();
    ASSERT_LV2(is_ok(to));

    if (m.is_drop())
    {
        // --- 駒打ち
        PieceType pr = m.move_dropped_piece();
        ASSERT_LV2(PAWN <= pr && pr < PIECE_HAND_NB);

        Piece pc = make_piece(Us, pr);

        // Zobrist keyの更新
        k ^= Zobrist::psq[pc][to];
        h -= Zobrist::hand[Us][pr];
    }
    else
    {
        // -- 駒の移動
        Square from = m.from_sq();
        ASSERT_LV2(is_ok(from));

        // 移動させる駒
        Piece moved_pc = piece_on(from);
        ASSERT_LV2(moved_pc != NO_PIECE);

        // 移動先に駒の配置
        // もし成る指し手であるなら、成った後の駒を配置する。
        Piece moved_after_pc = m.is_promote() ? make_promoted_piece(moved_pc) : moved_pc;

        // 移動先の升にある駒
        Piece captured = piece_on(to);
        if (captured != NO_PIECE)
        {
            PieceType pr = raw_type_of(captured);

            // 捕獲された駒が盤上から消えるので局面のhash keyを更新する
            k ^= Zobrist::psq[captured][to];
            h += Zobrist::hand[Us][pr];
        }

        // fromにあったmoved_pcがtoにmoved_after_pcとして移動した。
        k ^= Zobrist::psq[moved_pc][from];
        k ^= Zobrist::psq[moved_after_pc][to];
    }

    return k ^ h;
}
#endif

#if !STOCKFISH
// 指し手で盤面を1手戻す。do_move()の逆変換。
template <Color Us>
void Position::undo_move_impl(Move m) {
#if defined(GPS_OSL_HASH_STUDY)
    gps_osl_hash_key_ = gps_osl_hash_key_.before(m, st->capturedPiece);
#endif
#if defined(GPS_PACKED_EFFECT_STUDY)
    if (gps_effect_valid()) {
        gps_effect_board.rewind(m, Us, st->capturedPiece, st->gps_moving_id, st->gps_captured_id,
                                st->gps_previous_effected_mask);
        gps_effect_board.effected_changed[BLACK] = st->gps_previous_effected_changed[BLACK];
        gps_effect_board.effected_changed[WHITE] = st->gps_previous_effected_changed[WHITE];
        std::memcpy(gps_effect_board.pin_or_open, st->gps_previous_pin_or_open, sizeof(st->gps_previous_pin_or_open));
        std::memcpy(gps_effect_board.king8_info, st->gps_previous_king8_info, sizeof(st->gps_previous_king8_info));
        std::memcpy(gps_effect_board.king_mobility, st->gps_previous_king_mobility, sizeof(st->gps_previous_king_mobility));
    }
#endif
    // Usは1手前の局面での手番(に呼び出し元でしてある)

    auto to = m.to_sq();
    ASSERT_LV2(is_ok(to));

    // --- 移動後の駒

    Piece moved_after_pc = moved_piece(m);


    // 移動前の駒
    // Piece moved_pc = is_promote(m) ? (moved_after_pc - PIECE_PROMOTE) : moved_after_pc;

    // ↑の処理、mの成りを表現するbitを直接、Pieceの成りを表現するbitに持ってきたほうが速い。
    static_assert((u32) MOVE_PROMOTE / (u32) PIECE_PROMOTE == 4096, "");
    // log(2)4096 == 12
    Piece moved_pc = Piece(moved_after_pc ^ ((m.to_u16() & MOVE_PROMOTE) >> 12));

    if (m.is_drop())
    {
        // --- 駒打ち

        // toの場所にある駒を手駒に戻す
        PieceType pt = raw_type_of(moved_after_pc);

		// 手駒が増える
        put_hand_piece(Us, pt);

        // toの場所から駒を消す
        remove_piece(to);

#if defined(LONG_EFFECT_LIBRARY)
        // 駒打ちのundoによる利きの復元
        LongEffect::rewind_by_dropping_piece<Us>(*this, to, moved_after_pc);
#endif
    }
    else
    {

        // --- 通常の指し手

        auto from = m.from_sq();
        ASSERT_LV2(is_ok(from));

        // toの場所から駒を消す
        remove_piece(to);

        // toの地点には捕獲された駒があるならその駒が盤面に戻り、手駒から減る。
        // 駒打ちの場合は捕獲された駒があるということはありえない。
        // (なので駒打ちの場合は、st->capturedTypeを設定していないから参照してはならない)
        if (st->capturedPiece != NO_PIECE)
        {
            Piece to_pc = st->capturedPiece;

            // 盤面のtoの地点に捕獲されていた駒を復元する
            put_piece(to_pc, to);
            put_piece(moved_pc, from);

            // 手駒から減らす
            remove_hand_piece(Us, raw_type_of(to_pc));

#if defined(LONG_EFFECT_LIBRARY)
            // 移動先で駒を捕獲するときの利きの更新
            LongEffect::rewind_by_capturing_piece<Us>(*this, from, to, moved_pc, moved_after_pc,
                                                      to_pc);
#endif
        }
        else
        {

            put_piece(moved_pc, from);


#if defined(LONG_EFFECT_LIBRARY)
            // 移動先で駒を捕獲しないときの利きの更新
            // このときに元あった玉の位置を用いるのでkingSquareはまだ更新してはならない。
            LongEffect::rewind_by_no_capturing_piece<Us>(*this, from, to, moved_pc, moved_after_pc);
#endif
        }

        if (type_of(moved_pc) == KING)
            kingSquare[Us] = from;
    }

    // put_piece()などを使ったのでbitboardを更新する。
    // kingSquareは自前で更新したのでupdate_kingSquare()を呼び出す必要はない。
    if (needs_update_bitboards(moved_pc, moved_after_pc, st->capturedPiece))
        update_bitboards();

    // --- 相手番に変更
    sideToMove = Us;  // Usは先後入れ替えて呼び出されているはず。

#if defined(GPS_PACKED_EFFECT_STUDY) && defined(GPS_PACKED_EFFECT_VERIFY)
    if (gps_effect_valid()) gps_effect_board.verify(*this);
#endif
    // --- StateInfoを巻き戻す
    pop_state();

    --gamePly;


    ASSERT_LV5(pos_is_ok());
}

// do_move()を先後分けたdo_move_impl<>()を呼び出す。
template <typename T>
void Position::do_move(Move m, bool givesCheck, const T* tt, const SharedHistories* history)
{
    if (sideToMove == BLACK)
        do_move_impl<BLACK, T>(m, givesCheck, tt, history
#if defined(EVAL_SFNN) || defined(EVAL_NNUE) || defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
                              , nullptr
#endif
                              );
    else
        do_move_impl<WHITE, T>(m, givesCheck, tt, history
#if defined(EVAL_SFNN) || defined(EVAL_NNUE) || defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
                              , nullptr
#endif
                              );
}

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
template <typename T>
void Position::do_move(Move m, bool givesCheck,
                       Eval::NNUE::Dirties& dirties, const T* tt,
                       const SharedHistories* history) {
    if (sideToMove == BLACK)
        do_move_impl<BLACK, T>(m, givesCheck, tt, history, &dirties.dirtyPiece);
    else
        do_move_impl<WHITE, T>(m, givesCheck, tt, history, &dirties.dirtyPiece);
}
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#if defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
template <typename T>
void Position::do_move(Move m, bool givesCheck, Eval::DirtyPiece& dirty,
                       const T* tt, const SharedHistories* history) {
    if (sideToMove == BLACK)
        do_move_impl<BLACK, T>(m, givesCheck, tt, history, &dirty);
    else
        do_move_impl<WHITE, T>(m, givesCheck, tt, history, &dirty);
}
#endif

#endif

// undo_move()を先後分けたundo_move_impl<>()を呼び出す。
// Unmakes a move. When it returns, the position should
// be restored to exactly the same state as before the move was made.
// 指し手を戻し、指す前とまったく同じ局面へ復元する。
void Position::undo_move(Move m) {
#if STOCKFISH

    assert(m.is_ok());

    sideToMove = ~sideToMove;

    Color  us   = sideToMove;
    Square from = m.from_sq();
    Square to   = m.to_sq();
    Piece  pc   = piece_on(to);

    assert(empty(from) || m.type_of() == CASTLING);
    assert(type_of(st->capturedPiece) != KING);

    if (m.type_of() == PROMOTION)
    {
        assert(relative_rank(us, to) == RANK_8);
        assert(type_of(pc) == m.promotion_type());
        assert(type_of(pc) >= KNIGHT && type_of(pc) <= QUEEN);

        pc = make_piece(us, PAWN);
        swap_piece(to, pc);
    }

    if (m.type_of() == CASTLING)
    {
        Square rfrom, rto;
        do_castling<false>(us, from, to, rfrom, rto);
    }
    else
    {
        move_piece(to, from);  // Put the piece back at the source square
        // 駒を移動元に戻す。

        if (st->capturedPiece)
        {
            Square capsq = to;

            if (m.type_of() == EN_PASSANT)
            {
                capsq -= pawn_push(us);

                assert(type_of(pc) == PAWN);
                assert(to == stateInfos[(stateIdx - 1) & (MAX_HIST - 1)].epSquare);
                assert(relative_rank(us, to) == RANK_6);
                assert(piece_on(capsq) == NO_PIECE);
                assert(st->capturedPiece == make_piece(~us, PAWN));
            }

            put_piece(st->capturedPiece, capsq);  // Restore the captured piece
            // 捕獲された駒を戻す。
        }
    }

    // Finally point our state pointer back to the previous state
    // 最後に状態ポインターを前の状態へ戻す。
    stateIdx = (stateIdx - 1) & (MAX_HIST - 1);
    st       = &stateInfos[stateIdx];
    --gamePly;

    assert(pos_is_ok());
#else
#if defined(USE_BOARD_EFFECT_PREV)
    board_effect_prev_valid = false;
#endif
	if (sideToMove == BLACK)
		undo_move_impl<WHITE>(m); // 1手前の手番が返らないとややこしいので入れ替えておく。
	else
		undo_move_impl<BLACK>(m);
#endif
}

#if STOCKFISH
// Helper used to do/undo a castling move. This is a bit
// tricky in Chess960 where from/to squares can overlap.
// キャスリングの着手・undo用ヘルパー。Chess960では移動元と移動先が重なり得る。
template<bool Do>
void Position::do_castling(Color                              us,
                           Square                             from,
                           Square&                            to,
                           Square&                            rfrom,
                           Square&                            rto,
                           DirtyThreats* const                dts,
                           [[maybe_unused]] DirtyPiece* const dp) {

    bool kingSide = to > from;
    rfrom         = to;  // Castling is encoded as "king captures friendly rook"
    // キャスリングはキングが自分のルークを取る指し手として表現する。
    rto           = relative_square(us, kingSide ? SQ_F1 : SQ_D1);
    to            = relative_square(us, kingSide ? SQ_G1 : SQ_C1);

    assert(!Do || dp);

    if constexpr (Do)
    {
        dp->to        = to;
        dp->remove_pc = dp->add_pc = make_piece(us, ROOK);
        dp->remove_sq              = rfrom;
        dp->add_sq                 = rto;
    }

    // Remove both pieces first since squares could overlap in Chess960
    // Chess960では升が重なる場合があるため、先に両方の駒を取り除く。
    remove_piece(Do ? from : to, dts);
    remove_piece(Do ? rfrom : rto, dts);
    put_piece(make_piece(us, KING), Do ? to : from, dts);
    put_piece(make_piece(us, ROOK), Do ? rto : rfrom, dts);
}
#endif

// Used to do a "null move": it flips
// the side to move without executing any move on the board.
// null move用。盤上の駒を動かさずに手番を反転する。
template <typename T>
void Position::do_null_move(const T& tt) {

	ASSERT_LV3(!checkers());


    StateInfo* previousSt = st;
#if STOCKFISH
    stateIdx              = (stateIdx + 1) & (MAX_HIST - 1);
    st                    = &stateInfos[stateIdx];
    // Remaining fields are recomputed, invalidated or overwritten below.
    // 残りのフィールドは、後で再計算、無効化、または上書きする。
    std::memcpy(st, previousSt, offsetof(StateInfo, blockersForKing));
    st->piecePlacement = previousSt->piecePlacement;
#else
    st = push_state();
    // 利きキャッシュは手番に依存し、下のset_extra_bitboards()で無効化する。
    std::memcpy(static_cast<void*>(st), previousSt, offsetof(StateInfo, threats));
#endif

#if STOCKFISH
	if (st->epSquare != SQ_NONE)
    {
        st->key ^= Zobrist::enpassant[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    st->key ^= Zobrist::side;

	st->repWindow = 0;

    st->capturedPiece = NO_PIECE;

    sideToMove = ~sideToMove;

    set_extra_bitboards();

    st->repetition = 0;

    assert(pos_is_ok());

#else


	// このタイミングでアドレスが確定するのでprefetchしたほうが良い。(かも)
    // →　将棋では評価関数の計算時のメモリ帯域がボトルネックになって、ここでprefetchしても
    // 　prefetchのスケジューラーが処理しきれない可能性が…。
    // CPUによっては有効なので一応やっておく。

    // null move後の手番とキーを更新してから、そのキーでTTを先読みする。
    sideToMove = ~sideToMove;

    st->board_key ^= Zobrist::side;
#if defined(GPS_OSL_HASH_STUDY)
    gps_osl_hash_key_ = gps_osl_hash_key_.after(Move::null(), NO_PIECE);
#endif

#if defined(USE_BOARD_EFFECT_PREV)
    board_effect_prev_valid = false;
#endif

	// 🌈 やねうら王では、TTを引数に取らないこともできるように
	//     template引数で実装している。
	if constexpr (std::is_same_v<T, TranspositionTable>)
    {
        const auto key = st->key();
        prefetch(tt.get_cluster(key));
    }

	st->repWindow = 0;

    st->capturedPiece = NO_PIECE;

	// 手番が変わるので手番側の手駒情報であるst->handの更新が必要。
    st->hand = hand[sideToMove];

	// 現局面には王手はかかっていないので、直前には王手はされていない、
	// すなわちこの関数が呼び出された時の非手番側(いまのsideToMove)である
    //   st->continuousCheck[sideToMove] == 0
    // が言える。連続王手の千日手の誤判定を防ぐためにこの関数が呼び出された時の手番側(~sideToMove)も
    // 0にリセットする必要がある。

	ASSERT_LV3(st->continuousCheck[sideToMove] == 0);
    st->continuousCheck[~sideToMove] = 0;

	set_extra_bitboards<true>();

	st->repetition      = 0;
	st->repetition_type = REPETITION_NONE;
#if !ENABLE_QUICK_DRAW
	// 🌈 やねうら王では繰り返し回数のカウントがある。
	st->repetition_times = 0;
#endif

	ASSERT_LV5(pos_is_ok());
#endif
}

void Position::do_null_move() {
    // Tの型としてTranspositionTable以外を渡すと
    // 最適化によって消えるはず。
    do_null_move<int>(0);
}

// Must be used to undo a "null move"
// null moveを戻すときに使用する。
void Position::undo_null_move() {

    ASSERT_LV3(!checkers());
#if defined(GPS_OSL_HASH_STUDY)
    gps_osl_hash_key_ = gps_osl_hash_key_.before(Move::null(), NO_PIECE);
#endif

#if STOCKFISH
    stateIdx = (stateIdx - 1) & (MAX_HIST - 1);
    st       = &stateInfos[stateIdx];
#else
#if defined(USE_BOARD_EFFECT_PREV)
    board_effect_prev_valid = false;
#endif
    pop_state();
#endif
    sideToMove = ~sideToMove;
}



// Tests if the SEE (Static Exchange Evaluation)
// value of the move is greater or equal to the given threshold. We'll use an
// algorithm similar to alpha-beta pruning with a null window.


// Position::see_ge()は指し手のSEE(静的交換評価)の値が、与えられたthreshold(しきい値)以上であるかをテストする。
// null windowの時のalpha-beta法に似たアルゴリズムを用いる。
//
// ※　SEEの解説についてはググれ。
//
// ある升での駒の取り合いの結果、どれくらい駒得/駒損するかを評価する。
// 最初に引数として、指し手mが与えられる。この指し手に対して、同金のように取り返され、さらに同歩成のように
// (価値の低い駒を優先して用いて)取り返していき、最終的な結果(評価値のうちの駒割りの部分の増減)を返すのが本来のSEE。
//
// ただし、途中の手順では、同金とした場合と同金としない場合とで、(そのプレイヤーは自分が)得なほうを選択できるものとする。
//
// ※　KINGを敵の利きに移動させる手は非合法手なので、ここで与えられる指し手にはそのような指し手は含まないものとする。
// また、SEEの地点(to)の駒をKINGで取る手は含まれるが、そのKINGを取られることは考慮しなければならない。
// 最後になった駒による成りの上昇値は考えない。
//
// このseeの最終的な値が、しきい値threshold以上になるかどうかを判定するのがsee_ge()である。
// こういう設計にすることで早期にthresholdを超えないことが確定した時点でreturn出来る。

SYSV_ABI bool Position::see_ge(Move m, int threshold) const
{
	ASSERT_LV3(m.is_ok());

#if STOCKFISH
    // Only deal with normal moves, assume others pass a simple SEE
    // 通常手だけを扱い、それ以外は単純なSEEを通過したものとみなす。
    if (m.type_of() != NORMAL)
        return VALUE_ZERO >= threshold;
#else
	bool drop = m.is_drop();
#endif

	// 以下、Stockfishの挙動をなるべく忠実に再現する。

#if STOCKFISH
    Square from = m.from_sq(), to = m.to_sq();

    assert(piece_on(from) != NO_PIECE);
#else
	// 駒の移動元と移動先。駒打ちの場合、移動元はSQ_NBとする。
	// dropのときにはSQ_NBにしておくことで、pieces() ^ fromを無効化するhack
	// ※　piece_on(SQ_NB)で NO_PIECE が返ることは保証されている。
	Square from = drop ? SQ_NB : m.from_sq();
	Square to   = m.to_sq();
#endif

	/*
		📓
			将棋だと、駒打ちで、SEE > 0になることはないので(打った駒を取られてマイナスになることはあっても)
			threshold > 0なら、即座に falseが返せる。

			if (drop && threshold > 0)
				return false;

			しかし、この判定、以下の条件式が含むから、入れる必要がない。
	*/

	// toの地点にある駒の価値がthreshold以上ではない。
	// この場合、取り返されなかったとしても、条件を満たすことはないので即座にfalseを返せる。

    int swap = PieceValue[piece_on(to)] - threshold;
	if (swap < 0)
        return false;

	// この時点で、
	//   PieceValue[piece_on(to)] - 最初に動かす駒の価値 >= threshold
	// なら、取り返されたところですでにしきい値以上になることは確定しているのでtrueが返せる。

#if STOCKFISH
	swap = PieceValue[piece_on(from)] - swap;
#else
	// →　駒打ちの時は、移動元にその駒がないので、これを復元してやる必要がある。
	PieceType from_pt = drop ? m.move_dropped_piece() : type_of(piece_on(from));
    swap = PieceValue[from_pt] - swap;
#endif

	if (swap <= 0)
        return true;

#if STOCKFISH
	assert(color_of(piece_on(from)) == sideToMove);
#else
	ASSERT_LV3(drop || color_of(piece_on(from)) == sideToMove);
#endif

    Bitboard occupied  = pieces() ^ from ^ to;  // xoring to is important for pinned piece logic
                                                 // toのビットを反転することはピン判定に必要。
    Color    stm       = sideToMove;
    Bitboard attackers = attackers_to(to, occupied);
    Bitboard stmAttackers, bb;
    int      res = 1;

    while (true)
    {
        stm = ~stm;
        attackers &= occupied;

        // If stm has no more attackers then give up: stm loses
        // 手番側がtoに利く駒が尽きたなら、お手上げ。(see_geの判定は)手番側の負け。
        if (!(stmAttackers = attackers & pieces(stm)))
            break;

        // Don't allow pinned pieces to attack as long as there are
        // pinners on their original square.
        // 元のマスにピンしている駒がある限り、ピンされている駒が攻撃することを許可しない。
        if (pinners(~stm) & occupied)
        {
            stmAttackers &= ~blockers_for_king(stm);

            if (!stmAttackers)
                break;
        }

        res ^= 1;

        // Locate and remove the next least valuable attacker, and add to
        // the bitboard 'attackers' any X-ray attackers behind it.
        // 次に価値の低い攻撃駒を特定して取り除き、その背後にいるX線攻撃駒を
        // ビットボード 'attackers' に追加する。

        // 歩で取れるなら、まず歩で取る。
        if ((bb = stmAttackers & pieces(PAWN)))
        {
            // この時点で、歩で取れることは確定した。

            // この時点でPawnValue以上に得しているなら、この歩を取り返されたところで、手抜いてthresholdを下回らないので、returnできる。
            if ((swap = PawnValue - swap) < res)
                break;

#if STOCKFISH
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb(BISHOP, to, occupied) & pieces(BISHOP, QUEEN);
            // →　チェスではPAWNで取る時、PAWNが斜めに移動するので、toの斜め(X-ray)にある駒を
            //    attackersとして追加する必要があるが、将棋の場合は、歩の背後にいる香・飛車を追加する必要がある。
#endif
        }

#if !STOCKFISH
        // 香を試す(将棋only)
        else if ((bb = stmAttackers & pieces(LANCE)))
        {
            if ((swap = LanceValue - swap) < res)
                break;
        }
#endif
        else if ((bb = stmAttackers & pieces(KNIGHT)))
        {
            if ((swap = KnightValue - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);

#if !STOCKFISH
            // 桂で取ったところでその背後にある駒がattackersに追加されることはないので、何も追加する必要はなく、
            // ループ先頭のwhileに戻る。
            continue;
#endif
        }

#if !STOCKFISH
        // 銀を試す(将棋only)
        else if ((bb = stmAttackers & pieces(SILVER)))
        {
            if ((swap = SilverValue - swap) < res)
                break;
        }
        // 金を試す(将棋only)
        else if ((bb = stmAttackers & pieces(GOLDS)))
        {
            // ここ、今回捕獲する金相当の駒の価値にすべきかも知れないが、
            // この時点ではまだ今回動かす駒の移動元が得られていないので、その処理書きにくい。
            if ((swap = GoldValue - swap) < res)
                break;
        }
#endif

        else if ((bb = stmAttackers & pieces(BISHOP)))
        {
            if ((swap = BishopValue - swap) < res)
                break;
#if STOCKFISH
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb(BISHOP, to, occupied) & pieces(BISHOP, QUEEN);
#endif
        }

        else if ((bb = stmAttackers & pieces(ROOK)))
        {
            if ((swap = RookValue - swap) < res)
                break;
#if STOCKFISH
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb(ROOK, to, occupied) & pieces(ROOK, QUEEN);
#endif
        }

#if !STOCKFISH
        // 馬を試す(将棋only)
        else if ((bb = stmAttackers & pieces(HORSE)))
        {
            if ((swap = Eval::HorseValue - swap) < res)
                break;
        }

        // 竜を試す(将棋only)
        else if ((bb = stmAttackers & pieces(DRAGON)))
        {
            if ((swap = Eval::DragonValue - swap) < res)
                break;
        }
#endif

#if STOCKFISH
        else if ((bb = stmAttackers & pieces(QUEEN)))
        {
            swap = QueenValue - swap;
            //  implies that the previous recapture was done by a higher rated piece than a Queen (King is excluded)
            // Queenより価値の高い駒による直前の取り返しを意味する（Kingは除く）。
            assert(swap >= res);
            occupied ^= least_significant_square_bb(bb);

            const auto [bishopAttacks, rookAttacks] = both_attacks_bb(to, occupied);
            attackers |=
              (bishopAttacks & pieces(BISHOP, QUEEN)) | (rookAttacks & pieces(ROOK, QUEEN));
        }
#endif
        else  // KING
              // If we "capture" with the king but the opponent still has attackers,
              // reverse the result.
              // 玉で取る場合、相手にまだ利きがあれば結果を反転する。
            return (attackers & ~pieces(stm)) ? res ^ 1 : res;

#if !STOCKFISH
        /*
			occupied ^= least_significant_square_bb(bb);
			attackers |= attacks_bb(BISHOP, to, occupied) & pieces(BISHOP, QUEEN);

			みたいなのに相当する処理。将棋では、この部分、もう少し最適化できる。
		*/

        // 今回移動させてtoの駒を取るための駒の移動元の升
        Square sq = bb.pop_lsb();
        // bbにあった駒を取り除く
        occupied ^= sq;

        // sqにあった駒が消えるので、toから見てsqの延長線上にある駒を追加する。

        auto dirs = directions_of(to, sq);

        // 桂以外の移動なので8方向であるはず。
        ASSERT_LV3(dirs);

        // clang-format off

		switch(pop_directions(dirs))
		{
		// 斜め方向なら斜め方向の升をスキャンしてその上にある角・馬を足す
		case DIRECT_RU: attackers |= rayEffect<DIRECT_RU>(to, occupied) & pieces(BISHOP_HORSE); break;
		case DIRECT_LD: attackers |= rayEffect<DIRECT_LD>(to, occupied) & pieces(BISHOP_HORSE); break;
		case DIRECT_RD: attackers |= rayEffect<DIRECT_RD>(to, occupied) & pieces(BISHOP_HORSE); break;
		case DIRECT_LU: attackers |= rayEffect<DIRECT_LU>(to, occupied) & pieces(BISHOP_HORSE); break;

		// (toに対してsqが)上方向。背後の駒によってtoの地点に利くのは、後手の香 + 先後の飛車
		case DIRECT_U : attackers |= rayEffect<DIRECT_U >(to, occupied) & (pieces(ROOK_DRAGON) | pieces(WHITE, LANCE)); break;

		// (toに対してsqが)下方向。背後の駒によってtoの地点に利くのは、先手の香 + 先後の飛車
		case DIRECT_D : attackers |= rayEffect<DIRECT_D >(to, occupied) & (pieces(ROOK_DRAGON) | pieces(BLACK, LANCE)); break;

		// 左右方向に移動した時の背後の駒によってtoの地点に利くのは、飛車・龍。
		case DIRECT_L : attackers |= rayEffect<DIRECT_L >(to, occupied) & pieces(ROOK_DRAGON); break;
		case DIRECT_R : attackers |= rayEffect<DIRECT_R >(to, occupied) & pieces(ROOK_DRAGON); break;

		default: ASSERT_LV3(false); sf_unreachable(); break;
		}

        // clang-format on

        // SEEって、最後、toの地点で成れるなら、その成ることによる価値上昇分も考慮すべきだと思うのだが、
        // そうすると早期枝刈りができないことになるので、とりあえず、このままでいいや。
#endif
	}

    return bool(res);
}


// ----------------------------------
//      千日手判定
// ----------------------------------

#if STOCKFISH
// Tests whether the position is drawn by 50-move rule
// or by repetition. It does not detect stalemates.
// 50手ルールまたは局面の繰り返しによる引き分けを判定する。ステイルメイトは判定しない。
bool Position::is_draw(int ply) const {

    if (st->rule50 > 99 && (!checkers() || MoveList<ALL>(*this).size()))
        return true;

    return is_repetition(ply);
}
#endif

#if STOCKFISH
// Return a draw score if a position repeats once earlier but strictly
// after the root, or repeats twice before or at the root.
// ルートより後で一度繰り返された場合、またはルート以前に二度繰り返された場合に引き分けとする。
bool Position::is_repetition(int ply) const { return st->repetition && st->repetition < ply; }
#else
// 連続王手の千日手等で引き分けかどうかを返す
RepetitionState Position::is_repetition(int ply) const
{
#if ENABLE_QUICK_DRAW
    return st->repetition_type;
#else
    // 正の距離は前回がルートより後の場合だけ採用し、4回目以降の負の距離は常に採用する。
    return st->repetition && st->repetition < ply ? st->repetition_type : REPETITION_NONE;
#endif
}
#endif

#if STOCKFISH
// Tests whether there has been at least one repetition
// of positions since the last capture or pawn move.
// 最後の捕獲またはポーンの移動以降に、局面の繰り返しがあったか調べる。
bool Position::has_repeated() const {
    for (int i = 0; i <= st->repWindow - 4; ++i)
        if (stateInfos[(stateIdx - i) & (MAX_HIST - 1)].repetition)
            return true;
    return false;
}
#elif !ENABLE_QUICK_DRAW
// Tests whether there has been at least one repetition within the retained history.
// 保持履歴の範囲で、計算済みの繰り返し情報を調べる。
// 遡る範囲はMAX_REPETITION_PLY・最後のnull moveからの手数・保持履歴長で制限する。
bool Position::has_repeated() const {

    StateInfo* stc = st;
    int        end = std::min(MAX_REPETITION_PLY, st->repWindow);
    usize distance = 0;
    while (end-- >= 4)
    {
        if (stc->repetition)
            return true;

        stc = previous_state(++distance);
    }
    return false;
}
#endif

#if !STOCKFISH
// is_repetition()の、千日手が見つかった時に、現局面から何手遡ったかを返すバージョン。
// found_plyにその値が返ってくる。
RepetitionState Position::is_repetition(int ply, int& found_ply) const
{
#if ENABLE_QUICK_DRAW
    // 距離を要求する呼び出しでは、簡易判定も指定された手数までに限定する。
    found_ply = 0;
    if (st->repetition > ply)
        return REPETITION_NONE;
#endif
    const auto result = is_repetition(ply);
    if (result != REPETITION_NONE)
        found_ply = std::abs(st->repetition);
    return result;
}
#endif

// ----------------------------------
//      入玉判定
// ----------------------------------

void Position::set_ekr(EnteringKingRule ekr) {
    this->ekr = ekr;
    update_entering_point();
}

// 現在の盤面から、入玉に必要な駒点を計算し、enteringKingPointに設定する。
void Position::update_entering_point() {

	int points[COLOR_NB];

	switch (ekr)
	{
	case EKR_24_POINT:   // 24点法(31点以上で宣言勝ち)
	case EKR_24_POINT_H: // 24点法 , 駒落ち対応
		points[BLACK] = points[WHITE] = 31;
		break;

	case EKR_27_POINT:   // 27点法 == CSAルール
	case EKR_27_POINT_H: // 27点法 , 駒落ち対応
		points[BLACK] = 28;
		points[WHITE] = 27;
		break;

    case EKR_NULL :
		// set_ekr()を呼び出すのを忘れている。
        sync_cout << "ekr == EKR_NULL in update_entering_point()" << sync_endl;
        Tools::exit();
        return;

	default:
		// それ以外では入玉の駒点を用いないので無視できる。
		return;
	}

	// --- 盤上の駒を数える。大駒5点、小駒1点とする。これは、Bitboardを用いると速い。

	// 盤上のすべての駒の枚数
	auto p1 = pieces().popcount();

	// 盤上の大駒の枚数
	auto p2 = pieces(BISHOP_HORSE,ROOK_DRAGON).popcount();

	// 盤上の駒点
	// 大駒の枚数の4倍を加算すれば、小駒を1点、大駒を5点とみなして計算したことになる。
	auto p = p1 + p2 * 4;

	// 手駒の駒点
	for (auto c : COLOR )
	{
		auto h = hand[c];
		p += hand_count(h, PAWN) + hand_count(h, LANCE) + hand_count(h, KNIGHT) + hand_count(h, SILVER) + hand_count(h, GOLD)
			+ hand_count(h, BISHOP) * 5 + hand_count(h, ROOK) * 5;
	}
	// すべての駒があるなら、p == 56になるはず。
	// (先手、小駒9*2段(=18枚*1点=18点) + 大駒2枚(=2枚*5点=10点) = 28点。後手も同様で、全体ではこの倍 = 56点)
        if (p != 56 && (ekr == EKR_24_POINT_H || ekr == EKR_27_POINT_H))
	{
		// 56から足りない分だけ後手が駒落ちにしていると考えられる。
		// 駒落ち対応入玉ルールであるなら、この分を引き算して考える。

		// 駒落ちにおいては上手(うわて)が先手だと考えるなら、
		// BLACKとWHITEの駒点を入れ替える必要がある。
		// std::swap(points[BLACK], points[WHITE]);
		// →　AobaZeroでは駒落ちの場合、上手は後手とみなすらしい。やねうら王もこれに倣う。
		// cf. やねうら王がAobaZeroに駒落ちで負けまくっている件について : https://yaneuraou.yaneu.com/2021/09/14/yaneuraou-is-losing-too-much-to-aobazero/

		// 56 - p だけ駒落ち。マイナスになることはない(上の計算法だと裸玉でも1点あるので..)
		points[WHITE] -= 56 - p;
	}

	enteringKingPoint[BLACK] = points[BLACK];
	enteringKingPoint[WHITE] = points[WHITE];
}

Move Position::DeclarationWin() const
{
    switch (ekr)
	{
		// 入玉ルールなし
	case EKR_NONE: return Move::none();

		// 点数制の入玉宣言勝ちの条件を調べる。27点法はCSAルールに基づく。
		// 条件を満たす場合はMove::win()、満たさない場合はMove::none()を返す。
		// cf.http://www.computer-shogi.org/protocol/tcp_ip_1on1_11.html
	case EKR_24_POINT: // 24点法(31点以上で宣言勝ち)
	case EKR_27_POINT: // 27点法 == CSAルール
	case EKR_24_POINT_H: // 24点法 , 駒落ち対応
	case EKR_27_POINT_H: // 27点法 , 駒落ち対応
	{
		/*
		「入玉宣言勝ち」の条件(第13回選手権で使用のもの):

		次の条件が成立する場合、勝ちを宣言できる(以下「入玉宣言勝ち」と云う)。
		条件:
		(a) 宣言側の手番である。
		(b) 宣言側の玉が敵陣三段目以内に入っている。
		(c) 宣言側が(大駒5点小駒1点の計算で)
		・先手の場合28点以上の持点がある。
		・後手の場合27点以上の持点がある。
		・点数の対象となるのは、宣言側の持駒と敵陣三段目
		以内に存在する玉を除く宣言側の駒のみである。
		(d) 宣言側の敵陣三段目以内の駒は、玉を除いて10枚以上存在する。
		(e) 宣言側の玉に王手がかかっていない。
		(詰めろや必死であることは関係ない)
		(f) 宣言側の持ち時間が残っている。(切れ負けの場合)
		以上1つでも条件を満たしていない場合、宣言した方が負けとなる。
		(注) このルールは、日本将棋連盟がアマチュアの公式戦で使用しているものである。

		以上の宣言は、コンピュータが行い、画面上に明示する。
		*/
		// (a)宣言側の手番である。
		// →　手番側でこの関数を呼び出して判定するのでそうだろう。

		Color us = sideToMove;

		// 敵陣
		Bitboard ef = enemy_field(us);

		// (b)宣言側の玉が敵陣三段目以内に入っている。
		if (!(ef & square<KING>(us)))
			return Move::none();

		// (e)宣言側の玉に王手がかかっていない。
		if (checkers())
			return Move::none();


		// (d)宣言側の敵陣三段目以内の駒は、玉を除いて10枚以上存在する。
		int p1 = (pieces(us) & ef).popcount();
		// p1には玉も含まれているから11枚以上ないといけない
		if (p1 < 11)
			return Move::none();

		// 敵陣にいる大駒の数
		int p2 = ((pieces(us, BISHOP_HORSE, ROOK_DRAGON)) & ef).popcount();

		// 小駒1点、大駒5点、玉除く
		// ＝　敵陣の自駒 + 敵陣の自駒の大駒×4 - 玉

		// (c)
		// ・先手の場合28点以上の持点がある。
		// ・後手の場合27点以上の持点がある。
		Hand h = hand[us];
		int score = p1 + p2 * 4 - 1
			+ hand_count(h, PAWN) + hand_count(h, LANCE) + hand_count(h, KNIGHT) + hand_count(h, SILVER)
			+ hand_count(h, GOLD) + (hand_count(h, BISHOP) + hand_count(h, ROOK)) * 5;

		// ルールや駒落ちに応じた宣言勝ちの閾値を参照する。

		if (score < enteringKingPoint[us])
			return Move::none();

		// 評価関数でそのまま使いたいので駒点を返しておくのもアリか…。
		return Move::win();
	}

	// トライルールの条件を満たしているか。
	case EKR_TRY_RULE:
	{
		Color us = sideToMove;
		Square king_try_sq = (us == BLACK ? SQ_51 : SQ_59);
		Square king_sq = square<KING>(us);

		// 1) 初期陣形で敵玉がいた場所に自玉が移動できるか。
		if (!(kingEffect(king_sq) & king_try_sq))
			return Move::none();

		// 2) トライする升に自駒がないか。
		if (pieces(us) & king_try_sq)
			return Move::none();

		// 3) トライする升に移動させたときに相手に取られないか。
		if (effected_to(~us, king_try_sq, king_sq))
			return Move::none();

		// 王の移動の指し手により勝ちが確定する
		return make_move(king_sq, king_try_sq, us,KING);
	}

	default:
		ASSERT_LV3(false);
		sf_unreachable();
		return Move::none();
	}
}


// Flips position with the white and black sides reversed. This
// is only useful for debugging e.g. for finding evaluation symmetry bugs.
// 白と黒の立場を反転させて局面を反転させる。
// 評価関数の対称性バグを見つけるなど、デバッグの目的でのみ有用。

// 将棋では盤面を180°回転し、駒の先後・手駒・手番を入れ替える。

std::optional<PositionSetError> Position::flip() {

#if STOCKFISH
    string            f, token;
    std::stringstream ss(fen());

    for (Rank r = RANK_8;; --r)  // Piece placement
    // 駒の配置を段ごとに逆順にする。
    {
        std::getline(ss, token, r > RANK_1 ? '/' : ' ');
        f.insert(0, token + (f.empty() ? " " : "/"));

        if (r == RANK_1)
            break;
    }

    ss >> token;                        // Active color
    f += (token == "w" ? "B " : "W ");  // Will be lowercased later
    // 手番を反転する。後で小文字に変換する。

    ss >> token;  // Castling availability
    // キャスリング権。
    f += token + " ";

    std::transform(f.begin(), f.end(), f.begin(),
                   [](unsigned char c) { return char(islower(c) ? toupper(c) : tolower(c)); });

    ss >> token;  // En passant square
    // アンパッサンの升。
    f += (token == "-" ? token : token.replace(1, 1, token[1] == '3' ? "6" : "3"));

    std::getline(ss, token);  // Half and full moves
    // ハーフムーブ数とフルムーブ数。
    f += token;

    return set(f, is_chess960());

#else

    return set(flipped_sfen());

#endif
}



#if STOCKFISH
bool Position::material_key_is_ok() const { return compute_material_key() == st->materialKey; }
#endif

// ----------------------------------
//      内部情報の正当性のテスト
// ----------------------------------

// Performs some consistency checks for the position object
// and raise an assert if something wrong is detected.
// This is meant to be helpful when debugging.

// この処理は、局面オブジェクトに対していくつかの整合性チェックを行い、
// 何かおかしい箇所が検出された場合にassertを発生させます。
// これはデバッグ時に役立つことを意図しています。

#if STOCKFISH
bool Position::pos_is_ok() const {

    if ((sideToMove != WHITE && sideToMove != BLACK) || piece_on(square<KING>(WHITE)) != W_KING
        || piece_on(square<KING>(BLACK)) != B_KING
        || (ep_square() != SQ_NONE && relative_rank(sideToMove, ep_square()) != RANK_6))
        assert(0 && "pos_is_ok: Default");

    if (count<KING>(WHITE) != 1 || count<KING>(BLACK) != 1
        || attackers_to(square<KING>(~sideToMove)) & pieces(sideToMove))
        assert(0 && "pos_is_ok: Kings");

    if ((pieces(PAWN) & (Rank1BB | Rank8BB)) || count<PAWN>(WHITE) > 8 || count<PAWN>(BLACK) > 8)
        assert(0 && "pos_is_ok: Pawns");


    if (ep_square() != SQ_NONE)
    {
        Square ksq = square<KING>(sideToMove);

        Bitboard captured = (ep_square() + pawn_push(~sideToMove)) & pieces(~sideToMove, PAWN);
        Bitboard pawns    = attacks_bb(PAWN, ep_square(), ~sideToMove) & pieces(sideToMove, PAWN);
        Bitboard potentialCheckers = pieces(~sideToMove) ^ captured;

        if (!captured || !pawns
            || ((attackers_to(ksq, pieces() ^ captured ^ ep_square() ^ lsb(pawns))
                 & potentialCheckers)
                && (attackers_to(ksq, pieces() ^ captured ^ ep_square() ^ msb(pawns))
                    & potentialCheckers)))
            assert(0 && "pos_is_ok: En passant square");
    }

    if ((pieces(WHITE) & pieces(BLACK)) || (pieces(WHITE) | pieces(BLACK)) != pieces()
        || popcount(pieces(WHITE)) > 16 || popcount(pieces(BLACK)) > 16)
        assert(0 && "pos_is_ok: Bitboards");

    for (PieceType p1 = PAWN; p1 <= KING; ++p1)
        for (PieceType p2 = PieceType(p1 + 1); p2 <= KING; ++p2)
            if (pieces(p1) & pieces(p2))
                assert(0 && "pos_is_ok: Bitboards");

    for (Piece pc : Pieces)
        if (pieceCount[pc] != popcount(pieces(color_of(pc), type_of(pc)))
            || pieceCount[pc] != std::count(board.begin(), board.end(), pc))
            assert(0 && "pos_is_ok: Pieces");

    for (Color c : {WHITE, BLACK})
        for (CastlingRights cr : {c & KING_SIDE, c & QUEEN_SIDE})
        {
            if (!can_castle(cr))
                continue;

            if (piece_on(castling_rook_square(cr)) != make_piece(c, ROOK)
                || castlingRightsMask[castlingRookSquare[cr]] != cr
                || (castlingRightsMask[square<KING>(c)] & cr) != cr)
                assert(0 && "pos_is_ok: Castling");
        }

    assert(material_key_is_ok() && "pos_is_ok: materialKey");

    return true;
}
#else
bool Position::pos_is_ok() const
{
	// Bitboardの完全なテストには時間がかかるので、あまりややこしいテストは現実的ではない。

#if ASSERT_LV >= 5
	// 1) 盤上の駒と手駒を合わせて平手の全駒数があるか。
	// ASSERT_LV >= 5でのみ検査する。駒落ち局面ではこの検査は通らない。

	// それぞれの駒のあるべき枚数
	const int ptc0[KING] = { 2/*玉*/,18/*歩*/,4/*香*/,4/*桂*/,4/*銀*/,2/*角*/,2/*飛*/,4/*金*/ };
	// カウント用の変数
	int ptc[PIECE_WHITE] = { 0 };

	int count = 0;
	for (auto sq : SQ)
	{
		Piece pc = piece_on(sq);
		if (pc != NO_PIECE)
		{
			++count;
			++ptc[raw_type_of(pc)];
		}
	}
	for (auto c : COLOR)
		for (PieceType pr = PIECE_HAND_ZERO; pr < PIECE_HAND_NB; ++pr)
		{
			int ct = hand_count(hand[c], pr);
			count += ct;
			ptc[pr] += ct;
		}

	if (count != PIECE_NUMBER_NB)
		return false;

	// 2) それぞれの駒の枚数は合っているか
	for (PieceType pt = NO_PIECE_TYPE; pt < KING; ++pt)
		if (ptc[pt] != ptc0[pt])
			return false;


#endif
	// 3) st->handは手番側の駒でなければならない。
	if (st->hand != hand[sideToMove])
		return false;

	// 4) 王手している駒
	if (st->checkersBB != attackers_to(~sideToMove, square<KING>(sideToMove)))
		return false;

	// 5) 相手玉が取れるということはないか
	if (effected_to(sideToMove, square<KING>(~sideToMove)))
		return false;

	// 6) occupied bitboardは合っているか
	if ((pieces() != (pieces(BLACK) | pieces(WHITE))) || (pieces(BLACK) & pieces(WHITE)))
		return false;

	// 7) 王手している駒は敵駒か
	if (checkers() & pieces(side_to_move()))
		return false;

	// 二歩のチェックなど云々かんぬん..面倒くさいので省略。

	return true;
}

#endif

// ----------------------------------
//         明示的な実体化
// ----------------------------------
#if !STOCKFISH
template bool Position::pseudo_legal_s<false>(const Move m) const;
template bool Position::pseudo_legal_s< true>(const Move m) const;
#endif

template void Position::do_move(Move m, bool givesCheck, const TranspositionTable* tt, const SharedHistories* history);
template void Position::do_move(Move m, bool givesCheck, const void* tt, const SharedHistories* history);
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
template void Position::do_move(Move, bool, Eval::NNUE::Dirties&,
                                const TranspositionTable*, const SharedHistories*);
template void Position::do_move(Move, bool, Eval::NNUE::Dirties&,
                                const void*, const SharedHistories*);
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#if defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
template void Position::do_move(Move, bool, Eval::DirtyPiece&,
                                const TranspositionTable*, const SharedHistories*);
template void Position::do_move(Move, bool, Eval::DirtyPiece&,
                                const void*, const SharedHistories*);
#endif

template void Position::do_null_move(const TranspositionTable& tt);
template void Position::do_null_move(const int& tt);

} // namespace YaneuraOu
