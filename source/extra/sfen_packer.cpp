#include "sfen_packer.h"

#include "../config.h"

#include <cstring>  // std::memcpy(), std::memset()
#include <cstdlib>

#include "../evaluate.h"
#include "../position.h"

namespace YaneuraOu {

// -----------------------------------
//        局面の圧縮・解凍
// -----------------------------------

// ビットストリームを扱うクラス
// 局面の符号化を行なうときに、これがあると便利
struct BitStream
{
	// データを格納するメモリを事前にセットする。
	// そのメモリは0クリアされているものとする。
	void  set_data(u8* data_, int limit_ = 258) { data = data_; limit = limit_; reset(); }

	// set_data()で渡されたポインタの取得。
	u8* get_data() const { return data; }

	// カーソルの取得。
	int get_cursor() const { return bit_cursor; }

	// カーソルのリセット
	void reset() { bit_cursor = 0; failed = false; }
	bool error() const { return failed; }
	void invalidate() { failed = true; }

	// ストリームに1bit書き出す。
	// bは非0なら1を書き出す。0なら0を書き出す。
	FORCE_INLINE void write_one_bit(int b)
	{
	if (bit_cursor >= limit) { failed = true; return; }
	if (b)
		data[bit_cursor / 8] |= 1 << (bit_cursor & 7);

	++bit_cursor;
	}

	// ストリームから1ビット取り出す。
	FORCE_INLINE int read_one_bit()
	{
	if (bit_cursor >= limit) { failed = true; return 0; }
	int b = (data[bit_cursor / 8] >> (bit_cursor & 7)) & 1;
	++bit_cursor;

	return b;
	}

	// nビットのデータを書き出す
	// データはdの下位から順に書き出されるものとする。
	void write_n_bit(int d, int n)
	{
	for (int i = 0; i < n; ++i)
		write_one_bit(d & (1 << i));
	}

	// nビットのデータを読み込む
	// write_n_bit()の逆変換。
	int read_n_bit(int n)
	{
	int result = 0;
	for (int i = 0; i < n; ++i)
		result |= read_one_bit() ? (1 << i) : 0;

	return result;
	}

private:
	// 次に読み書きすべきbit位置。
	int bit_cursor;
	int limit;
	bool failed;

	// データの実体
	u8* data;
};


//  ハフマン符号化
//   ※　 なのはminiの符号化から、変換が楽になるように単純化。
//
//   盤上の1升(NO_PIECE以外) = 2～6bit ( + 成りフラグ1bit+ 先後1bit )
//   手駒の1枚               = 1～5bit ( + 成りフラグ1bit+ 先後1bit )
//
//          　盤上　　　　　手駒       駒箱
//    空     xxxxxxx0     (none)      (none)
//    歩     xxxxcp01     xxxx000     xxxx010
//    香     xxcp0011     xx00001     xx01001
//    桂     xxcp1011     xx00101     xx01101
//    銀     xxcp0111     xx00011     xx01011
//    金     xxc01111     xx00111     xx11011
//    角     cp011111     0001111     0101111
//    飛     cp111111     0011111     0111111
//
//		c = Color(先後フラグ) , p = promote(成りフラグ)。
//    ただし、金には成りフラグはない。空の升も成りも先後フラグもない。
// 　　・手駒では、盤上の表現から
// 　　　　bit0を削ったあと、p = 0、
// 　　・駒箱では
//         bit0を削ったあと、p = 1 , c = 0 だが、金がこれだと表せないので別の表現が必要。
// 　　　⇨　cshogiに倣う。
// 　　　⇨　金は後手の銀の成った奴扱い
//
//
// すべての駒が盤上にあるとして、
//     空 81 - 40駒 = 41升 = 41bit
//     歩      4bit*18駒   = 72bit
//     香      6bit* 4駒   = 24bit
//     桂      6bit* 4駒   = 24bit
//     銀      6bit* 4駒   = 24bit            
//     金      6bit* 4駒   = 24bit
//     角      8bit* 2駒   = 16bit
//     飛      8bit* 2駒   = 16bit
//                          -------
//                          241bit + 1bit(手番) + 7bit×2(王の位置先後) = 256bit
//
// 盤上の駒が手駒に移動すると盤上の駒が空になるので盤上のその升は1bitで表現でき、
// 手駒は、盤上の駒より1bit少なく表現できる。(手駒には、空はないので、盤上のハフマン符号のbit0を省略できる)
// 
// よって、結局、全体のbit数に変化はない。
//
// 玉が2枚の局面では、この表現により全体を256bitで表現できる。
// 
// 手駒に成りフラグは不要だが、これも含めておくと盤上の駒のbit数-1になるので
// 全体のbit数が固定化できるのでこれも含めておくことにする。
// 
// PackedSfenの内部データの並び順
//	 ・手番(1bit)
//   ・玉の位置先後(7bit×2)
//   ・盤上の駒(最大で241bit)
//   ・手駒(最小で0bit)
//
// 駒落ちに関しては、cshogiの実装に合わせる
//  https://github.com/TadaoYamaoka/cshogi/commit/ddcaff984fe5734cc97d3528f22ab5d9a69a2f15
// つまり、成りフラグ = 1となっている場合、それは手駒ではなく駒箱を意味するものとする。
//
// 玉が0枚または1枚の局面では余分な空升を表すbitが必要になる。
// 32 bytesに格納する際の玉なし表現は、下のSfenPackerの仕様を参照。
//

struct HuffmanedPiece
{
	int code; // どうコード化されるか
	int bits; // 何bit専有するのか
};

constexpr HuffmanedPiece huffman_table[] =
{
	{0x00,1}, // NO_PIECE
	{0x01,2}, // PAWN
	{0x03,4}, // LANCE
	{0x0b,4}, // KNIGHT
	{0x07,4}, // SILVER
	{0x1f,6}, // BISHOP
	{0x3f,6}, // ROOK
	{0x0f,5}, // GOLD
};

// 駒箱用の符号化。cshogiに倣う。
constexpr HuffmanedPiece huffman_table_piecebox[] =
{
	{0x00,1}, // not use
	{0x02,2}, // PAWN
	{0x09,4}, // LANCE
	{0x0d,4}, // KNIGHT
	{0x0b,4}, // SILVER
	{0x2f,6}, // BISHOP
	{0x3f,6}, // ROOK
	{0x1b,5}, // GOLD
};

// 駒1枚分の符号を、成りフラグと先後フラグまで含めて1つにまとめたテーブル。
// 書き出すときに1bitずつ書かずに、駒1枚を1回で書き出すために用いる。
// 符号は下位bitから順に書き出すものとする。(BitStream::write_n_bit()と同じ)
struct PieceCodeTable
{
	HuffmanedPiece board[PIECE_NB];                // 盤上の駒   [駒]
	HuffmanedPiece hand[COLOR_NB][PIECE_RAW_NB];   // 手駒       [先後][駒種]
	HuffmanedPiece piecebox[PIECE_RAW_NB];         // 駒箱の駒   [駒種]
};

constexpr PieceCodeTable make_piece_code_table()
{
	PieceCodeTable t{};

	// 盤上の駒 = ハフマン符号 + 成りフラグ(金以外) + 先後フラグ。空の升はハフマン符号のみ。
	for (int i = 0; i < PIECE_NB; ++i)
	{
		Piece pc = Piece(i);
		PieceType pr = raw_type_of(pc);
		HuffmanedPiece c = huffman_table[pr];
		if (pc != NO_PIECE)
		{
			if (pr != GOLD)
				c.code |= ((PIECE_PROMOTE & pc) ? 1 : 0) << c.bits++;
			c.code |= int(color_of(pc)) << c.bits++;
		}
		t.board[i] = c;
	}

	for (int pr = PAWN; pr < KING; ++pr)
	{
		// 手駒 = 盤上のハフマン符号のbit0を削ったもの + 成りフラグ(金以外、常に0) + 先後フラグ
		for (int c = BLACK; c < COLOR_NB; ++c)
		{
			HuffmanedPiece h = { huffman_table[pr].code >> 1, huffman_table[pr].bits - 1 };
			if (pr != GOLD)
				h.bits++;
			h.code |= c << h.bits++;
			t.hand[c][pr] = h;
		}

		// 駒箱の駒 = 駒箱用のハフマン符号 + 先後フラグ(金以外、常に0)
		HuffmanedPiece b = huffman_table_piecebox[pr];
		if (pr != GOLD)
			b.bits++;
		t.piecebox[pr] = b;
	}

	return t;
}

constexpr PieceCodeTable piece_code_table = make_piece_code_table();

// p[0..7]を64bitとして読み書きする。p[0]が下位。(ホストのバイト順によらない)
static u64 load_u64(const u8* p)
{
	u64 v = 0;
	for (int j = 0; j < 8; ++j)
		v |= u64(p[j]) << (j * 8);
	return v;
}

static void store_u64(u8* p, u64 v)
{
	for (int j = 0; j < 8; ++j)
		p[j] = u8(v >> (j * 8));
}

// 符号を64bitのバッファに溜めて、64bit単位でメモリに書き出すクラス。
// 局面の符号化(pack)で用いる。bitの並びはBitStreamで書き出した場合と同じ。
// 書き出し先は32 bytes(256bit)のメモリとし、それより後ろには書き出さない。
// 256bitを超えた分(玉が1枚以下の局面)はbufに残り、rest()で取り出せる。
struct BitWriter
{
	// 書き出し先のメモリと、書き出してよいbit数を設定する。
	// そのメモリは0クリアされている必要はない。
	void set_data(u8* data_, int limit_) { data = data_; limit = limit_; buf = 0; cursor = 0; }

	// 書き出したbit数の取得。limitを超えた分も数える。
	int get_cursor() const { return cursor; }

	// limitを超えて書き出そうとしたか。(BitStream::error()に相当)
	bool error() const { return cursor > limit; }

	// codeの下位bits bitを書き出す。
	// bitsは64未満で、codeのbits bit目以上は0であること。
	FORCE_INLINE void write(u64 code, int bits)
	{
		const int used = cursor & 63;
		buf |= code << used;
		cursor += bits;
		if (used + bits >= 64)
		{
			store(cursor / 64 - 1);
			// codeのうち、bufに入りきらなかった分。(なければ0)
			buf = code >> (64 - used);
		}
	}

	// bufに残っている分を書き出す。
	void flush() { store(cursor / 64); }

	// bit 256以降の書き出されなかった分。(get_cursor()が256以上320未満のとき)
	u64 rest() const { return buf; }

private:
	// bufをdata[i * 8]から8 bytes書き出す。32 bytesを超える分は書き出さない。
	FORCE_INLINE void store(int i)
	{
		if (i < 4)
			store_u64(data + i * 8, buf);
	}

	u64 buf;
	int cursor;
	int limit;
	u8* data;
};


// sfenを圧縮/解凍するためのクラス
// sfenはハフマン符号化をすることで256bit(32bytes)にpackできる。
// このことはなのはminiにより証明された。上のハフマン符号化である。
//
// 内部フォーマット = 手番1bit+王の位置7bit*2 + 盤上の駒(ハフマン符号化) + 手駒(ハフマン符号化)
//
struct SfenPacker
{
	// PackedSfen は 32 bytes、bit は各 byte の下位から先に並ぶ。
	// 双玉は従来どおり [手番1][先手玉7][後手玉7][盤・手駒・駒箱241]。
	// 玉のない盤面では、盤面の空升が玉1枚につき1bit増える。
	// 玉1枚: 手番bitはそのまま。不在側の玉欄を 81+盤面列の先頭bit とする。
	// 玉0枚: 手番bitはそのまま。先手玉欄を 81+盤面列の先頭bit、
	//        後手玉欄を 81+盤面列の次のbit とする。
	// いずれも bit 15..255 は、取り出したbitに続く盤・手駒・駒箱241bit。
	// 玉欄が両方とも 0..80 なら旧形式と完全に同一。玉なしの旧データは
	// 既に最大2bit失われており、この新形式との判別・復元はできない。
	// 玉位置 83..127、同じ升の双玉は不正。新形式を扱う外部実装にも
	// この規則が必要であり、旧実装との片玉・無玉の互換性はない。
	u8 expanded[33]{};
	int bit_limit = 256;
	static int bit(const u8* p, int n) { return (p[n / 8] >> (n % 8)) & 1; }
	static void set_bit(u8* p, int n, int value) {
		const u8 mask = u8(1u << (n % 8));
		p[n / 8] = u8((p[n / 8] & ~mask) | (value ? mask : 0));
	}
	static int king_field(const u8* p, int offset) {
		int value = 0;
		for (int i = 0; i < 7; ++i) value |= bit(p, offset + i) << i;
		return value;
	}
	static void set_king_field(u8* p, int offset, int value) {
		for (int i = 0; i < 7; ++i) set_bit(p, offset + i, (value >> i) & 1);
	}
	// pack()とpack_rawdata()は、data[32]に直接書き出す。
	// 32 bytesに入らない257bit目以降はwriterに残る。
	void start_pack() {
		writer.set_data(data, 258);
	}
	void finish_pack() {
		writer.flush();
		const int k0 = king_field(data, 1), k1 = king_field(data, 8);
		const int missing = (k0 == SQ_NB) + (k1 == SQ_NB);
		// 無効な局面を黙って壊れた32バイトにしてはいけない。
		if (writer.error() || k0 > SQ_NB || k1 > SQ_NB
		    || (k0 < SQ_NB && k0 == k1) || writer.get_cursor() != 256 + missing)
			std::abort();
		if (!missing) return;
		const int b15 = bit(data, 15), b16 = bit(data, 16);
		// bit 15以降の241bitを、missing bitだけ下位にずらして詰める。64bit単位で行なう。
		// bit 0..14はそのまま。
		u64 w[5];
		for (int i = 0; i < 4; ++i)
			w[i] = load_u64(data + i * 8);
		w[4] = writer.rest();
		for (int i = 0; i < 4; ++i)
		{
			u64 v = (w[i] >> missing) | (w[i + 1] << (64 - missing));
			if (i == 0)
				v = (v & ~u64(0x7fff)) | (w[0] & 0x7fff);
			store_u64(data + i * 8, v);
		}
		if (missing == 1) {
			set_king_field(data, k0 == SQ_NB ? 1 : 8, SQ_NB + b15);
		} else {
			set_king_field(data, 1, SQ_NB + b15);
			set_king_field(data, 8, SQ_NB + b16);
		}
	}
	bool start_unpack() {
		const int k0 = king_field(data, 1), k1 = king_field(data, 8);
		if (k0 > SQ_NB + 1 || k1 > SQ_NB + 1 || (k0 < SQ_NB && k0 == k1)) return false;
		const int missing = (k0 >= SQ_NB) + (k1 >= SQ_NB);
		bit_limit = 256 + missing;
		std::memset(expanded, 0, sizeof(expanded));
		std::memcpy(expanded, data, 32);
		if (missing == 1) {
			set_bit(expanded, 15, (k0 >= SQ_NB ? k0 : k1) - SQ_NB);
		} else if (missing == 2) {
			set_bit(expanded, 15, k0 - SQ_NB);
			set_bit(expanded, 16, k1 - SQ_NB);
		}
		if (missing) {
			if (k0 >= SQ_NB) set_king_field(expanded, 1, SQ_NB);
			if (k1 >= SQ_NB) set_king_field(expanded, 8, SQ_NB);
			for (int i = 0; i < 241; ++i) set_bit(expanded, 15 + missing + i, bit(data, 15 + i));
		}
		stream.set_data(expanded, bit_limit);
		return true;
	}
	// sfenをpackしてdata[32]に格納する。
	void pack(const Position& pos)
	{
	//    cout << pos;

		// 以下の書き出し順が、GOLD,BISHOP,ROOKの順になるように調整しておく。
		// (cshogiの変換例とバイナリレベルで一致させたいため)
		constexpr PieceType to_apery_pieces[]     = { NO_PIECE_TYPE , PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP , ROOK };

		// 駒箱枚数
		// 最終、余った駒を駒箱として出力する必要がある。
		int32_t hp_count[8] =
		{
			0,
			18/*PAWN*/, 4/*LANCE*/, 4/*KNIGHT*/, 4/*SILVER*/,
			2/*BISHOP*/, 2/*ROOK*/, 4/*GOLD*/
		};

		start_pack();

		// 手番
		writer.write((int)(pos.side_to_move()), 1);

		// 先手玉、後手玉の位置、それぞれ7bit
		for(auto c : COLOR)
			writer.write(pos.square<KING>(c), 7);

		// 盤面の駒は王以外はそのまま書き出して良し！
		for (auto sq : SQ)
		{
			// 盤上の玉以外の駒をハフマン符号化して書き出し
			Piece pc = pos.piece_on(sq);
			if (type_of(pc) == KING)
				continue;
			write_board_piece_to_stream(pc);

			// 駒箱から減らす
			hp_count[type_of(raw_of(pc))]--;
		}

		// 手駒をハフマン符号化して書き出し
		for (auto c : COLOR)
			for (PieceType pr = PAWN; pr < KING; ++pr)
			{
				// Aperyの手駒の並び順で列挙するように変更する。
				PieceType pr2 = to_apery_pieces[pr];

				int n = hand_count(pos.hand_of(c), pr2);

				// この駒、n枚持ってるよ
				for (int i = 0; i < n; ++i)
					write_hand_piece_to_stream(make_piece(c, pr2));

				// 駒箱から減らす
				hp_count[pr2] -= n;
			}

		// 最後に駒箱の分を出力
		for (PieceType pr = PAWN ; pr < KING ; ++pr)
		{
			PieceType pr2 = to_apery_pieces[pr];

			int n = hp_count[pr2];

			// この駒、n枚駒箱にあるよ
			for (int i = 0; i < n ; ++i)
				write_piecebox_piece_to_stream(pr2);
		}

		// 綺麗に書けた..気がする。

		// 全部で256bitのはず。(普通の盤面であれば)
		finish_pack();
	}

	void pack_rawdata(const Piece board[81], const Hand hand[2], Color turn)
	{
		// 以下の書き出し順が、GOLD,BISHOP,ROOKの順になるように調整しておく。
		// (cshogiの変換例とバイナリレベルで一致させたいため)
		constexpr PieceType to_apery_pieces[]     = { NO_PIECE_TYPE , PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP , ROOK };

		// 駒箱枚数
		int32_t hp_count[8] =
		{
			0,
			18/*PAWN*/, 4/*LANCE*/, 4/*KNIGHT*/, 4/*SILVER*/,
			2/*BISHOP*/, 2/*ROOK*/, 4/*GOLD*/
		};

		start_pack();

		// 手番
		writer.write((int)turn, 1);

		// 先手玉、後手玉の位置、それぞれ7bit
		for (auto c : COLOR)
		{
			Square king_sq = SQ_NB;
			for (auto sq : SQ)
			{
				if (board[sq] == make_piece(c, KING))
				{
					king_sq = sq;
					break;
				}
			}
			writer.write(king_sq, 7);
		}

		// 盤面の駒は王以外はそのまま書き出して良し！
		for (auto sq : SQ)
		{
			Piece pc = board[sq];
			if (type_of(pc) == KING)
				continue;
			write_board_piece_to_stream(pc);

			// 駒箱から減らす
			hp_count[type_of(raw_of(pc))]--;
		}

		// 手駒をハフマン符号化して書き出し
		for (auto c : COLOR)
			for (PieceType pr = PAWN; pr < KING; ++pr)
			{
				PieceType pr2 = to_apery_pieces[pr];

				int n = hand_count(hand[c], pr2);

				for (int i = 0; i < n; ++i)
					write_hand_piece_to_stream(make_piece(c, pr2));

				hp_count[pr2] -= n;
			}

		// 最後に駒箱の分を出力
		for (PieceType pr = PAWN ; pr < KING ; ++pr)
		{
			PieceType pr2 = to_apery_pieces[pr];

			int n = hp_count[pr2];

			for (int i = 0; i < n ; ++i)
				write_piecebox_piece_to_stream(pr2);
		}

		finish_pack();
	}

	bool unpack_rawdata(Piece board[81], Hand hand[2], Color& turn)
	{
		if (!start_unpack()) return false;

		std::memset(board, 0, sizeof(Piece) * 81);
		hand[BLACK] = hand[WHITE] = HAND_ZERO;
		int pieceCounts[8]{};
		constexpr int pieceLimits[8] = {0, 18, 4, 4, 4, 2, 2, 4};

		// 手番
		turn = (Color)stream.read_one_bit();

		// まず玉の位置
		for (auto c : COLOR)
		{
			Square king_sq = (Square)stream.read_n_bit(7);
			if (king_sq < SQ_NB)
				board[king_sq] = make_piece(c, KING);
		}

		// 盤上の駒
		for (auto sq : SQ)
		{
			// すでに玉がいるようだ
			if (type_of(board[sq]) == KING)
				continue;

			board[sq] = read_board_piece_from_stream();

			if (stream.error()) return false;
			if (board[sq] != NO_PIECE
			    && ++pieceCounts[raw_type_of(board[sq])] > pieceLimits[raw_type_of(board[sq])])
				return false;
		}

		// 手駒
		while (stream.get_cursor() < bit_limit)
		{
			// 256になるまで手駒か駒箱の駒が格納されているはず
			auto pc = read_hand_piece_from_stream();
			if (stream.error()) return false;

			// 成り駒が返ってきたら、これは駒箱の駒。
			if (is_promoted(pc))
				continue;
			if (++pieceCounts[type_of(pc)] > pieceLimits[type_of(pc)]) return false;

			add_hand(hand[(int)color_of(pc)], type_of(pc));
		}
		return !stream.error() && stream.get_cursor() == bit_limit;
	}

	// data[32]をsfen化して返す。
	std::string unpack()
	{
		Piece board[81];
		Hand hand[2];
		Color turn;
		if (!unpack_rawdata(board, hand, turn)) return {};

		// boardとhandが確定した。これで局面を構築できる…かも。
		// Position::sfen()は、board,hand,side_to_move,game_plyしか参照しないので
		// 無理やり代入してしまえば、sfen()で文字列化できるはず。

		return Position::sfen_from_rawdata(board, hand, turn, 0);
	}

	// pack()でpackされたsfen(256bit = 32bytes)
	// もしくはunpack()でdecodeするsfen
	u8 *data; // u8[32];

	//private:
	// Position::set_from_packed_sfen(u8 data[32])でこれらの関数を使いたいので筋は悪いがpublicにしておく。

	BitStream stream;

	// pack()、pack_rawdata()で用いる。
	BitWriter writer;

	// 盤面の駒をwriterに出力する。
	// 成りフラグ(金はこのフラグはない)と先後フラグまで含めて1回で書き出す。
	void write_board_piece_to_stream(Piece pc)
	{
		auto c = piece_code_table.board[pc];
		writer.write(c.code, c.bits);
	}

	// 手駒をwriterに出力する
	// 金以外は手駒であっても成りフラグを(不成で)出力して、盤上の駒のbit数-1を保つ
	void write_hand_piece_to_stream(Piece pc)
	{
		ASSERT_LV3(pc != NO_PIECE);

		auto c = piece_code_table.hand[color_of(pc)][raw_type_of(pc)];
		writer.write(c.code, c.bits);
	}

	// 駒箱をwriterに出力する。
	// 成りフラグを用いて出力しているので、これで成りの分も終わり。
	// 先後フラグ = 0 で書き出す。金は、この先後フラグ消費してる(後手の駒扱い)のでこれで終わり。
	void write_piecebox_piece_to_stream(PieceType pr)
	{
		ASSERT_LV3(pr != NO_PIECE_TYPE);

		auto c = piece_code_table.piecebox[pr];
		writer.write(c.code, c.bits);
	}

	// 盤面の駒を1枚streamから読み込む
	Piece read_board_piece_from_stream()
	{
		PieceType pr = NO_PIECE_TYPE;
		int code = 0, bits = 0;
		while (true)
		{
			code |= stream.read_one_bit() << bits;
			if (stream.error()) return NO_PIECE;
			++bits;

			ASSERT_LV3(bits <= 6);

			for (pr = NO_PIECE_TYPE; pr < KING; ++pr)
			if (huffman_table[pr].code == code
				&& huffman_table[pr].bits == bits)
				goto Found;
			if (bits >= 6) { stream.invalidate(); return NO_PIECE; }
		}
		Found:;
		if (pr == NO_PIECE_TYPE)
			return NO_PIECE;

		// 成りフラグ
		// (金はこのフラグはない)
		bool promote = (pr == GOLD) ? false : stream.read_one_bit();

		// 先後フラグ
		Color c = (Color)stream.read_one_bit();
    
		return make_piece(c, pr + (promote ? PIECE_TYPE_PROMOTE : NO_PIECE_TYPE));
	}

	// 手駒を1枚streamから読み込む
	// 駒箱の駒である場合、成り駒が返ってくることが保証されている。
	Piece read_hand_piece_from_stream()
	{
		PieceType pr = NO_PIECE_TYPE;
		int code = 0, bits = 0;
		while (true)
		{
			code |= stream.read_one_bit() << bits;
			if (stream.error()) return NO_PIECE;
			++bits;

			ASSERT_LV3(bits <= 6);

			for (pr = PAWN; pr < KING; ++pr)
				if ((huffman_table[pr].code >> 1) == code
					&& (huffman_table[pr].bits -1) == bits)
				goto Found;
			if (bits >= 5) { stream.invalidate(); return NO_PIECE; }
		}
	Found:;
		ASSERT_LV3(pr != NO_PIECE_TYPE);

		// 金以外であれば成りフラグを1bit捨てる(これが1なら駒箱の駒なので成り駒を返す)
		if (pr != GOLD)
		{
			bool promote = stream.read_one_bit();
			if (promote)
				pr = PieceType(pr | PIECE_PROMOTE);
		}

		// 先後フラグ
		Color c = (Color)stream.read_one_bit();

		return make_piece(c, pr);
	}
};

// -----------------------------------
//        Positionクラスに追加
// -----------------------------------

PackedSfen PackedSfen::flipped() const
{
	PackedSfen result;

	Piece board[81];
	Hand hand[2];
	Color turn;

	SfenPacker unpacker;
	unpacker.data = const_cast<u8*>(data);
	if (!unpacker.unpack_rawdata(board, hand, turn)) return {};

	Piece flipped_board[81];
	std::memset(flipped_board, 0, sizeof(flipped_board));

	for (auto sq : SQ)
	{
		Piece pc = board[sq];
		if (pc == NO_PIECE)
			continue;
		flipped_board[Flip(sq)] = Piece(pc ^ PIECE_WHITE);
	}

	Hand flipped_hand[2];
	flipped_hand[BLACK] = hand[WHITE];
	flipped_hand[WHITE] = hand[BLACK];

	SfenPacker packer;
	packer.data = result.data;
	packer.pack_rawdata(flipped_board, flipped_hand, ~turn);

	return result;
}

void PackedSfen::flip()
{
	*this = flipped();
}

// 高速化のために直接unpackする関数を追加。かなりしんどい。
// packer::unpack()とPosition::set()とを合体させて書く。
std::optional<PositionSetError> Position::set_from_packed_sfen(const PackedSfen& sfen, bool mirror , int gamePly_ /* = 0 */)
{
	SfenPacker packer;
	auto& stream = packer.stream;
	packer.data = const_cast<u8*>(sfen.data);
	if (!packer.start_unpack()) return PositionSetError("Invalid packed SFEN king positions");

    reset_state();

	// 手番
	sideToMove = (Color)stream.read_one_bit();


	kingSquare[BLACK] = kingSquare[WHITE] = SQ_NB;
	int pieceCounts[8]{};
	constexpr int pieceLimits[8] = {0, 18, 4, 4, 4, 2, 2, 4};

	// まず玉の位置
	for (auto c : COLOR) {
		const Square king = Square(stream.read_n_bit(7));
		if (king < SQ_NB)
			board[mirror ? Mir(king) : king] = make_piece(c, KING);
	}

	// 盤上の駒
	for (auto sq : SQ)
	{
		if (mirror)
			sq = Mir(sq);

		// すでに玉がいるようだ
		Piece pc;
		if (type_of(board[sq]) != KING)
		{
			ASSERT_LV3(board[sq] == NO_PIECE);
			pc = packer.read_board_piece_from_stream();
			if (stream.error()) return PositionSetError("Invalid packed SFEN length");
		}
		else
		{
			pc = board[sq];
			board[sq] = NO_PIECE; // いっかい取り除いておかないとput_piece()でASSERTに引っかかる。
		}

		// 駒がない場合もあるのでその場合はスキップする。
		if (pc == NO_PIECE)
			continue;
		const PieceType raw = raw_type_of(pc);
		if (type_of(pc) != KING && ++pieceCounts[raw] > pieceLimits[raw])
			return PositionSetError("Invalid packed SFEN piece count");

		put_piece(Piece(pc), sq);


		//cout << sq << ' ' << board[sq] << ' ' << stream.get_cursor() << endl;

		if (stream.get_cursor() > packer.bit_limit)
			return PositionSetError("Invalid packed SFEN length");
		//ASSERT_LV3(stream.get_cursor() <= 256);
	}

	// 手駒
	hand[BLACK] = hand[WHITE] = (Hand)0;


	while (stream.get_cursor() < packer.bit_limit)
	{
		// 256になるまで手駒が格納されているはず
		auto pc = packer.read_hand_piece_from_stream();
		if (stream.error()) return PositionSetError("Invalid packed SFEN length");

		// 成り駒は、無視する。(これは駒箱の駒)
		if (is_promoted(pc))
			continue;
		if (++pieceCounts[type_of(pc)] > pieceLimits[type_of(pc)])
			return PositionSetError("Invalid packed SFEN piece count");

		add_hand(hand[(int)color_of(pc)], type_of(pc));

	}

	if (stream.error() || stream.get_cursor() != packer.bit_limit)
	{
		// こんな局面はおかしい。デバッグ用。
		//cout << "Error : set_from_packed_sfen() , position = " << endl << *this << endl;
		//ASSERT_LV1(false);
		return PositionSetError("Invalid packed SFEN length");
	}

	gamePly = gamePly_;

	// put_piece()したのでこのタイミングでupdate
	// set_state()で駒種別のbitboardを参照するのでそれまでにこの関数を呼び出す必要がある。
	update_bitboards();
	update_kingSquare();

	set_state();

	// --- effect

	#if defined (LONG_EFFECT_LIBRARY)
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

	// --- 入玉の駒点の設定

	update_entering_point();


	//	sync_cout << sfen() << *this << pieces(BLACK) << pieces(WHITE) << pieces() << sync_endl;

	//if (!pos_is_ok())
	//	std::cout << "info string Illigal Position?" << endl;

	return std::nullopt;
}

// 盤面と手駒、手番を与えて、そのsfenを返す。
std::string Position::sfen_from_rawdata(Piece board[81], Hand hands[2], Color turn, int gamePly_)
{
	// 内部的な構造体にコピーして、sfen()を呼べば、変換過程がそこにしか依存していないならば
	// これで正常に変換されるのでは…。
	Position pos;

	std::memcpy(&pos.board, board, sizeof(Piece) * 81);
	std::memcpy(pos.hand, hands, sizeof(Hand) * 2);
	pos.sideToMove = turn;
	pos.gamePly = gamePly_;

	return pos.sfen();

	// ↑の実装、美しいが、いかんせん遅い。
	// 棋譜を大量に読み込ませて学習させるときにここがボトルネックになるので直接unpackする関数を書く。
}

// packされたsfenを得る。引数に指定したバッファに返す。
void Position::sfen_pack(PackedSfen& sfen) const
{
	SfenPacker sp;
	sp.data = (u8*)&sfen;
	sp.pack(*this);
}

// packされたsfenを解凍する。sfen文字列が返る。
std::string Position::sfen_unpack(const PackedSfen& sfen)
{
	SfenPacker sp;
	sp.data = (u8*)&sfen;
	return sp.unpack();
}

} // namespace YaneuraOu
