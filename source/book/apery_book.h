/*
  Apery, a USI shogi playing engine derived from Stockfish, a UCI chess playing engine.
  Copyright (C) 2004-2008 Tord Romstad (Glaurung author)
  Copyright (C) 2008-2015 Marco Costalba, Joona Kiiski, Tord Romstad
  Copyright (C) 2015-2016 Marco Costalba, Joona Kiiski, Gary Linscott, Tord Romstad
  Copyright (C) 2011-2016 Hiraoka Takuya

  Apery is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Apery is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef APERY_BOOK_H_INCLUDED
#define APERY_BOOK_H_INCLUDED

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "../types.h"
#include "../extra/key128.h"

namespace YaneuraOu {

class Position;

namespace Book {

struct AperyBookEntry {
	uint64_t key;
	uint16_t fromToPro;
	uint16_t count;
	int32_t score;
};

class AperyBook {
public:
	explicit AperyBook(const std::string& filename);
	const std::vector<AperyBookEntry>& get_entries(const Position& pos) const;
	static HASH_KEY bookKey(const Position& pos);
	size_t size() const { return book_.size(); }
	static void init();

private:
	std::vector<AperyBookEntry> empty_entries_;
	std::unordered_map<HASH_KEY, std::vector<AperyBookEntry>> book_;

	static HASH_KEY ZobPiece[PIECE_NB - 1][SQ_NB];
	static HASH_KEY ZobHand[PIECE_HAND_NB - 1][19];
	static HASH_KEY ZobTurn;
};

} // namespace Book
} // namespace YaneuraOu

#endif // #ifndef APERY_BOOK_H_INCLUDED
