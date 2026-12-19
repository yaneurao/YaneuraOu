#if defined(GPS_PACKED_EFFECT_STUDY) && !STOCKFISH
// Adapted from OpenShogiLib NumSimpleEffectTable and NumEffectState.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt.
namespace {
#if defined(GPS_PACKED_EFFECT_VERIFY)
// 利き表の検証失敗時に着手を表示するための情報。通常の探索では記録しない。
thread_local Move   gps_last_move = Move::none();
thread_local bool   gps_last_undo = false;
#endif
std::pair<int, int> gps_number_range(Piece pc) {
    switch (type_of(pc) == KING ? KING : raw_type_of(pc))
    {
    case PAWN :
        return {0, 18};
    case KNIGHT :
        return {18, 22};
    case SILVER :
        return {22, 26};
    case GOLD :
        return {26, 30};
    case KING :
        return {30, 32};
    case LANCE :
        return {32, 36};
    case BISHOP :
        return {36, 38};
    case ROOK :
        return {38, 40};
    default :
        return {0, 0};
    }
}
constexpr int gps_dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
constexpr int gps_dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
// 本家 Board_Table.getLongDirection と同様、２升の相対位置から一直線上の方向を引く。
constexpr auto gps_aligned_direction = [] {
    std::array<std::array<std::int8_t, 17>, 17> result{};
    for (int x = -8; x <= 8; ++x)
        for (int y = -8; y <= 8; ++y) {
            result[x + 8][y + 8] = -1;
            for (int d = 0; d < 8; ++d)
                for (int n = 1; n <= 8; ++n)
                    if (x == n * gps_dx[d] && y == n * gps_dy[d])
                        result[x + 8][y + 8] = std::int8_t(d);
        }
    return result;
}();
static_assert([] {
    constexpr int sign_direction[3][3] = {{0, 3, 5}, {1, -1, 6}, {2, 4, 7}};
    for (int x = -8; x <= 8; ++x)
        for (int y = -8; y <= 8; ++y) {
            const int ax = x < 0 ? -x : x, ay = y < 0 ? -y : y;
            const bool aligned = (x || y) && (x == 0 || y == 0 || ax == ay);
            const int expected = aligned ? sign_direction[(x > 0) - (x < 0) + 1][(y > 0) - (y < 0) + 1] : -1;
            if (gps_aligned_direction[x + 8][y + 8] != expected) return false;
        }
    return true;
}(), "GPS king direction table must match aligned square directions");
// 本家の盤外番兵付き升と固定オフセットに相当する、盤端を含む隣接升表。
constexpr auto gps_next_square = [] {
    std::array<std::array<std::uint8_t, 8>, SQ_NB> result{};
    for (int sq = 0; sq < SQ_NB; ++sq)
        for (int d = 0; d < 8; ++d) {
            const int f = sq / 9 + gps_dx[d], r = sq % 9 + gps_dy[d];
            result[sq][d] = std::uint8_t(f >= 0 && f < 9 && r >= 0 && r < 9 ? f * 9 + r : SQ_NB);
        }
    return result;
}();
bool          gps_step(Square from, int d, Square& out) {
    const Square next = Square(gps_next_square[from][d]);
    if (next == SQ_NB)
        return false;
    out = next;
    return true;
}
int gps_dir(Square from, Square to) {
    const int x = int(file_of(to)) - int(file_of(from)), y = int(rank_of(to)) - int(rank_of(from));
    const int dx = (x > 0) - (x < 0), dy = (y > 0) - (y < 0);
    // 本家の Board_Table.getShort8() と同様、相対方向を表引きする。
    static constexpr int direction[3][3] = {{0, 3, 5}, {1, -1, 6}, {2, 4, 7}};
    static_assert([] {
        for (int d = 0; d < 8; ++d)
            if (direction[gps_dx[d] + 1][gps_dy[d] + 1] != d) return false;
        return direction[1][1] == -1;
    }(), "GPS effect direction table must match the direction offsets");
    const int d = direction[dx + 1][dy + 1];
    if (d < 0) std::abort();
    return d;
}
unsigned gps_long_directions(Piece pc) {
    switch (type_of(pc))
    {
    case LANCE :
        return 1u << (color_of(pc) == BLACK ? 1 : 6);
    case BISHOP :
    case HORSE :
        return (1u << 0) | (1u << 2) | (1u << 5) | (1u << 7);
    case ROOK :
    case DRAGON :
        return (1u << 1) | (1u << 3) | (1u << 4) | (1u << 6);
    default :
        return 0;
    }
}
Bitboard gps_long_attacks(Piece pc, Square sq, Bitboard occupied) {
    switch (type_of(pc))
    {
    case LANCE :
        return Attacks::lanceEffect(color_of(pc), sq, occupied);
    case BISHOP :
    case HORSE :
        return Attacks::bishopEffect(sq, occupied);
    case ROOK :
    case DRAGON :
        return Attacks::rookEffect(sq, occupied);
    default :
        return Bitboard(ZERO);
    }
}
#if defined(GPS_PACKED_EFFECT_VERIFY)
Bitboard gps_short_attacks(Piece pc, Square from) {
    switch (type_of(pc))
    {
    case LANCE :
    case ROOK :
    case BISHOP :
        return Bitboard(ZERO);
    case HORSE :
        return Attacks::rookStepEffect(from) & Attacks::kingEffect(from);
    case DRAGON :
        return Attacks::bishopStepEffect(from) & Attacks::kingEffect(from);
    default :
        return Attacks::attacks_bb(pc, from);
    }
}
#endif
constexpr std::uint64_t gps_count_unit(Color c) {
    return std::uint64_t(1) << (c == BLACK ? 48 : 54);
}
void gps_add(std::uint64_t* board, Bitboard bb, Piece pc, unsigned id) {
    const auto bit = std::uint64_t(1) << id;
    while (bb)
    {
        const Square to = bb.pop_lsb();
        board[to] += gps_count_unit(color_of(pc));
        board[to] |= bit;
    }
}
void gps_long_add(std::uint64_t* board, Bitboard bb, unsigned id) {
    if (!bb)
        return;
    if (id < 32 || id >= 40)
        std::abort();
    const auto bit = std::uint64_t(1) << (id + 8);
    while (bb)
        board[bb.pop_lsb()] |= bit;
}
}
template<bool Track, bool Add, bool UpdateMask> void GpsPackedEffect::apply_effect(Square target, Color attack, std::uint64_t change) {
    if constexpr (Add) effect_at(target) += change; else effect_at(target) -= change;
    const auto receiving = (Track || UpdateMask) ? shadow_number(target) : 255;
    if constexpr (Track) {
        changed_effects[attack] |= target;
        if (receiving < 40) effected_changed[attack] |= std::uint64_t(1) << receiving;
    }
    if (UpdateMask && receiving < 40) {
        const auto bit = std::uint64_t(1) << receiving;
        // OSL と同様、追加時は利きが必ず存在するため数え直さない。
        if constexpr (Add) effected_mask[attack] |= bit;
        else if (!count(attack, target)) effected_mask[attack] &= ~bit;
    }
}
// 長い利きの空き升では利かれる駒がないため、駒集合を更新しない。
template<bool Track, bool Add> void GpsPackedEffect::apply_empty_effect(Square target, Color attack, std::uint64_t change) {
#if defined(GPS_PACKED_EFFECT_VERIFY)
    if (shadow_piece(target) != NO_PIECE || shadow_number(target) < 40) std::abort();
#endif
    if constexpr (Add) effect_at(target) += change; else effect_at(target) -= change;
    if constexpr (Track) changed_effects[attack] |= target;
}
void GpsPackedEffect::refresh_occupied_masks(std::uint8_t moving, std::uint8_t taken,
                                             Square moving_square, Square taken_square) {
    for (Color c : {BLACK, WHITE}) {
        const auto moving_bit = std::uint64_t(1) << moving;
        effected_mask[c] &= ~moving_bit;
        if (moving_square < SQ_NB && count(c, moving_square)) effected_mask[c] |= moving_bit;
        if (taken < 40) {
            const auto taken_bit = std::uint64_t(1) << taken;
            effected_mask[c] &= ~taken_bit;
            if (taken_square < SQ_NB && count(c, taken_square)) effected_mask[c] |= taken_bit;
        }
    }
}
template<bool Track, bool Add, bool UpdateMask> void GpsPackedEffect::piece_effect(Piece pc, Square from, unsigned id) {
    if (color_of(pc) == BLACK)
        piece_effect_by_color<Track, Add, UpdateMask, BLACK>(pc, from, id);
    else
        piece_effect_by_color<Track, Add, UpdateMask, WHITE>(pc, from, id);
}
// OSLのdoEffectと同様、駒の色をコンパイル時に確定する。
template<bool Track, bool Add, bool UpdateMask, Color Attacker>
void GpsPackedEffect::piece_effect_by_color(Piece pc, Square from, unsigned id) {
    const std::uint64_t common = (std::uint64_t(1) << id) + gps_count_unit(Attacker);
    if constexpr (Track) {
        changed_pieces |= common;
        if (gps_long_directions(pc)) changed_pieces |= std::uint64_t(1) << (id + 8);
    }
#if defined(GPS_PACKED_EFFECT_VERIFY)
    Bitboard short_effect(ZERO);
#endif
    const auto apply_short = [&](Square to) {
#if defined(GPS_PACKED_EFFECT_VERIFY)
        short_effect |= to;
#endif
        apply_effect<Track, Add, UpdateMask>(to, Attacker, common);
    };
    const auto apply_edge = [&](Square origin, int dx, int dy, std::uint64_t change) {
        const int index = int(osl_square(origin)) + 16 * dx + dy;
        ASSERT_LV3(index >= 0 && index < 256);
        if constexpr (Add) effects[index] += change; else effects[index] -= change;
    };
    if (type_of(pc) == KNIGHT) {
        constexpr bool black = Attacker == BLACK;
        Square middle, to;
        if (gps_step(from, black ? 1 : 6, middle)) {
            if (gps_step(middle, black ? 0 : 5, to)) apply_short(to);
            else apply_edge(from, -1, black ? -2 : 2, common);
            if (gps_step(middle, black ? 2 : 7, to)) apply_short(to);
            else apply_edge(from, 1, black ? -2 : 2, common);
        } else {
            apply_edge(from, -1, black ? -2 : 2, common);
            apply_edge(from, 1, black ? -2 : 2, common);
        }
    } else {
        // OSL の doEffectBy と同様、駒種に応じた方向をコンパイル時に展開する。
        const auto update_directions = [&](auto mask_value) {
            constexpr unsigned mask = decltype(mask_value)::value;
            const auto update = [&](int direction) {
                Square to;
                if (gps_step(from, direction, to)) apply_short(to);
                else apply_edge(from, gps_dx[direction], gps_dy[direction], common);
            };
            if constexpr (mask & 0x01) update(0);
            if constexpr (mask & 0x02) update(1);
            if constexpr (mask & 0x04) update(2);
            if constexpr (mask & 0x08) update(3);
            if constexpr (mask & 0x10) update(4);
            if constexpr (mask & 0x20) update(5);
            if constexpr (mask & 0x40) update(6);
            if constexpr (mask & 0x80) update(7);
        };
        constexpr bool black = Attacker == BLACK;
        switch (type_of(pc)) {
        case PAWN:
            if (black) update_directions(std::integral_constant<unsigned, 0x02>{});
            else       update_directions(std::integral_constant<unsigned, 0x40>{});
            break;
        case SILVER:
            if (black) update_directions(std::integral_constant<unsigned, 0xa7>{});
            else       update_directions(std::integral_constant<unsigned, 0xe5>{});
            break;
        case GOLD: case PRO_PAWN: case PRO_LANCE: case PRO_KNIGHT: case PRO_SILVER: case GOLDS:
            if (black) update_directions(std::integral_constant<unsigned, 0x5f>{});
            else       update_directions(std::integral_constant<unsigned, 0xfa>{});
            break;
        case KING:   update_directions(std::integral_constant<unsigned, 0xff>{}); break;
        case HORSE:  update_directions(std::integral_constant<unsigned, 0x5a>{}); break;
        case DRAGON: update_directions(std::integral_constant<unsigned, 0xa5>{}); break;
        default: break;
        }
    }
#if defined(GPS_PACKED_EFFECT_VERIFY)
    if (short_effect != gps_short_attacks(pc, from)) std::abort();
#endif
    // 本家 doEffectLong と同様、長い利きの方向も駒種ごとに展開する。
    const auto update_long = [&](auto direction) {
        constexpr int d = decltype(direction)::value;
        if (id < 32 || id >= 40)
            std::abort();
        const auto change = common + (std::uint64_t(1) << (id + 8));
        Square     at     = from, next;
        if constexpr (Add)
        {
            Square last = SQ_NB;
            while (gps_step(at, d, next))
            {
                at = next;
                last = at;
                if (shadow_piece(at) != NO_PIECE)
                {
                    apply_effect<Track, true, UpdateMask>(at, Attacker, change);
                    break;
                }
                apply_empty_effect<Track, true>(at, Attacker, change);
            }
            // OSL doEffectLong(Add)は遮る駒がなければ盤外升にも利きを加える。
            const bool edge = last == SQ_NB || shadow_piece(last) == NO_PIECE;
            if (edge)
                apply_edge(last == SQ_NB ? from : last, gps_dx[d], gps_dy[d], change);
            const int endpoint = edge ? int(osl_square(last == SQ_NB ? from : last)) + 16 * gps_dx[d] + gps_dy[d]
                                      : int(osl_square(last));
            ASSERT_LV3(endpoint >= 0 && endpoint < 256);
            mobility[id - 32][mobility_slot(d)] = std::uint8_t(endpoint);
            if (!edge)
            {
                const auto target = shadow_number(last);
                if (target >= 40)
                    std::abort();
                effected_num[target][d] = std::uint8_t(id);
            }
        }
        else
        {
            const unsigned endpoint = mobility[id - 32][mobility_slot(d)];
            if (!endpoint) std::abort();
            const bool edge = !osl_on_board(endpoint);
            const int last_index = edge ? int(endpoint) - 16 * gps_dx[d] - gps_dy[d] : int(endpoint);
            const Square last = from_osl_square(unsigned(last_index));
            // OSL doEffectLong(Sub,false)は盤端の利きも戻す。Sub,trueでは戻さない。
            if constexpr (!Track)
                if (edge) effects[endpoint] -= change;
            if (!edge)
            {
                const auto target = shadow_number(last);
                if (target >= 40) std::abort();
                effected_num[target][d] = 255;
            }
            while (at != last) {
                if (!gps_step(at, d, next)) std::abort();
                at = next;
                if (!edge && at == last)
                    apply_effect<Track, false, UpdateMask>(at, Attacker, change);
                else
                    apply_empty_effect<Track, false>(at, Attacker, change);
            }
            mobility[id - 32][mobility_slot(d)] = 0;
        }
    };
    switch (type_of(pc)) {
    case LANCE:
        if (Attacker == BLACK) update_long(std::integral_constant<int, 1>{});
        else                       update_long(std::integral_constant<int, 6>{});
        break;
    case BISHOP: case HORSE:
        update_long(std::integral_constant<int, 0>{});
        update_long(std::integral_constant<int, 2>{});
        update_long(std::integral_constant<int, 5>{});
        update_long(std::integral_constant<int, 7>{});
        break;
    case ROOK: case DRAGON:
        update_long(std::integral_constant<int, 1>{});
        update_long(std::integral_constant<int, 3>{});
        update_long(std::integral_constant<int, 4>{});
        update_long(std::integral_constant<int, 6>{});
        break;
    default: break;
    }
}
template<bool Track, bool Add, bool UpdateMask> void GpsPackedEffect::block_at(Square sq, std::uint8_t blocker) {
    if constexpr (Track) changed_pieces |= effect_at(sq);
    auto sliders = (effect_at(sq) >> 40) & 0xff;
    while (sliders)
    {
        const unsigned id = 32 + LSB64(sliders);
        sliders &= sliders - 1;
        const Square from = Square(piece_square(id));
        if (from >= SQ_NB || shadow_piece(from) == NO_PIECE)
            std::abort();
        const Piece pc = shadow_piece(from);
        const int   d  = gps_dir(from, sq);
        const auto  change =
          (std::uint64_t(1) << id) + (std::uint64_t(1) << (id + 8)) + gps_count_unit(color_of(pc));
        Square at = sq, next;
        if constexpr (Add)
        {
            Square last = sq;
            while (gps_step(at, d, next))
            {
                at = next;
                last = at;
                if (shadow_piece(at) != NO_PIECE)
                {
                    apply_effect<Track, true, UpdateMask>(at, color_of(pc), change);
                    break;
                }
                apply_empty_effect<Track, true>(at, color_of(pc), change);
            }
            const bool edge = last == sq || shadow_piece(last) == NO_PIECE;
            const int endpoint = edge ? int(osl_square(last)) + 16 * gps_dx[d] + gps_dy[d]
                                      : int(osl_square(last));
            ASSERT_LV3(endpoint >= 0 && endpoint < 256);
            mobility[id - 32][mobility_slot(d)] = std::uint8_t(endpoint);
            if (!edge)
            {
                const auto target = shadow_number(last);
                if (target >= 40)
                    std::abort();
                effected_num[target][d] = std::uint8_t(id);
            }
        }
        else
        {
            const unsigned endpoint = mobility[id - 32][mobility_slot(d)];
            if (!endpoint) std::abort();
            const bool edge = !osl_on_board(endpoint);
            const int last_index = edge ? int(endpoint) - 16 * gps_dx[d] - gps_dy[d] : int(endpoint);
            const Square last = from_osl_square(unsigned(last_index));
            if (!edge && last != sq)
            {
                const auto target = shadow_number(last);
                if (target >= 40)
                    std::abort();
                effected_num[target][d] = 255;
            }
            if (blocker >= 40)
                std::abort();
            effected_num[blocker][d] = std::uint8_t(id);
            // OSL doBlockAt(Sub)は、延びた先が盤外の場合も終点を更新する。
            if (edge) effects[endpoint] -= change;
            while (at != last)
            {
                if (!gps_step(at, d, next))
                    std::abort();
                at = next;
                if (!edge && at == last)
                    apply_effect<Track, false, UpdateMask>(at, color_of(pc), change);
                else
                    apply_empty_effect<Track, false>(at, color_of(pc), change);
            }
            mobility[id - 32][mobility_slot(d)] = std::uint8_t(osl_square(sq));
        }
    }
}
// OSL's KingMobility stores the first occupied square (or the board edge)
// on each ray from a king. A pinned/open blocker has an opposing slider
// behind it whose long effect reaches that blocker.
void GpsPackedEffect::update_king_ray(Color defender, int direction) {
    const Square old = Square(king_mobility[defender][direction]);
    if (old < SQ_NB && shadow_number(old) < 40)
        pin_or_open[defender] &= ~(std::uint64_t(1) << shadow_number(old));
    const Square king = Square(piece_square(30 + int(defender)));
    Square at = king, next;
    king_mobility[defender][direction] = SQ_NB;
    if (king >= SQ_NB)
        return;
    while (gps_step(at, direction, next)) {
        at = next;
        if (shadow_piece(at) == NO_PIECE)
            continue;
        king_mobility[defender][direction] = std::uint8_t(at);
        const auto blocker = shadow_number(at);
        const auto slider = effected_num[blocker][7 - direction];
        if (slider < 40 && (pieces_onboard[~defender] & (std::uint64_t(1) << slider)))
            pin_or_open[defender] |= std::uint64_t(1) << blocker;
        break;
    }
}
void GpsPackedEffect::update_king_mobility(Move move, Color us, std::uint8_t moving, std::uint8_t taken) {
    for (Color defender : {BLACK, WHITE}) {
        pin_or_open[defender] &= ~(std::uint64_t(1) << moving);
        if (taken < 40)
            pin_or_open[defender] &= ~(std::uint64_t(1) << taken);
        if (moving == 30 + int(defender)) {
            pin_or_open[defender] = 0;
            std::memset(king_mobility[defender], SQ_NB, sizeof(king_mobility[defender]));
            for (int d = 0; d < 8; ++d) update_king_ray(defender, d);
            continue;
        }
        const Square king = Square(piece_square(30 + int(defender)));
        if (king >= SQ_NB) continue;
        unsigned directions = 0;
        for (Square sq : {move.is_drop() ? SQ_NB : move.from_sq(), move.to_sq()}) {
            if (sq >= SQ_NB || sq == king) continue;
            const int dx = int(file_of(sq)) - int(file_of(king));
            const int dy = int(rank_of(sq)) - int(rank_of(king));
            const int d = gps_aligned_direction[dx + 8][dy + 8];
            if (d >= 0)
                directions |= 1u << d;
        }
        while (directions) {
            const int d = LSB32(directions);
            directions &= directions - 1;
            update_king_ray(defender, d);
        }
    }
    (void)us;
}
// King8Info stores directions in OSL's player-relative order, whose file
// direction is the reverse of the local gps_dx table.
std::uint64_t GpsPackedEffect::make_king8_info(Color defender) const {
    return defender == BLACK ? make_king8_info_for<BLACK>() : make_king8_info_for<WHITE>();
}
// OSLと同様、玉の色もコンパイル時に確定する。
template<Color Defender> std::uint64_t GpsPackedEffect::make_king8_info_for() const {
    constexpr int osl_to_local[8] = {2, 1, 0, 4, 3, 7, 6, 5};
    constexpr Color defender = Defender;
    constexpr Color attack = ~Defender;
    const Square king = Square(piece_square(30 + int(defender)));
    if (king >= SQ_NB) return 0;
    const auto defense = pieces_onboard[defender] & ~(std::uint64_t(1) << (30 + int(defender)));
    const auto pinned = pin_or_open[defender] & defense;
    std::uint64_t result = 0;
    // OSLのhasEffectMaskと同様、方向ごとにコンパイル時展開する。
    const auto add_direction = [&](auto direction) {
        constexpr int dir = decltype(direction)::value;
        const int local = attack == BLACK ? 7 - osl_to_local[dir] : osl_to_local[dir];
        Square to;
        if (!gps_step(king, local, to)) return;
        const Piece occupant = shadow_piece(to);
        const bool empty = occupant == NO_PIECE;
        const bool movable = empty || color_of(occupant) != defender;
        if (!count(attack, to)) {
            if (movable)
                result += UINT64_C(0x1000000000000)
                        + ((empty ? UINT64_C(0x100010100) : UINT64_C(0x10100)) << dir);
            return;
        }
        auto defenders = effect_at(to) & defense;
        bool enough = (defenders & ~pinned) != 0;
        defenders &= pinned;
        while (!enough && defenders) {
            const auto id = LSB64(defenders);
            defenders &= defenders - 1;
            const int local_dir = gps_dir(king, Square(piece_square(id)));
            const int osl_dir = osl_to_local[local_dir];
            enough = (defender == BLACK ? osl_dir : 7 - osl_dir) == dir;
        }
        if (enough) {
            if (movable)
                result += (empty ? UINT64_C(0x10100010000) : UINT64_C(0x10000)) << dir;
            else
                result += UINT64_C(0x10000000000) << dir;
        } else if (empty)
            result += UINT64_C(0x10101010001) << dir;
        else if (color_of(occupant) == attack)
            result += UINT64_C(0x10000) << dir;
        else
            result += UINT64_C(0x10001000000) << dir;
    };
    add_direction(std::integral_constant<int, 0>{});
    add_direction(std::integral_constant<int, 1>{});
    add_direction(std::integral_constant<int, 2>{});
    add_direction(std::integral_constant<int, 3>{});
    add_direction(std::integral_constant<int, 4>{});
    add_direction(std::integral_constant<int, 5>{});
    add_direction(std::integral_constant<int, 6>{});
    add_direction(std::integral_constant<int, 7>{});
    auto sliders = ((effect_at(king) >> 40) & 0xff) & (pieces_onboard[attack] >> 32);
    while (sliders) {
        const unsigned id = 32 + LSB64(sliders);
        sliders &= sliders - 1;
        const int local_dir = gps_dir(king, Square(piece_square(id)));
        const int osl_dir = osl_to_local[local_dir];
        const int dir = attack == BLACK ? osl_dir : 7 - osl_dir;
        if (result & (UINT64_C(0x100) << dir))
            result -= (UINT64_C(0x100) << dir) + UINT64_C(0x1000000000000);
    }
    return result;
}
void GpsPackedEffect::init(const Position& pos) {
    changed_valid = false;
    changed_pieces = effected_changed[BLACK] = effected_changed[WHITE] = 0;
    changed_effects[BLACK] = changed_effects[WHITE] = Bitboard(ZERO);
    pin_or_open[BLACK] = pin_or_open[WHITE] = 0;
    king8_info[BLACK] = king8_info[WHITE] = 0;
    std::memset(king_mobility, SQ_NB, sizeof(king_mobility));
    std::memset(effects, 0, sizeof(effects));
    std::memset(stand_mask, 0, sizeof(stand_mask));
    std::memset(stand_count, 0, sizeof(stand_count));
    pieces_onboard[BLACK] = pieces_onboard[WHITE] = promoted = 0;
    effected_mask[BLACK] = effected_mask[WHITE] = 0;
    // 本家SimpleState::initと同じく、未使用の駒も後手・駒台上の駒情報で初期化する。
    for (unsigned id = 0; id < 40; ++id) {
        const PieceType pt = id < 18 ? PAWN : id < 22 ? KNIGHT : id < 26 ? SILVER
                           : id < 30 ? GOLD : id < 32 ? KING : id < 36 ? LANCE
                           : id < 38 ? BISHOP : ROOK;
        piece_info[id] = pack_piece(make_piece(WHITE, pt), id, SQ_NB);
    }
    std::memset(mobility, 0, sizeof(mobility));
    std::fill(std::begin(shadow_board), std::end(shadow_board), 0xfff14000u);
    std::memset(effected_num, 255, sizeof(effected_num));
    bool used[40]{};
    for (Square sq = SQ_ZERO; sq < SQ_NB; ++sq)
        set_shadow(sq, NO_PIECE, 255);
    auto allocate = [&](Piece pc) -> int {
        const auto [first, last] = gps_number_range(pc);
        for (int id = first; id < last; ++id)
            if (!used[id] && (type_of(pc) != KING || id == 30 + int(color_of(pc))))
            {
                used[id] = true;
                return id;
            }
        return -1;
    };
    valid = true;
    // Match the piece-number allocation order used by OSL's position setup.
    for (int rank = RANK_1; rank < RANK_NB; ++rank)
      for (int file = FILE_9; file >= FILE_1; --file)
    {
        const Square sq = File(file) | Rank(rank);
        if (pos.piece_on(sq) == NO_PIECE)
            continue;
        const int    id = allocate(pos.piece_on(sq));
        if (id < 0)
        {
            valid = false;
            return;
        }
        set_shadow(sq, pos.piece_on(sq), unsigned(id));
        pieces_onboard[color_of(pos.piece_on(sq))] |= std::uint64_t(1) << id;
        if (is_promoted(pos.piece_on(sq)))
            promoted |= std::uint64_t(1) << id;
        piece_info[id] = shadow_board[osl_square(sq)];
    }
    for (Color c : {BLACK, WHITE})
        for (PieceType pt : {ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN})
            for (int k = 0; k < hand_count(pos.hand_of(c), pt); ++k)
            {
                const int id = allocate(make_piece(c, pt));
                if (id < 0)
                {
                    valid = false;
                    return;
                }
                add_stand_piece(c, pt, unsigned(id));
                piece_info[id] = pack_piece(make_piece(c, pt), unsigned(id), SQ_NB);
            }
    for (auto bb = pos.pieces(); bb;)
    {
        const Square sq = bb.pop_lsb();
        piece_effect<false, true>(shadow_piece(sq), sq, shadow_number(sq));
    }
    // NumEffectState::initEffect marks all currently effected pieces as changed.
    effected_changed[BLACK] = effected_mask[BLACK];
    effected_changed[WHITE] = effected_mask[WHITE];
    for (Color c : {BLACK, WHITE})
        for (int d = 0; d < 8; ++d)
            update_king_ray(c, d);
    for (Color c : {BLACK, WHITE}) king8_info[c] = make_king8_info(c);
#if defined(GPS_PACKED_EFFECT_VERIFY)
    verify(pos);
#endif
}
void GpsPackedEffect::forward(Move m, Color us, std::uint8_t& moving, std::uint8_t& taken) {
    const std::uint64_t previous_pins[COLOR_NB] = {pin_or_open[BLACK], pin_or_open[WHITE]};
#if defined(GPS_PACKED_EFFECT_VERIFY)
    std::uint64_t previous_effect[256];
    std::memcpy(previous_effect, effects, sizeof(effects));
#endif
    changed_effects[BLACK] = changed_effects[WHITE] = Bitboard(ZERO);
    changed_pieces = effected_changed[BLACK] = effected_changed[WHITE] = 0;
    changed_valid = true;
#if defined(GPS_PACKED_EFFECT_VERIFY)
    gps_last_move         = m;
    gps_last_undo         = false;
#endif
    const Square to       = m.to_sq();
    const Piece  captured = shadow_piece(to);
    taken                 = std::uint8_t(shadow_number(to));
    if (m.is_drop())
    {
        const auto h = hand_numbers(us, m.move_dropped_piece());
        if (!h || captured != NO_PIECE)
            std::abort();
        moving = std::uint8_t(LSB64(h));
        if (moving >= 40) std::abort();
        // OSL prologueDropは駒番号側を利き更新より先に移動する。
        piece_info[moving] = pack_piece(m.moved_after_piece(), moving, to);
        std::memset(effected_num[moving], 255, sizeof(effected_num[moving]));
        block_at<true, false>(to, moving);
        piece_effect<true, true>(m.moved_after_piece(), to, moving);
        set_shadow(to, m.moved_after_piece(), moving);
    }
    else
    {
        const Square from = m.from_sq();
        moving            = std::uint8_t(shadow_number(from));
        const Piece old   = shadow_piece(from);
        if (moving >= 40 || (captured != NO_PIECE && taken >= 40)) std::abort();
        // OSL prologueCaptureは盤上・持駒の集合を利き更新より先に変更する。
        if (captured != NO_PIECE) {
            add_stand_piece(us, raw_type_of(captured), taken);
            pieces_onboard[~us] &= ~(std::uint64_t(1) << taken);
        }
        // OSL prologueSimple/prologueCaptureと同じく、駒番号側を先に更新する。
        piece_info[moving] = pack_piece(m.moved_after_piece(), moving, to);
        if (captured != NO_PIECE)
        {
            piece_info[taken] = pack_piece(make_piece(us, raw_type_of(captured)), taken, SQ_NB);
            changed_pieces |= effect_at(to);
            piece_effect<true, false>(captured, to, taken);
        }
        piece_effect<true, false>(old, from, moving);
        if (captured == NO_PIECE)
        {
            std::memset(effected_num[moving], 255, sizeof(effected_num[moving]));
            set_shadow(to, m.moved_after_piece(), moving);
            block_at<true, false>(to, moving);
        }
        set_shadow(from, NO_PIECE, 255);
        block_at<true, true>(from);
        if (captured != NO_PIECE)
        {
            std::memcpy(effected_num[moving], effected_num[taken], sizeof(effected_num[moving]));
            std::memset(effected_num[taken], 255, sizeof(effected_num[taken]));
        }
        set_shadow(to, m.moved_after_piece(), moving);
        piece_effect<true, true>(shadow_piece(to), to, moving);
    }
    do_ids(m, us, captured, moving, taken);
    update_king_mobility(m, us, moving, taken);
    // OSLと同じく、先後の玉について共通の変化升を一度だけ組み立てる。
    Bitboard changed = changed_effects[BLACK] | changed_effects[WHITE];
    changed |= to;
    if (!m.is_drop()) changed |= m.from_sq();
    for (Color c : {BLACK, WHITE}) {
        const Square king = Square(piece_square(30 + int(c)));
        if (king >= SQ_NB) { king8_info[c] = 0; continue; }
        if ((changed & (Attacks::kingEffect(king) | king)) || pin_or_open[c] != previous_pins[c])
            king8_info[c] = make_king8_info(c);
    }
    refresh_occupied_masks(moving, taken, to, SQ_NB);
    effected_changed[BLACK] |= std::uint64_t(1) << moving;
    effected_changed[WHITE] |= std::uint64_t(1) << moving;
#if defined(GPS_PACKED_EFFECT_VERIFY)
    // The original lists a conservative superset: every actual change must be listed.
    for (Square sq = SQ_ZERO; sq < SQ_NB; ++sq) {
        const auto difference = previous_effect[osl_square(sq)] ^ effect_at(sq);
        if ((difference & ((std::uint64_t(1) << 48) - 1) & ~changed_pieces) != 0)
            std::abort();
        for (Color c : {BLACK, WHITE}) {
            const unsigned shift = c == BLACK ? 48 : 54;
            if (((difference >> shift) & 63) && !(changed_effects[c] & sq))
                std::abort();
        }
    }
#endif
}
void GpsPackedEffect::rewind(
  Move m, Color us, Piece captured, std::uint8_t moving, std::uint8_t taken,
  const std::uint64_t previous_effected_mask[COLOR_NB]) {
    changed_valid = false;
    changed_pieces = ~std::uint64_t(0);
#if defined(GPS_PACKED_EFFECT_VERIFY)
    gps_last_move       = m;
    gps_last_undo       = true;
#endif
    const Square to     = m.to_sq();
    const Piece  after  = shadow_piece(to);
    const Piece  before = Piece(after ^ ((m.to_u16() & MOVE_PROMOTE) >> 12));
    if (m.is_drop())
    {
        // OSL epilogueDropは持駒・盤上駒の集合を利き復元より先に戻す。
        add_stand_piece(us, m.move_dropped_piece(), moving);
        pieces_onboard[us] &= ~(std::uint64_t(1) << moving);
        set_shadow(to, NO_PIECE, 255);
        std::memset(effected_num[moving], 255, sizeof(effected_num[moving]));
        piece_effect<false, false, false>(after, to, moving);
        block_at<false, true, false>(to);
    }
    else
    {
        const Square from = m.from_sq();
        // OSL epilogueCaptureは捕獲駒の集合を利き復元より先に戻す。
        if (captured != NO_PIECE) {
            remove_stand_piece(us, raw_type_of(captured), taken);
            pieces_onboard[~us] |= std::uint64_t(1) << taken;
        }
        // OSL epilogueSimple/epilogueCaptureは利きの復元より先に駒番号側を戻す。
        piece_info[moving] = pack_piece(before, moving, from);
        if (captured != NO_PIECE)
            piece_info[taken] = pack_piece(captured, taken, to);
        piece_effect<false, false, false>(after, to, moving);
        if (captured != NO_PIECE)
        {
            std::memcpy(effected_num[taken], effected_num[moving], sizeof(effected_num[taken]));
        }
        std::memset(effected_num[moving], 255, sizeof(effected_num[moving]));
        set_shadow(from, before, moving);
        if (captured != NO_PIECE)
        {
            set_shadow(to, captured, taken);
        }
        block_at<false, false, false>(from, moving);
        if (captured == NO_PIECE)
        {
            set_shadow(to, NO_PIECE, 255);
            block_at<false, true, false>(to);
        }
        if (captured != NO_PIECE)
            piece_effect<false, true, false>(captured, to, taken);
        piece_effect<false, true, false>(before, from, moving);
    }
    undo_ids(m, us, captured, moving, taken);
    // OSLも取り消し中は各升で集合を更新せず、着手前の集合を復元する。
    std::memcpy(effected_mask, previous_effected_mask, sizeof(effected_mask));
}
void GpsPackedEffect::do_ids(
  Move m, Color us, Piece captured, std::uint8_t moving, std::uint8_t taken) {
    const Square to = m.to_sq();
    if (m.is_drop())
    {
        const auto h = hand_numbers(us, m.move_dropped_piece());
        if (!h || taken != 255 || moving >= 40 || !(h & (std::uint64_t(1) << moving)))
            std::abort();
        remove_stand_piece(us, m.move_dropped_piece(), moving);
        pieces_onboard[us] |= std::uint64_t(1) << moving;
    }
    if (moving >= 40)
        std::abort();
    if (captured != NO_PIECE)
    {
        if (taken >= 40)
            std::abort();
        promoted &= ~(std::uint64_t(1) << taken);
    }
    if (is_promoted(m.moved_after_piece()))
        promoted |= std::uint64_t(1) << moving;
    else
        promoted &= ~(std::uint64_t(1) << moving);
}
void GpsPackedEffect::undo_ids(
  Move m, Color us, Piece captured, std::uint8_t moving, std::uint8_t taken) {
    const Square to = m.to_sq();
    if (m.is_drop())
    {
        promoted &= ~(std::uint64_t(1) << moving);
        piece_info[moving] = pack_piece(make_piece(us, m.move_dropped_piece()), moving, SQ_NB);
    }
    else
    {
        if (is_promoted(shadow_piece(m.from_sq())))
            promoted |= std::uint64_t(1) << moving;
        else
            promoted &= ~(std::uint64_t(1) << moving);
        if (captured != NO_PIECE)
        {
            if (is_promoted(captured))
                promoted |= std::uint64_t(1) << taken;
        }
    }
}
bool GpsPackedEffect::additional_attack(Square target, Color attack) const {
    auto direct = effect_at(target) & pieces_onboard[attack];
    while (direct)
    {
        const unsigned id = LSB64(direct);
        direct &= direct - 1;
        const Square from = Square(piece_square(id));
        if (from >= SQ_NB)
            std::abort();
        const Piece pc = shadow_piece(from);
        if (color_of(pc) != attack || type_of(pc) == KNIGHT)
            continue;
        const auto behind = effected_num[id][gps_dir(from, target)];
        if (behind < 40)
        {
            const Square source = Square(piece_square(behind));
            if (source >= SQ_NB)
                std::abort();
            if (color_of(shadow_piece(source)) == attack)
                return true;
        }
    }
    return false;
}
void GpsPackedEffect::verify(const Position& pos) const {
    if (!valid)
        return;
    std::uint64_t expected[SQ_NB]{};
    std::uint64_t expected_onboard[COLOR_NB]{}, expected_promoted = 0, used = 0;
    std::uint8_t  expected_effected[40][8];
    std::memset(expected_effected, 255, sizeof(expected_effected));
    for (Square sq = SQ_ZERO; sq < SQ_NB; ++sq)
        if (shadow_piece(sq) != pos.piece_on(sq))
            std::abort();
    for (auto bb = pos.pieces(); bb;)
    {
        const Square   from = bb.pop_lsb();
        const Piece    pc   = pos.piece_on(from);
        const unsigned id   = shadow_number(from);
        if (id >= 40 || piece_square(id) != from || piece_info[id] != shadow_board[osl_square(from)])
            std::abort();
        const auto bit = std::uint64_t(1) << id;
        if (used & bit)
            std::abort();
        used |= bit;
        expected_onboard[color_of(pc)] |= bit;
        if (is_promoted(pc))
            expected_promoted |= bit;
        gps_add(expected, Attacks::attacks_bb(pc, from, pos.pieces()), pc, id);
        gps_long_add(expected, gps_long_attacks(pc, from, pos.pieces()), id);
        auto longTargets = gps_long_attacks(pc, from, pos.pieces()) & pos.pieces();
        while (longTargets)
        {
            const Square target    = longTargets.pop_lsb();
            const auto   receiving = shadow_number(target);
            if (receiving >= 40)
                std::abort();
            expected_effected[receiving][gps_dir(from, target)] = std::uint8_t(id);
        }
    }
    std::uint64_t expected_mask[COLOR_NB]{};
    for (auto bb = pos.pieces(); bb;) {
        const Square sq = bb.pop_lsb();
        for (Color c : {BLACK, WHITE})
            if (pos.attackers_to(c, sq)) expected_mask[c] |= std::uint64_t(1) << shadow_number(sq);
    }
    if (expected_mask[BLACK] != effected_mask[BLACK] || expected_mask[WHITE] != effected_mask[WHITE]) {
        std::cerr << "GPS_EFFECTED_MASK_MISMATCH " << pos.sfen() << std::endl; std::abort();
    }
    if (expected_onboard[BLACK] != pieces_onboard[BLACK]
        || expected_onboard[WHITE] != pieces_onboard[WHITE] || expected_promoted != promoted)
        std::abort();
    for (Color c : {BLACK, WHITE}) {
        std::uint64_t expected_stand = 0;
        if (stand_count[c][0] != 0) std::abort();
        for (PieceType pt : {PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK})
        {
            const auto h = hand_numbers(c, pt);
            if ((used & h) || POPCNT64(h) != hand_count(pos.hand_of(c), pt)
                || stand_count[c][stand_index(pt)] != hand_count(pos.hand_of(c), pt))
                std::abort();
            auto remaining = h;
            while (remaining) {
                const unsigned id = LSB64(remaining);
                remaining &= remaining - 1;
                if (id >= 40 || piece_info[id] != pack_piece(make_piece(c, pt), id, SQ_NB))
                    std::abort();
            }
            used |= h;
            expected_stand |= h;
        }
        if (stand_mask[c] != expected_stand) std::abort();
    }
    for (int id = 0; id < 40; ++id)
        for (int d = 0; d < 8; ++d)
            if (effected_num[id][d] != expected_effected[id][d])
            {
                std::cerr << "GPS_EFFECTED_NUM_MISMATCH " << id << " " << d << " "
                          << int(effected_num[id][d]) << " " << int(expected_effected[id][d])
#if defined(GPS_PACKED_EFFECT_VERIFY)
                          << " move=" << gps_last_move << " undo=" << gps_last_undo
#endif
                          << " receiver=" << int(piece_square(id)) << " " << pos.sfen()
                          << std::endl;
                std::abort();
            }
    for (Color defender : {BLACK, WHITE}) {
        std::uint64_t expected_pins = 0;
        const Square king = Square(piece_square(30 + int(defender)));
        for (int d = 0; d < 8; ++d) {
            Square at = king, next, first = SQ_NB;
            if (king < SQ_NB)
                while (gps_step(at, d, next)) {
                    at = next;
                    if (pos.piece_on(at) != NO_PIECE) { first = at; break; }
                }
            if (king_mobility[defender][d] != first) {
                std::cerr << "GPS_KING_MOBILITY_MISMATCH " << pos.sfen() << std::endl;
                std::abort();
            }
            if (first < SQ_NB) {
                const unsigned blocker = shadow_number(first);
                const unsigned slider = expected_effected[blocker][7 - d];
                if (slider < 40 && (expected_onboard[~defender] & (std::uint64_t(1) << slider)))
                    expected_pins |= std::uint64_t(1) << blocker;
            }
        }
        if (pin_or_open[defender] != expected_pins) {
            std::cerr << "GPS_PIN_OPEN_MISMATCH " << pos.sfen() << std::endl;
            std::abort();
        }
        if (king8_info[defender] != make_king8_info(defender)) {
            std::cerr << "GPS_KING8_CACHE_MISMATCH " << pos.sfen() << std::endl;
            std::abort();
        }
    }
    for (Square sq = SQ_ZERO; sq < SQ_NB; ++sq)
    {
        if (expected[sq] != effect_at(sq)
            || count(BLACK, sq) != unsigned(pos.attackers_to(BLACK, sq).popcount())
            || count(WHITE, sq) != unsigned(pos.attackers_to(WHITE, sq).popcount()))
        {
            std::cerr << "GPS_PACKED_EFFECT_MISMATCH " << int(sq) << " " << pos.sfen() << std::endl;
            std::abort();
        }
    }
}
#endif
