// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnTable.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_RECORD_TABLE_H_INCLUDED

#include <array>
#include <cassert>
#include <cstddef>
#include <memory>
#include <unordered_map>
#include <utility>

#include "../../extra/key128.h"
#include "../../position.h"
#include "board_signature_hash.h"
#include "osl_arena_map.h"
#include "move_validation.h"
#include "record_list.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 攻方と駒の総数が同じ探索に使う。盤面キーは手番を含み、手駒を含まない。
// 同期や並列探索時の記録の統合は未実装であり、単一スレッド専用。
class RecordTable {
    using Table = std::unordered_map<HASH_KEY, RecordList, BoardSignatureHash>;
    using Tables = std::array<Table, 256>;

   public:
    explicit RecordTable(Color attack, BoundedArena* record_arena = nullptr, std::size_t initial_bucket_limit = SIZE_MAX)
        : attack_(attack), record_arena_(record_arena),
          // 小さい区画では先取りによる容量圧迫を避ける。盤面索引と同じ4096バケットが境界。
          record_batch_(initial_bucket_limit >= 4096 && record_arena && record_arena->capacity() >= 4096 * 128
                          ? record_arena : nullptr),
          tables_(record_arena ? nullptr : std::make_unique<Tables>()), bounded_(record_arena, initial_bucket_limit) {
        assert(attack == BLACK || attack == WHITE);
    }

    bool store(const HASH_KEY& board, const Record& record) {
        // 手順依存の循環は局面表には保存しない。空のリストも作らない。
        if (record.proof_disproof.is_loop_detection())
            return false;
        RecordList* list = record_arena_ ? bounded_.get_or_create(board) : &table_for(board)[board];
        if (!list)
            return false;
        bool inserted = false;
        const bool stored = list->store(record, record_arena_, &inserted);
        size_ += inserted;
        if (!stored && list->empty())
        {
            if (record_arena_)
                bounded_.erase(board);
            else
                table_for(board).erase(board);
        }
        return stored;
    }

    bool store_merged(const HASH_KEY& board, const Record& value, bool parallel,
                      std::uint32_t leaving, Record* output, bool* inserted) {
        if (inserted) *inserted = false;
        if (value.proof_disproof.is_loop_detection()) return false;
        RecordList* list = record_arena_ ? bounded_.get_or_create(board) : &table_for(board)[board];
        if (!list) return false;
        bool added = false;
        const bool stored = list->store_merged(value, parallel, leaving, output, record_arena_, &added,
                                               parallel ? record_batch_.enabled() : nullptr);
        size_ += added;
        if (inserted) *inserted = added;
        if (!stored && list->empty()) {
            if (record_arena_) bounded_.erase(board);
            else table_for(board).erase(board);
        }
        return stored;
    }

    bool set_working(const HASH_KEY& board, Hand black, Hand white, std::uint32_t bit, bool working,
                     const Record* initial, bool* inserted) {
        if (inserted) *inserted = false;
        RecordList* list = nullptr;
        if (record_arena_)
            list = working ? bounded_.get_or_create(board) : bounded_.find(board);
        else {
            auto& table = table_for(board);
            if (working) list = &table[board];
            else {
                auto it = table.find(board);
                if (it != table.end()) list = &it->second;
            }
        }
        if (!list) return false;
        bool added = false;
        const bool success = list->set_working(black, white, bit, working, initial, record_arena_, &added,
                                              record_batch_.enabled());
        size_ += added;
        if (inserted) *inserted = added;
        if (!success && list->empty()) {
            if (record_arena_) bounded_.erase(board);
            else table_for(board).erase(board);
        }
        return success;
    }

    bool definitely_empty(const HASH_KEY& board) const { return bounded_.definitely_empty(board); }

    Record probe(const HASH_KEY& board, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        const auto* list = find(board);
        if (dominance_hit) *dominance_hit = false;
        return list ? list->probe(attack_, black, white, dominance_hit) : Record(black, white);
    }

    Record probe_single(const HASH_KEY& board, Hand black, Hand white, bool* dominance_hit) const {
        const auto* list = find(board);
        if (list) return list->probe_single(attack_, black, white, dominance_hit);
        if (dominance_hit) *dominance_hit = false;
        return Record(black, white);
    }

    bool probe_exact(const HASH_KEY& board, Hand black, Hand white, Record& result) const {
        const auto* list = find(board);
        return list && list->probe_exact(black, white, result);
    }

    // 局面キー衝突時には別局面の手が入る。手が不正なら原則として記録全体を使わない。
    // board_key()には手番が含まれ、攻方は表ごとに固定されている。
    Record probe(const Position& pos) const {
        bool dominance_hit = false;
        auto record = probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE), &dominance_hit);
        validate_probe(pos, record, dominance_hit);
        return record;
    }

    // 単独表でキーから取得した記録を、そのキーに対応する実局面で検証する。
    // 表から取得済みのローカルな記録を直接検証し、保存手が有効な通常経路での再コピーを避ける。
    void validate_probe(const Position& pos, Record& record, bool dominance_hit) const {
        validate_probe_for(pos, record, dominance_hit, attack_);
    }
    static void validate_probe_for(const Position& pos, Record& record, bool dominance_hit, Color attacker) {
        const Move move = record.best_move;
        if (move != Move::none() && !valid_stored_move(pos, move, attacker))
        {
            // 持駒優越で攻方の不詰または受方の詰みを引き継ぐと、
            // 証明元の候補手の打ち駒が対象側にないことがある。
            // いずれもその候補手は証明に不要なので、手だけ捨てる。
            // それ以外の不正手はハッシュ衝突の可能性があり、記録全体を捨てる。
            const auto drop_otherwise_legal = [&] {
                const Color us = pos.side_to_move();
                const PieceType pt = move.move_dropped_piece();
                const Square to = move.to_sq();
                const Rank rank = relative_rank(us, rank_of(to));
                if (move.moved_after_piece() != make_piece(us, pt) || pos.piece_on(to) != NO_PIECE
                    || ((pt == PAWN || pt == LANCE) && rank == RANK_1)
                    || (pt == KNIGHT && rank <= RANK_2))
                    return false;
                // SQ_NBのBitboardは空なので、相手玉がない場合も二歩を検査できる。
                if (pt == PAWN && !pos.legal_pawn_drop(us, to))
                    return false;
                const Bitboard checkers = pos.checkers();
                if (!checkers) return true;
                const Square king = pos.square<KING>(us);
                return king != SQ_NB && !checkers.more_than_one()
                    && bool(Attacks::between_exclusive_bb(king, checkers.lsb()) & to);
            };
            if (well_formed_oracle_move(move) && dominance_hit && move.is_drop()
                && ((pos.side_to_move() == attacker && record.proof_disproof.is_checkmate_fail())
                    || (pos.side_to_move() != attacker && record.proof_disproof.is_checkmate_success()))
                && move.move_dropped_piece() >= PAWN && move.move_dropped_piece() < PIECE_HAND_NB
                && !hand_exists(pos.hand_of(pos.side_to_move()), move.move_dropped_piece())
                && drop_otherwise_legal())
            {
                record.best_move = Move::none();
                return;
            }
            record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
        }
    }

    bool contains(const HASH_KEY& board, Hand black) const {
        const auto* list = find(board);
        return list && list->contains(black);
    }

    // 不在や確定済みの記録はそのままにする。新しい記録は作らない。
    bool update_predecessor(const HASH_KEY& board, Hand black, Move move, Piece captured, bool dag_terminal) {
        auto* list = record_arena_ ? bounded_.find(board) : nullptr;
        if (!record_arena_)
        {
            auto& table = table_for(board);
            const auto it = table.find(board);
            if (it != table.end())
                list = &it->second;
        }
        return list && list->update_predecessor(black, move, captured, dag_terminal);
    }

    Record find_proof_oracle(const HASH_KEY& board, Hand black, Hand white, Move last_move,
                             Piece last_captured = PIECE_NB) const {
        const auto* list = find(board);
        return list ? list->find_proof_oracle(attack_, black, white, last_move, last_captured) : Record(black, white);
    }

    std::size_t estimate_node_count(const HASH_KEY& board, Hand black,
                                    bool dominance_max = false) const {
        const auto* list = find(board);
        return list ? list->estimate_node_count(black, dominance_max) : 0;
    }

    std::size_t collect(std::size_t threshold) {
        record_batch_.clear();
        std::size_t removed = 0;
        if (record_arena_)
            bounded_.erase_if([&](RecordList& list) {
                removed += list.collect(threshold);
                return list.empty();
            });
        else
            for (auto& table : *tables_)
                for (auto it = table.begin(); it != table.end();)
                {
                    removed += it->second.collect(threshold);
                    if (it->second.empty())
                        it = table.erase(it);
                    else
                        ++it;
                }
        assert(removed <= size_);
        size_ -= removed;
        return removed;
    }

    std::size_t size() const { return size_; }
    // 診断用。探索の停止後に担当が残っていないかを確認する。
    bool has_working() const {
        if (record_arena_)
            return bounded_.any_of([](const RecordList& list) { return list.has_working(); });
        for (const auto& table : *tables_)
            for (const auto& entry : table)
                if (entry.second.has_working()) return true;
        return false;
    }
    void reserve(std::size_t count) {
        if (!record_arena_)
            for (auto& table : *tables_)
                table.reserve((count + tables_->size() - 1) / tables_->size());
    }
    void clear() {
        record_batch_.clear();
        if (record_arena_)
            bounded_.clear();
        else
            for (auto& table : *tables_) table.clear();
        size_ = 0;
    }

   private:
    const RecordList* find(const HASH_KEY& board) const {
        if (record_arena_)
            return bounded_.find(board);
        const auto& table = table_for(board);
        const auto it = table.find(board);
        return it == table.end() ? nullptr : &it->second;
    }
    // 本家の非TBB構成と同じく盤面キーで256個の表に分割する。
    static std::size_t table_index(const HASH_KEY& board) { return (static_cast<u64>(board) >> 24) & 255; }
    Table& table_for(const HASH_KEY& board) { return (*tables_)[table_index(board)]; }
    const Table& table_for(const HASH_KEY& board) const { return (*tables_)[table_index(board)]; }
    Color attack_;
    BoundedArena* record_arena_;
    detail::RecordBatch record_batch_;
    // The bounded implementation has its own index and never uses these maps.
    // Keep them out of each shared shard; allocate them only for the unbounded table.
    std::unique_ptr<Tables> tables_;
    // 本家・上限なし表と同じ32bit署名を索引に用い、キー全体で一致を判定する。
    OslArenaMap<RecordList> bounded_;
    std::size_t size_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_TABLE_H_INCLUDED
