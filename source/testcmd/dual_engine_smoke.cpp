// Experimental integration test. This file replaces main.cpp only when
// DUAL_ENGINE_SMOKE=1 and receives the SFNN directory and ONNX model path.
// Pass --pv-mate to also exercise FukauraOu's PV mate search, and optionally
// --reload-eval DIR to check switching between two SFNN parameter sets.
// --split-numa POLICY additionally applies a two-node NUMA policy during reload.
// --check-option-files checks per-engine eval_options.txt handling; run it with
// no engine_options.txt beside the test executable.
#include "../attacks.h"
#include "../bitboard.h"
#include "../book/apery_book.h"
#include "../book/book.h"
#include "../engine/dlshogi-engine/FukauraOuEngine.h"
#include "../engine/dlshogi-engine/FukauraOuWorker.h"
#include "../engine/dlshogi-engine/UctSearch.h"
#include "../engine/yaneuraou-engine/yaneuraou-search.h"
#include "../engine/yaneuraou-engine/yaneuraou-engine.h"
#include "../extra/sfen_packer.h"
#include "../extra/tools.h"
#include "../misc.h"
#include "../position.h"
#include "../thread.h"
#include "../timeman.h"
#include "../usi.h"
#include "../usioption.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>
#include <type_traits>

using namespace YaneuraOu;

static_assert(!std::is_move_constructible_v<dlshogi::PvMateSearcher>);

static_assert(std::is_same_v<Search::YaneuraOuEngine, YaneuraOuEngine>,
              "The old engine name must remain compatible.");
static_assert(!std::is_copy_constructible_v<USIEngine> && !std::is_move_constructible_v<USIEngine>
              && !std::is_copy_assignable_v<USIEngine> && !std::is_move_assignable_v<USIEngine>,
              "A USIEngine must not be copied or moved.");

namespace {
#if defined(USE_POLICY_BOOK)
bool test_policy_book_move_format() {
    const auto path = std::filesystem::temp_directory_path()
                    / ("yane-policy-smoke-" + std::to_string(
                         std::chrono::steady_clock::now().time_since_epoch().count()) + ".db");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code error; std::filesystem::remove(path, error); }
    } cleanup{path};
    {
        std::ofstream file(path);
        file << POLICY_BOOK_HEADER << '\n' << StartSFEN << '\n'
             << "7g7g 10 7g7g+ 10 7g7fgarbage 10 7g7f 7\n";
        if (!file)
            return false;
    }
    PolicyBook book;
    if (book.read_book_db(path.u8string()).is_not_ok())
        return false;
    Position pos;
    pos.set_hirate();
    const auto* entry = book.probe_policy_book(pos.key());
    return entry && entry->move_freq[0].move16 == USIEngine::to_move16("7g7f")
           && entry->move_freq[0].freq == 7 && entry->move_freq[1].move16 == Move16::none();
}
#endif // defined(USE_POLICY_BOOK)

#if HASH_KEY_BITS == 64
// Apery形式は64bit keyを保存する。通常の64bit構成で独立性を検証する。
bool test_apery_book_instances() {
    const auto root = std::filesystem::temp_directory_path()
                    / ("yane-apery-smoke-" + std::to_string(
                         std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path root;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(root, error);
        }
    } cleanup{root};
    std::error_code error;
    std::filesystem::create_directories(root / "first", error);
    if (error)
        return false;
    std::filesystem::create_directories(root / "second", error);
    if (error)
        return false;

    Position pos;
    pos.set_hirate();
    Book::AperyBook::init();
    const auto key = Book::AperyBook::bookKey(pos);
    const Move16 firstMove = USIEngine::to_move16("7g7f");
    const Move16 secondMove = USIEngine::to_move16("2g2f");
    const auto writeBook = [&](const std::filesystem::path& path, Move16 move) {
        const Book::AperyBookEntry entry{key, move.to_u16(), 1, 0};
        std::ofstream stream(path, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
        return bool(stream);
    };
    const auto firstPath = root / "first" / "book.bin";
    const auto secondPath = root / "second" / "book.bin";
    if (!writeBook(firstPath, firstMove) || !writeBook(secondPath, secondMove))
        return false;

    OptionsMap options;
    options.add("IgnoreBookPly", Option(false));
    Book::MemoryBook first, second;
    first.set_options(options);
    second.set_options(options);
    const auto contains = [&](Book::MemoryBook& book, Move16 move) {
        const auto moves = book.find(pos);
        return moves && moves->size() == 1 && moves->find_move(move) != nullptr;
    };
    if (first.read_book(firstPath.u8string()).is_not_ok() || !contains(first, firstMove)
        || second.read_book(secondPath.u8string()).is_not_ok() || !contains(second, secondMove)
        || !contains(first, firstMove))
        return false;

    std::atomic_bool ok{true};
    std::thread reader([&] {
        for (int i = 0; i < 1000 && ok; ++i)
            if (!contains(first, firstMove))
                ok = false;
    });
    for (int i = 0; i < 16 && ok; ++i)
        if (second.read_book("no_book").is_not_ok()
            || second.read_book(secondPath.u8string()).is_not_ok())
            ok = false;
    reader.join();
    return ok && contains(first, firstMove) && contains(second, secondMove);
}
#endif // HASH_KEY_BITS == 64

void set_option(IEngine& engine, const std::string& name, const std::string& value) {
    if (!engine.get_options().count(name)) {
        std::cerr << "dual engine test option not found: " << name << '\n';
        std::exit(EXIT_FAILURE);
    }
    std::istringstream args("name " + name + " value " + value);
    engine.get_options().setoption(args);
}

bool test_engine_option_files(IEngine& alpha, IEngine& fukaura) {
    const auto root = std::filesystem::temp_directory_path()
                    / ("yane-options-smoke-" + std::to_string(
                         std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path root;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(root, error); }
    } cleanup{root};
    const auto alphaDir = root / "alpha";
    const auto fukauraDir = root / "fukaura";
    std::filesystem::create_directories(alphaDir);
    std::filesystem::create_directories(fukauraDir);
    {
        std::ofstream alphaFile(alphaDir / "eval_options.txt");
        std::ofstream fukauraFile(fukauraDir / "eval_options.txt");
        alphaFile << "BookMoves 9\n";
        fukauraFile << "BookMoves 13\n";
        if (!alphaFile || !fukauraFile)
            return false;
    }

    set_option(alpha, "EvalDir", alphaDir.u8string());
    alpha.read_option_files();
    if (int(alpha.get_options()["BookMoves"]) != 9
        || int(fukaura.get_options()["BookMoves"]) != 16)
        return false;

    set_option(fukaura, "EvalDir", fukauraDir.u8string());
    fukaura.read_option_files();
    set_option(fukaura, "BookMoves", "7"); // ファイルで固定された値は変更されない。
    return int(alpha.get_options()["BookMoves"]) == 9
        && int(fukaura.get_options()["BookMoves"]) == 13;
}

void configure_engines(IEngine& alpha, IEngine& fukaura, const char* evalDir,
                       const std::filesystem::path& model, bool pvMate) {
    set_option(alpha, "EvalDir", evalDir);
    set_option(alpha, "Threads", "2");
    set_option(alpha, "USI_Hash", "16");
    set_option(alpha, "BookFile", "no_book");
    set_option(fukaura, "EvalDir", model.parent_path().u8string());
    set_option(fukaura, "DNN_Model", model.filename().u8string());
    set_option(fukaura, "BookFile", "no_book");
    set_option(fukaura, "UCT_Threads", "2");
    set_option(fukaura, "DNN_Batch_Size", "1");
    set_option(fukaura, "UCT_NodeLimit", "100000");
    set_option(fukaura, "PV_Mate_Search_Threads", pvMate ? "1" : "0");
    set_option(fukaura, "PV_Mate_Search_Nodes", "10000");
    set_option(fukaura, "LeafDfpnNodesLimit", "0");
}

// 一方の時間管理でrtimeの乱数を進めても、もう一方には影響しない。
bool test_independent_rtime(const OptionsMap& options) {
    Search::LimitsType limits;
    limits.rtime = 1000;
    limits.startTime = now();
    TimeManagement first;
    first.init(limits, BLACK, 1, options, 512);
    TimeManagement second = first;
    TimeManagement reference = first;
    for (int i = 0; i < 16; ++i) {
        first.init(limits, BLACK, 1, options, 512);
        second.init(limits, BLACK, 1, options, 512);
        reference.init(limits, BLACK, 1, options, 512);
        if (second.optimum() != reference.optimum()
            || second.optimum() < 1000 || second.optimum() >= 1500)
            return false;
    }
    return true;
}

// Engineの公開メソッドで置換表やスレッドを再設定した場合も、使用前に表を初期化する。
bool test_standard_tt_reset(const char* evalDir) {
    struct TestEngine : YaneuraOuEngine {
        int resizeCalls = 0;
        bool skipThreadResize = false;
        void set_tt_size(usize mb) override {
            ++resizeCalls;
            YaneuraOuEngine::set_tt_size(mb);
        }
        void resize_threads() override {
            if (!skipThreadResize)
                YaneuraOuEngine::resize_threads();
        }
    } engine;
    engine.add_options();
    set_option(engine, "EvalDir", evalDir);
    set_option(engine, "BookFile", "no_book");
    set_option(engine, "Threads", "1");
    set_option(engine, "USI_Hash", "1");
    // 評価関数読み込み前はWorkerを生成せず、isreadyまで保留する。
    engine.resize_threads();
    if (engine.get_network() != nullptr || engine.get_threads()->num_threads() != 0)
        return false;
    // スレッド生成前に直接確保した場合も、呼び出し側で初期化する。
    engine.set_tt_size(1);
    if (engine.get_hashfull() != 0)
        return false;
    engine.isready();
    if (engine.resizeCalls != 2)
        return false;
    if (engine.set_position(StartSFEN, {}))
        return false;

    const auto fillHash = [&] {
        Search::LimitsType limits;
        limits.infinite = 1;
        limits.startTime = now();
        engine.go(limits);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!engine.get_hashfull() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        engine.stop();
        engine.wait_for_search_finished();
        return engine.get_hashfull() > 0;
    };
    if (!fillHash())
        return false;
    engine.set_tt_size(1);
    if (engine.get_hashfull() != 0 || !fillHash())
        return false;
    engine.resize_threads();
    if (engine.resizeCalls != 4 || engine.get_hashfull() != 0 || !fillHash())
        return false;
    engine.set_tt_size(2);
    if (engine.get_hashfull() != 0 || !fillHash())
        return false;
    // 派生クラスがresize_threads()を独自実装しても、isreadyは表を初期化する。
    engine.skipThreadResize = true;
    engine.isready();
    return engine.get_hashfull() == 0;
}

// 一時的な受け渡し構造体を破棄した後も、各参照先はそのまま使える。
bool test_fukaura_shared_state() {
    Generic::ThreadPool threads;
    OptionsMap options;
    Search::UpdateContext updates;
    std::string root = StartSFEN;
    std::vector<Move> moves;
    Book::BookMoveSelector book;
    dlshogi::SearchOptions searchOptions;
    dlshogi::DlshogiSearcher searcher(
      dlshogi::DlshogiSharedState{threads, options, updates, root, moves, book, searchOptions});
    dlshogi::FukauraOuWorker worker(
      0, dlshogi::FukauraWorkerSharedState{searcher, threads, updates, root, moves});
    return &searcher.threads == &threads && &searcher.options == &options
        && &searcher.updates == &updates && &searcher.gameRootSfen == &root
        && &searcher.movesFromGameRoot == &moves && &searcher.book == &book
        && &searcher.search_options == &searchOptions && &worker.searcher == &searcher
        && &worker.threads == &threads && &worker.updates == &updates
        && &worker.gameRootSfen == &root && &worker.movesFromGameRoot == &moves
        && worker.nodes_searched() == 0;
}

#if HASH_KEY_BITS == 64
// 両Engineは異なる定跡を保持し、一方の読み直しは他方へ影響しない。
bool test_engine_books(const char* evalDir, const std::filesystem::path& model) {
    const auto root = std::filesystem::temp_directory_path()
                    / ("yane-engine-books-" + std::to_string(
                         std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path root;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(root, error); }
    } cleanup{root};
    std::error_code error;
    std::filesystem::create_directories(root / "first", error);
    if (error) return false;
    std::filesystem::create_directories(root / "second", error);
    if (error) return false;

    Position pos;
    pos.set_hirate();
    Book::AperyBook::init();
    const auto key = Book::AperyBook::bookKey(pos);
    const auto writeBook = [&](const std::filesystem::path& dir, const char* move) {
        const Book::AperyBookEntry entry{key, USIEngine::to_move16(move).to_u16(), 1, 0};
        std::ofstream file(dir / "book.bin", std::ios::binary);
        file.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
        return bool(file);
    };
    if (!writeBook(root / "first", "7g7f") || !writeBook(root / "second", "2g2f"))
        return false;

    YaneuraOuEngine alpha;
    dlshogi::FukauraOuEngine fukaura;
    alpha.add_options();
    fukaura.add_options();
    {
        // Searcherは大きなmutex配列を持つので、二つ目はヒープに置く。
        auto other = std::make_unique<dlshogi::FukauraOuEngine>();
        other->add_options();
        set_option(fukaura, "Eval_Coef", "351");
        set_option(*other, "Eval_Coef", "429");
        if (fukaura.searcher.search_options.eval_coef != 351
            || other->searcher.search_options.eval_coef != 429)
            return false;
    }
    set_option(fukaura, "Eval_Coef", "285");
    if (fukaura.searcher.search_options.eval_coef != 285)
        return false;
    configure_engines(alpha, fukaura, evalDir, model, false);
    set_option(alpha, "BookDir", (root / "first").u8string());
    set_option(fukaura, "BookDir", (root / "second").u8string());
    set_option(alpha, "BookFile", "book.bin");
    set_option(fukaura, "BookFile", "book.bin");
    std::string alphaMove, fukauraMove;
    alpha.set_on_bestmove([&](std::string_view move, std::string_view) { alphaMove = move; });
    fukaura.set_on_bestmove([&](std::string_view move, std::string_view) { fukauraMove = move; });
    alpha.isready();
    fukaura.isready();

    const auto searchBoth = [&] {
        if (alpha.set_position(StartSFEN, {}) || fukaura.set_position(StartSFEN, {}))
            return false;
        Search::LimitsType limits;
        limits.nodes = 4;
        limits.startTime = now();
        alpha.go(limits);
        fukaura.go(limits);
        alpha.wait_for_search_finished();
        fukaura.wait_for_search_finished();
        return true;
    };
    if (!searchBoth() || alphaMove != "7g7f" || fukauraMove != "2g2f")
        return false;
    set_option(fukaura, "BookDir", (root / "first").u8string());
    fukaura.isready();
    return searchBoth() && alphaMove == "7g7f" && fukauraMove == "7g7f";
}
#endif // HASH_KEY_BITS == 64

// USIEngineを作らずに組み込む場合、不要な通知先は登録しなくてよい。
bool test_direct_engines(const char* evalDir, const std::filesystem::path& model) {
    YaneuraOuEngine alpha;
    dlshogi::FukauraOuEngine fukaura;
    alpha.add_options();
    fukaura.add_options();
    configure_engines(alpha, fukaura, evalDir, model, false);
    alpha.isready();
    fukaura.isready();
    if (fukaura.get_generic_threads()->nodes_searched() != 0)
        return false;
    if (alpha.set_position(StartSFEN, {}) || fukaura.set_position(StartSFEN, {}))
        return false;

    Search::LimitsType limits;
    limits.nodes = 20;
    limits.startTime = now();
    alpha.go(limits);
    alpha.wait_for_search_finished();
    limits.startTime = now();
    fukaura.go(limits);
    fukaura.wait_for_search_finished();
    if (!fukaura.get_generic_threads()->nodes_searched()
        || fukaura.get_generic_threads()->nodes_searched() != fukaura.searcher.search_limits.nodes_searched.load())
        return false;

    // 開始通知を待たせ、次のgoが戻った時点で前回のカウンターが残っていないか確認する。
    std::atomic_bool startEntered{false}, allowStart{false};
    fukaura.set_on_start([&] {
        startEntered = true;
        while (!allowStart)
            std::this_thread::yield();
    });
    Search::LimitsType pending;
    pending.infinite = 1;
    pending.startTime = now();
    fukaura.go(pending);
    const auto startDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!startEntered && std::chrono::steady_clock::now() < startDeadline)
        std::this_thread::yield();
    const bool started = startEntered;
    const auto nodesBeforeStart = fukaura.get_generic_threads()->nodes_searched();
    allowStart = true;
    fukaura.stop();
    fukaura.wait_for_search_finished();
    fukaura.set_on_start([] {});
    if (!started || nodesBeforeStart != 0)
        return false;

    std::atomic<int> results{0};
    alpha.set_on_bestmove([&](std::string_view, std::string_view) { ++results; });
    fukaura.set_on_bestmove([&](std::string_view, std::string_view) { ++results; });
    limits.startTime = now();
    alpha.go(limits);
    alpha.wait_for_search_finished();
    limits.startTime = now();
    fukaura.go(limits);
    fukaura.wait_for_search_finished();
    if (results != 2)
        return false;

    // 一方のbestmoveを抑制しても、もう一方の通知先には影響しない。
    alpha.set_bestmove_suppressed(true);
    limits.startTime = now();
    alpha.go(limits);
    alpha.wait_for_search_finished();
    limits.startTime = now();
    fukaura.go(limits);
    fukaura.wait_for_search_finished();
    if (results != 3)
        return false;
    alpha.set_bestmove_suppressed(false);
    limits.startTime = now();
    alpha.go(limits);
    alpha.wait_for_search_finished();
    if (results != 4)
        return false;

    // ponder切り替えと同様に、探索中に抑制して停止後に解除する。
    for (IEngine* engine : {static_cast<IEngine*>(&alpha), static_cast<IEngine*>(&fukaura)}) {
        Search::LimitsType infinite;
        infinite.infinite = 1;
        infinite.startTime = now();
        engine->go(infinite);
        engine->set_bestmove_suppressed(true);
        engine->stop();
        engine->wait_for_search_finished();
        engine->set_bestmove_suppressed(false);
    }
    if (results != 4)
        return false;
    limits.startTime = now();
    fukaura.go(limits);
    fukaura.wait_for_search_finished();
    return results == 5;
}

bool test_qsearch_psv(YaneuraOuEngine& engine) {
    const auto prefix = std::filesystem::temp_directory_path()
                      / ("yane-qsearch-smoke-" + std::to_string(
                           std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto input = prefix.string() + ".input.psv";
    const auto output = prefix.string() + ".output.psv";
    const auto linked = prefix.string() + ".linked.psv";
    struct Cleanup {
        std::string input, output, linked;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove(input, error);
            std::filesystem::remove(output, error);
            std::filesystem::remove(linked, error);
        }
    } cleanup{input, output, linked};

    Position pos;
    pos.set_hirate();
    PsvRecord record{};
    pos.sfen_pack(record.sfen);
    record.gamePly = pos.game_ply();
    {
        std::ofstream file(input, std::ios::binary);
        for (int i = 0; i < 8; ++i)
            file.write(reinterpret_cast<const char*>(&record), sizeof(record));
        if (!file)
            return false;
    }

    std::string message;
    const auto inputPath = std::filesystem::path(input);
    const auto alternate = (inputPath.parent_path() / "." / inputPath.filename()).string();
    const auto originalSize = std::filesystem::file_size(input);
    if (engine.qsearch_psv(input, alternate, 2, message)
        || message != "input and output path must be different."
        || std::filesystem::file_size(input) != originalSize) {
        std::cerr << "qsearch_psv accepted an alternate input path\n";
        return false;
    }
    std::error_code error;
    std::filesystem::create_hard_link(input, linked, error);
    if (!error && (engine.qsearch_psv(input, linked, 2, message)
                   || message != "input and output path must be different."
                   || std::filesystem::file_size(input) != originalSize)) {
        std::cerr << "qsearch_psv accepted a hard link to its input\n";
        return false;
    }

    if (!engine.qsearch_psv(input, output, 2, message)
        || message.find("records=8 ") == std::string::npos
        || message.find("workers=2") == std::string::npos) {
        std::cerr << "qsearch_psv failed: " << message << '\n';
        return false;
    }
    std::ifstream file(output, std::ios::binary);
    for (int i = 0; i < 8; ++i) {
        if (!file.read(reinterpret_cast<char*>(&record), sizeof(record))
            || pos.set_from_packed_sfen(record.sfen, false, record.gamePly))
            return false;
    }
    return file.peek() == std::ifstream::traits_type::eof();
}

// ふかうら王を先に破棄しても、通常探索が独立して動き続ける。
bool test_reverse_destruction(const char* evalDir, const std::filesystem::path& model,
                              bool pvMate) {
    std::atomic<int> alphaResults{0}, fukauraResults{0};
    auto alpha = std::make_unique<YaneuraOuEngine>();
    auto fukaura = std::make_unique<dlshogi::FukauraOuEngine>();
    USIEngine alphaUsi(*alpha);
    auto fukauraUsi = std::make_unique<USIEngine>(*fukaura);
    configure_engines(*alpha, *fukaura, evalDir, model, pvMate);
    alpha->set_on_bestmove([&](std::string_view, std::string_view) { ++alphaResults; });
    fukaura->set_on_bestmove([&](std::string_view, std::string_view) { ++fukauraResults; });
    alpha->isready();
    fukaura->isready();
    if (alpha->set_position(StartSFEN, {}) || fukaura->set_position(StartSFEN, {}))
        return false;

    Search::LimitsType limits;
    limits.infinite = 1;
    limits.startTime = now();
    alpha->go(limits);
    fukaura->go(limits);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((!alpha->get_threads()->nodes_searched() || !fukaura->get_generic_threads()->nodes_searched())
           && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!alpha->get_threads()->nodes_searched() || !fukaura->get_generic_threads()->nodes_searched())
        return false;

    fukauraUsi.reset();
    fukaura.reset();
    const auto before = alpha->get_threads()->nodes_searched();
    const auto progressDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (alpha->get_threads()->nodes_searched() <= before
           && std::chrono::steady_clock::now() < progressDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const bool continued = alpha->get_threads()->nodes_searched() > before;
    alpha->stop();
    alpha->wait_for_search_finished();
    return continued && alphaResults == 1 && fukauraResults == 1;
}

bool has_split_binding(const YaneuraOuEngine& engine) {
    const auto counts = engine.get_bound_thread_count_by_numa_node();
    if (counts.size() == 2 && counts[0].first == 1 && counts[1].first == 1)
        return true;
    std::cerr << "unexpected NUMA thread binding:";
    for (const auto& count : counts)
        std::cerr << ' ' << count.first << '/' << count.second;
    std::cerr << '\n';
    return false;
}

bool split_network_matches(const YaneuraOuEngine& engine, usize expectedHash) {
    const auto& network = engine.get_network_storage();
    const auto statuses = network.get_status_and_errors();
    if (statuses.size() != 2) {
        std::cerr << "expected two network replicas, got " << statuses.size() << '\n';
        return false;
    }
    for (NumaIndex index = 0; index < statuses.size(); ++index) {
        if (statuses[index].first == SystemWideSharedConstantAllocationStatus::NoAllocation) {
            std::cerr << "network replica " << index << " was not initialized";
            if (statuses[index].second)
                std::cerr << ": " << *statuses[index].second;
            std::cerr << '\n';
            return false;
        }
        const auto actualHash = network[NumaReplicatedAccessToken(index)].get_content_hash();
        if (actualHash != expectedHash) {
            std::cerr << "network replica " << index << " has hash " << actualHash
                      << ", expected " << expectedHash << '\n';
            return false;
        }
    }
    return true;
}
}

int main(int argc, char** argv) {
    bool pvMate = false;
    bool checkOptionFiles = false;
    const char* reloadEval = nullptr;
    const char* splitNuma = nullptr;
    if (argc < 3) {
        std::cerr << "usage: dual-engine-smoke SFNN_DIR MODEL_ONNX [--pv-mate] "
                     "[--reload-eval DIR] [--split-numa POLICY] [--check-option-files]\n";
        return 2;
    }
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--pv-mate" && !pvMate)
            pvMate = true;
        else if (std::string(argv[i]) == "--check-option-files" && !checkOptionFiles)
            checkOptionFiles = true;
        else if (std::string(argv[i]) == "--reload-eval" && !reloadEval && i + 1 < argc)
            reloadEval = argv[++i];
        else if (std::string(argv[i]) == "--split-numa" && !splitNuma && i + 1 < argc)
            splitNuma = argv[++i];
        else {
            std::cerr << "invalid dual-engine-smoke argument: " << argv[i] << '\n';
            return 2;
        }
    }
    if (splitNuma && !reloadEval) {
        std::cerr << "--split-numa requires --reload-eval\n";
        return 2;
    }
    CommandLine::g.set_arg(argc, argv);
    Bitboards::init();
    Attacks::init();
    Position::init();

    if (!test_standard_tt_reset(argv[1])) {
        std::cerr << "standard engine did not clear the resized hash\n";
        return 1;
    }

    if (!test_fukaura_shared_state()) {
        std::cerr << "FukauraOu shared-state references were not retained correctly\n";
        return 1;
    }

    if (!test_direct_engines(argv[1], std::filesystem::absolute(path_from_utf8(argv[2])))) {
        std::cerr << "direct engine use without USI callbacks failed\n";
        return 1;
    }

#if defined(USE_POLICY_BOOK)
    if (!test_policy_book_move_format()) {
        std::cerr << "PolicyBook accepted malformed moves\n";
        return 1;
    }
#endif // defined(USE_POLICY_BOOK)

#if HASH_KEY_BITS == 64
    if (!test_apery_book_instances()) {
        std::cerr << "Apery book instances interfered with each other\n";
        return 1;
    }
    if (!test_engine_books(argv[1], std::filesystem::absolute(path_from_utf8(argv[2])))) {
        std::cerr << "engine book ownership or reloading failed\n";
        return 1;
    }
#endif // HASH_KEY_BITS == 64

    auto alphaOwner = std::make_unique<YaneuraOuEngine>();
    auto& alphaBeta = *alphaOwner;
    auto fukauraOwner = std::make_unique<dlshogi::FukauraOuEngine>();
    auto& fukaura = *fukauraOwner;
    auto alphaUsi = std::make_unique<USIEngine>(alphaBeta);
    auto fukauraUsi = std::make_unique<USIEngine>(fukaura);

    if (alphaBeta.get_eval_name() != "SFNN" || fukaura.get_eval_name() != "ORT_CPU-DL"
        || config_info().find("SFNN + DEEP") == std::string::npos) {
        std::cerr << "dual engine evaluation names are incorrect\n";
        return 1;
    }

    if (checkOptionFiles && !test_engine_option_files(alphaBeta, fukaura)) {
        std::cerr << "engine option files were not applied independently\n";
        return 1;
    }

    if (alphaBeta.get_network() != nullptr) {
        std::cerr << "standard engine exposed a network before initialization\n";
        return 1;
    }
    if (alphaBeta.get_hashfull() != 0 || alphaBeta.get_hashfull(999) != 0) {
        std::cerr << "standard engine reported a nonempty hash before initialization\n";
        return 1;
    }
    if (alphaBeta.evaluate() != VALUE_NONE) {
        std::cerr << "standard engine evaluated a position before initialization\n";
        return 1;
    }
    std::string earlyQsearchMessage;
    if (alphaBeta.qsearch_psv("input.psv", "output.psv", 0, earlyQsearchMessage)
        || earlyQsearchMessage != "qsearch_psv requires isready.") {
        std::cerr << "qsearch_psv did not reject an uninitialized engine\n";
        return 1;
    }
    for (const auto* terminal : {"resign", "win"}) {
        if (!alphaBeta.set_position(StartSFEN, {terminal})) {
            std::cerr << "terminal move was accepted in a position history\n";
            return 1;
        }
    }
    for (const auto* malformed : {"7g7fx", "7g7fgarbage"}) {
        if (!alphaBeta.set_position(StartSFEN, {malformed})) {
            std::cerr << "malformed move was accepted in a position history\n";
            return 1;
        }
    }
    if (alphaBeta.set_position(StartSFEN, {"pass"})
        || alphaBeta.get_position().side_to_move() != WHITE
        || !alphaBeta.set_position("4k4/9/9/9/9/9/4R4/9/4K4 w - 1", {"pass"})
        || alphaBeta.set_position(StartSFEN, {})) {
        std::cerr << "null-move position handling failed\n";
        return 1;
    }

    if (alphaBeta.thread_allocation_information_as_string() != "Using 0 thread") {
        std::cerr << "standard engine reported threads before initialization\n";
        return 1;
    }

    const auto model = std::filesystem::absolute(path_from_utf8(argv[2]));
    if (int(alphaBeta.get_options()["NetworkDelay"]) != 120
        || int(alphaBeta.get_options()["NetworkDelay2"]) != 1120
        || int(fukaura.get_options()["NetworkDelay"]) != 400
        || int(fukaura.get_options()["NetworkDelay2"]) != 1400) {
        std::cerr << "dual engine time defaults are incorrect\n";
        return 1;
    }
    set_option(alphaBeta, "NumaPolicy", "system");
    configure_engines(alphaBeta, fukaura, argv[1], model, pvMate);

    if (!test_independent_rtime(alphaBeta.get_options())) {
        std::cerr << "rtime random state is not independent\n";
        return 1;
    }

    std::atomic<int> alphaResults{0}, fukauraResults{0}, fukauraStarts{0};
    std::atomic<bool> fukauraStartOrder{true};
    alphaBeta.set_on_bestmove([&](std::string_view, std::string_view) { ++alphaResults; });
    fukaura.set_on_start([&]() { ++fukauraStarts; });
    fukaura.set_on_bestmove([&](std::string_view, std::string_view) {
        if (fukauraStarts.load() != fukauraResults.load() + 1)
            fukauraStartOrder = false;
        ++fukauraResults;
    });
    if (alphaBeta.set_position(StartSFEN, {"7g7f"})) {
        std::cerr << "could not prepare standard engine position before initialization\n";
        return 1;
    }
    alphaBeta.isready();
    fukaura.isready();

    if (alphaBeta.sfen() != StartSFEN
        || alphaBeta.position_history_as_usi() != "position sfen " + std::string(StartSFEN)) {
        std::cerr << "standard engine retained old history after initialization\n";
        return 1;
    }

    if (alphaBeta.get_hashfull() != 0) {
        std::cerr << "standard engine hash was not empty after initialization\n";
        return 1;
    }

    // 探索本体を直接初期化する場合も、スレッド数0では既存のプールを変更しない。
    fukaura.searcher.InitGPU("", "", {}, 1);
    if (fukaura.get_generic_threads()->num_threads() != 3) {
        std::cerr << "zero-thread GPU setup changed the FukauraOu pool\n";
        return 1;
    }

    // 通常探索中にふかうら王を無効化・復旧しても、通常探索は継続する。
    Search::LimitsType independentLimits;
    independentLimits.infinite = 1;
    independentLimits.startTime = now();
    alphaBeta.go(independentLimits);
    const auto independentDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!alphaBeta.get_threads()->nodes_searched()
           && std::chrono::steady_clock::now() < independentDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!alphaBeta.get_threads()->nodes_searched()) {
        std::cerr << "standard engine did not start before the FukauraOu test\n";
        return 1;
    }
    const auto independentNodes = alphaBeta.get_threads()->nodes_searched();

    // スレッド数0の設定では他のエンジンを終了させず、修正後に再開できる。
    set_option(fukaura, "UCT_Threads", "0");
    fukaura.isready();
    if (fukaura.get_generic_threads()->num_threads() != 0 || alphaBeta.get_threads()->num_threads() != 2) {
        std::cerr << "zero-thread FukauraOu initialization left incorrect pools\n";
        return 1;
    }
    Search::LimitsType noWorkerLimits;
    noWorkerLimits.depth = 1;
    noWorkerLimits.startTime = now();
    fukaura.go(noWorkerLimits);
    if (fukauraStarts != 1 || fukauraResults != 1 || !fukauraStartOrder) {
        std::cerr << "FukauraOu did not report an unavailable search\n";
        return 1;
    }
    noWorkerLimits.infinite = 1;
    fukaura.go(noWorkerLimits);
    if (fukauraStarts != 2 || fukauraResults != 1) {
        std::cerr << "unavailable infinite search ended before stop\n";
        return 1;
    }
    std::atomic_bool waitStarted{false}, waitFinished{false};
    std::thread noWorkerWaiter([&] {
        waitStarted = true;
        fukaura.wait_for_search_finished();
        waitFinished = true;
    });
    while (!waitStarted)
        std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const bool waitReturnedEarly = waitFinished;
    fukaura.stop();
    noWorkerWaiter.join();
    if (waitReturnedEarly || !waitFinished || fukauraResults != 2 || !fukauraStartOrder)
        return 1;
    noWorkerLimits.infinite = 0;
    noWorkerLimits.ponderMode = true;
    fukaura.go(noWorkerLimits);
    if (fukauraStarts != 3 || fukauraResults != 2) {
        std::cerr << "unavailable ponder ended before ponderhit\n";
        return 1;
    }
    fukaura.set_ponderhit(false);
    fukaura.wait_for_search_finished();
    if (fukauraResults != 3 || !fukauraStartOrder)
        return 1;
    noWorkerLimits.infinite = 1;
    noWorkerLimits.ponderMode = true;
    fukaura.go(noWorkerLimits);
    fukaura.set_ponderhit(false);
    if (fukauraStarts != 4 || fukauraResults != 3) {
        std::cerr << "unavailable infinite ponder ended before stop\n";
        return 1;
    }
    fukaura.stop();
    fukaura.wait_for_search_finished();
    if (fukauraResults != 4 || !fukauraStartOrder)
        return 1;
    fukauraStarts = fukauraResults = 0;
    set_option(fukaura, "UCT_Threads", "2");
    fukaura.isready();
    if (fukaura.get_generic_threads()->num_threads() != 3) {
        std::cerr << "FukauraOu did not recover after restoring its thread count\n";
        return 1;
    }
    // モデルが見つからない場合も、通常探索を続けたまま設定を修正できる。
    set_option(fukaura, "DNN_Model", model.filename().u8string() + ".missing");
    fukaura.isready();
    if (fukaura.get_generic_threads()->num_threads() != 0) {
        std::cerr << "missing FukauraOu model left the previous workers active\n";
        return 1;
    }
    noWorkerLimits.infinite = 0;
    noWorkerLimits.ponderMode = false;
    fukaura.go(noWorkerLimits);
    if (fukauraStarts != 1 || fukauraResults != 1 || !fukauraStartOrder) {
        std::cerr << "FukauraOu did not report the missing model\n";
        return 1;
    }
    fukauraStarts = fukauraResults = 0;
    set_option(fukaura, "DNN_Model", model.filename().u8string());
    fukaura.isready();
    if (fukaura.get_generic_threads()->num_threads() != 3) {
        std::cerr << "FukauraOu did not recover after restoring its model\n";
        return 1;
    }
    const auto independentProgressDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (alphaBeta.get_threads()->nodes_searched() <= independentNodes
           && std::chrono::steady_clock::now() < independentProgressDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool alphaContinued = alphaBeta.get_threads()->nodes_searched() > independentNodes;
    alphaBeta.stop();
    alphaBeta.wait_for_search_finished();
    if (!alphaContinued || alphaResults != 1) {
        std::cerr << "standard engine did not continue during FukauraOu recovery\n";
        return 1;
    }
    alphaResults = 0;

    if (fukaura.set_position(StartSFEN, {"2g2f"})
        || !fukaura.set_position(StartSFEN, {"7g7f", "invalid"})
        || fukaura.position_history_as_usi() != "position sfen " + std::string(StartSFEN) + " moves 7g7f"
        || fukaura.get_position().side_to_move() != WHITE) {
        std::cerr << "FukauraOu position and history disagree after an invalid move\n";
        return 1;
    }

    const std::string checkedSfen = "4k4/9/9/9/9/9/4R4/9/4K4 w - 1";
    if (!fukaura.set_position(checkedSfen, {"pass"})
        || fukaura.position_history_as_usi() != "position sfen " + checkedSfen
        || fukaura.get_position().side_to_move() != WHITE) {
        std::cerr << "FukauraOu position and history disagree after a rejected null move\n";
        return 1;
    }

    if (fukaura.set_position(StartSFEN, {"7g7f"}) || fukaura.flip()
        || fukaura.position_history_as_usi() != "position sfen " + fukaura.sfen()) {
        std::cerr << "FukauraOu retained the old position history after flip\n";
        return 1;
    }
    Search::LimitsType flippedLimits;
    flippedLimits.nodes = 1;
    flippedLimits.startTime = now();
    fukaura.go(flippedLimits);
    fukaura.wait_for_search_finished();
    if (fukauraStarts != 1 || fukauraResults != 1 || !fukauraStartOrder) {
        std::cerr << "FukauraOu did not finish the flipped-position search\n";
        return 1;
    }
    fukauraStarts = fukauraResults = 0;

    if (alphaBeta.set_position("4k4/9/9/9/9/9/9/9/9 b - 1", {})
        || alphaBeta.evaluate() != VALUE_NONE
        || alphaBeta.set_position(StartSFEN, {})) {
        std::cerr << "standard engine did not handle a position with one king\n";
        return 1;
    }

    usize originalHash = 0, replacementHash = 0;
    if (reloadEval) {
        originalHash = alphaBeta.get_network()->get_content_hash();
        set_option(alphaBeta, "EvalDir", reloadEval);
        if (!alphaBeta.get_network() || alphaBeta.get_network()->get_content_hash() != originalHash) {
            std::cerr << "setting EvalDir unexpectedly replaced the loaded network\n";
            return 1;
        }
        if (splitNuma)
            set_option(alphaBeta, "NumaPolicy", splitNuma);
        alphaBeta.isready();
        replacementHash = alphaBeta.get_network()->get_content_hash();
        if (replacementHash == originalHash
            || (splitNuma && (!has_split_binding(alphaBeta)
                              || !split_network_matches(alphaBeta, replacementHash)))
            || alphaBeta.set_position(StartSFEN, {})) {
            std::cerr << "replacement network was not loaded\n";
            return 1;
        }
        Search::LimitsType reloadLimits;
        reloadLimits.depth = 1;
        reloadLimits.startTime = now();
        alphaBeta.go(reloadLimits);
        alphaBeta.wait_for_search_finished();
        if (alphaResults != 1) {
            std::cerr << "search with replacement network did not finish\n";
            return 1;
        }
        set_option(alphaBeta, "EvalDir", argv[1]);
        if (splitNuma)
            set_option(alphaBeta, "NumaPolicy", "system");
        alphaBeta.isready();
        if (alphaBeta.get_network()->get_content_hash() != originalHash) {
            std::cerr << "original network was not restored\n";
            return 1;
        }
        alphaResults = 0;
    }

    // スレッド再生成ではStockfishと同様に探索マネージャーも初期化される。
    auto* manager = alphaBeta.get_threads()->main_manager();
    manager->bestPreviousScore = Value(123);
    manager->bestPreviousAverageScore = Value(456);
    manager->previousTimeReduction = 0.25;
    manager->lastGamePly = 42;
    manager->callsCnt = 7;
    alphaBeta.resize_threads();
    manager = alphaBeta.get_threads()->main_manager();
    if (manager->bestPreviousScore != VALUE_INFINITE
        || manager->bestPreviousAverageScore != VALUE_INFINITE
        || manager->previousTimeReduction != 0.85 || manager->lastGamePly != 0
        || manager->callsCnt != 0) {
        std::cerr << "thread resize did not reset the search manager\n";
        return 1;
    }

    if (!test_qsearch_psv(alphaBeta)) {
        std::cerr << "qsearch_psv smoke test failed\n";
        return 1;
    }

    if (alphaBeta.thread_allocation_information_as_string().find("Using 2 threads") != 0) {
        std::cerr << "standard engine reported the wrong thread count\n";
        return 1;
    }
    const auto boundCounts = alphaBeta.get_bound_thread_count_by_numa_node();
    usize boundTotal = 0;
    for (const auto& count : boundCounts)
        boundTotal += count.first;
    if (boundTotal != 2 || alphaBeta.thread_binding_information_as_string().empty()) {
        std::cerr << "standard engine reported incorrect NUMA binding\n";
        return 1;
    }

    IEngine& fukauraEngine = fukaura;
    IEngine& alphaEngine = alphaBeta;
    if (alphaEngine.get_threads() == nullptr
        || std::as_const(alphaEngine).get_threads() != alphaEngine.get_threads()) {
        std::cerr << "standard engine pool is not exposed correctly\n";
        return 1;
    }
    if (alphaEngine.get_network() != &*alphaBeta.get_network_storage() || fukauraEngine.get_network()) {
        std::cerr << "engine network ownership is not exposed correctly\n";
        return 1;
    }
    if (alphaBeta.get_generic_threads() != nullptr) {
        std::cerr << "standard engine unexpectedly exposes a generic pool\n";
        return 1;
    }
    if (fukauraEngine.get_threads() != nullptr
        || std::as_const(fukauraEngine).get_threads() != nullptr
        || fukauraEngine.get_generic_threads() != fukaura.get_generic_threads()
        || fukauraEngine.get_generic_threads()->num_threads() != 3
        || std::as_const(fukauraEngine).get_generic_threads() != fukaura.get_generic_threads()) {
        std::cerr << "generic FukauraOu pool is not exposed correctly\n";
        return 1;
    }

    for (int round = 0; round < 2; ++round) {
        const std::vector<std::string> alphaMoves = round ? std::vector<std::string>{"7g7f"}
                                                          : std::vector<std::string>{};
        const std::vector<std::string> fukauraMoves = round ? std::vector<std::string>{"2g2f"}
                                                            : std::vector<std::string>{};
        if (alphaBeta.set_position(StartSFEN, alphaMoves) || fukaura.set_position(StartSFEN, fukauraMoves)) {
            std::cerr << "failed to set the initial position\n";
            return 1;
        }

        Search::LimitsType alphaLimits, fukauraLimits;
        alphaLimits.infinite = fukauraLimits.infinite = 1;
        alphaLimits.startTime = fukauraLimits.startTime = now();
        alphaBeta.go(alphaLimits);
        fukaura.go(fukauraLimits);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while ((alphaBeta.get_threads()->nodes_searched() == 0
                || fukaura.get_generic_threads()->nodes_searched() == 0)
               && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const bool bothSearched = alphaBeta.get_threads()->nodes_searched() != 0
                               && fukaura.get_generic_threads()->nodes_searched() != 0;

        if (round == 0) {
            alphaBeta.stop();
            alphaBeta.wait_for_search_finished();
        } else {
            fukaura.stop();
            fukaura.wait_for_search_finished();
        }
        const auto currentNodes = [&]() -> u64 {
            return round == 0 ? fukaura.get_generic_threads()->nodes_searched()
                              : alphaBeta.get_threads()->nodes_searched();
        };
        const auto before = currentNodes();
        const auto progressDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (currentNodes() <= before && std::chrono::steady_clock::now() < progressDeadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const bool otherContinued = currentNodes() > before;

        // 停止したエンジンを再初期化しても、もう一方の探索は継続する。
        const auto beforeReady = currentNodes();
        if (round == 0) {
            // ふかうら王が探索中のまま、通常探索の評価関数も切り替える。
            if (reloadEval)
                set_option(alphaBeta, "EvalDir", reloadEval);
            if (splitNuma)
                set_option(alphaBeta, "NumaPolicy", splitNuma);
            alphaBeta.isready();
        } else {
            if (pvMate) {
                // 実行済みのPV詰み探索を破棄し、異なる数で再生成する。
                set_option(fukaura, "PV_Mate_Search_Threads", "2");
                set_option(fukaura, "PV_Mate_Search_Nodes", "12000");
            }
            fukaura.isready();
        }
        const auto readyDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (currentNodes() <= beforeReady && std::chrono::steady_clock::now() < readyDeadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const bool otherContinuedAfterReady = currentNodes() > beforeReady;

        alphaBeta.stop();
        fukaura.stop();
        alphaBeta.wait_for_search_finished();
        fukaura.wait_for_search_finished();

        if (!bothSearched || !otherContinued || !otherContinuedAfterReady
            || alphaResults != round + 1 || fukauraResults != round + 1
            || (round == 0 && splitNuma
                && (!has_split_binding(alphaBeta)
                    || !split_network_matches(alphaBeta, replacementHash)))
            || (round == 0 && reloadEval
                && alphaBeta.get_network()->get_content_hash() != replacementHash)) {
            std::cerr << "dual engine smoke failed: round=" << round << " both=" << bothSearched
                      << " independent=" << otherContinued
                      << " after ready=" << otherContinuedAfterReady << " results=" << alphaResults
                      << "," << fukauraResults << '\n';
            return 1;
        }
        if (round == 0 && reloadEval) {
            set_option(alphaBeta, "EvalDir", argv[1]);
            if (splitNuma)
                set_option(alphaBeta, "NumaPolicy", "system");
            alphaBeta.isready();
            if (alphaBeta.get_network()->get_content_hash() != originalHash) {
                std::cerr << "original network was not restored after concurrent reload\n";
                return 1;
            }
        }
    }

    if (splitNuma) {
        // ふかうら王の既存スレッド配置とNUMA設定は、isreadyまで一緒に保持する。
        set_option(fukaura, "NumaPolicy", splitNuma);
        fukaura.isready();
        const auto binding = fukaura.thread_binding_information_as_string();
        const auto config = fukaura.get_numa_config_as_string();
        if (fukaura.get_bound_thread_count_by_numa_node().size() != 2 || binding.empty()) {
            std::cerr << "FukauraOu did not bind threads to two NUMA nodes\n";
            return 1;
        }
        set_option(fukaura, "NumaPolicy", "none");
        if (fukaura.get_numa_config_as_string() != config
            || fukaura.thread_binding_information_as_string() != binding) {
            std::cerr << "FukauraOu changed its NUMA configuration before isready\n";
            return 1;
        }
        fukaura.isready();
        if (!fukaura.thread_binding_information_as_string().empty()) {
            std::cerr << "FukauraOu did not apply the unbound NUMA policy\n";
            return 1;
        }
    }

    if (pvMate) {
        // 待機中だけでなく、稼働中のPV詰み探索も破棄時に停止できる。
        dlshogi::PvMateSearcher activeSearcher(10000, &fukaura.searcher);
        activeSearcher.Stop(false);
        activeSearcher.Run();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    // ponderの探索が深さ上限に達しても、ponderhitまでは結果を返さない。
    const int beforePonder = alphaResults.load();
    Search::LimitsType ponderLimits;
    ponderLimits.ponderMode = true;
    ponderLimits.depth = 1;
    ponderLimits.startTime = now();
    alphaBeta.go(ponderLimits);
    const auto ponderDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!alphaBeta.get_threads()->nodes_searched() && std::chrono::steady_clock::now() < ponderDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool waitedForPonderhit = alphaBeta.get_threads()->nodes_searched() && alphaResults == beforePonder;
    alphaBeta.set_ponderhit(false);
    alphaBeta.wait_for_search_finished();
    if (!waitedForPonderhit || alphaResults != beforePonder + 1) {
        std::cerr << "standard engine did not handle ponderhit correctly\n";
        return 1;
    }

    // ponderhitせず停止した場合も、次の通常探索にponderフラグを持ち越さない。
    ponderLimits.startTime = now();
    alphaBeta.go(ponderLimits);
    const auto stopDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!alphaBeta.get_threads()->nodes_searched() && std::chrono::steady_clock::now() < stopDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    alphaBeta.stop();
    alphaBeta.wait_for_search_finished();
    if (alphaResults != beforePonder + 2) {
        std::cerr << "stopped ponder search did not finish\n";
        return 1;
    }

    Search::LimitsType normalLimits;
    normalLimits.depth = 1;
    normalLimits.startTime = now();
    alphaBeta.go(normalLimits);
    alphaBeta.wait_for_search_finished();
    if (alphaResults != beforePonder + 3) {
        std::cerr << "normal search did not finish after stopped ponder\n";
        return 1;
    }

    Search::LimitsType limits;
    limits.infinite = 1;
    limits.startTime = now();
    alphaBeta.go(limits);
    fukaura.go(limits);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((!alphaBeta.get_threads()->nodes_searched() || !fukaura.get_generic_threads()->nodes_searched())
           && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!alphaBeta.get_threads()->nodes_searched() || !fukaura.get_generic_threads()->nodes_searched()) {
        std::cerr << "engines did not begin the destruction test search\n";
        alphaBeta.stop();
        alphaBeta.wait_for_search_finished();
        fukaura.stop();
        fukaura.wait_for_search_finished();
        return 1;
    }
    // 探索中の破棄は停止を通知して待機し、Workerより先にEngineの状態を破棄しない。
    alphaUsi.reset();
    alphaOwner.reset();
    const auto before = fukaura.get_generic_threads()->nodes_searched();
    const auto progressDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (fukaura.get_generic_threads()->nodes_searched() <= before
           && std::chrono::steady_clock::now() < progressDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const bool continued = fukaura.get_generic_threads()->nodes_searched() > before;
    // ふかうら王も探索中のまま破棄し、Workerの終了を待てることを確認する。
    fukauraUsi.reset();
    fukauraOwner.reset();
    if (alphaResults != 6 || fukauraResults != 3 || fukauraStarts != fukauraResults
        || !fukauraStartOrder || !continued) {
        std::cerr << "search notifications or independent engine destruction failed\n";
        return 1;
    }
    if (!test_reverse_destruction(argv[1], model, pvMate)) {
        std::cerr << "standard search did not continue after FukauraOu destruction\n";
        return 1;
    }
    std::cout << "dual engine smoke passed\n";
    return 0;
}
