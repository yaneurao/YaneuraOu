#ifndef MISC_H_INCLUDED
#define MISC_H_INCLUDED

#if !STOCKFISH
#include "config.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>  // IWYU pragma: keep
// IWYU pragma: no_include <__exception/terminate.h>
#include <functional>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if !defined(NO_PREFETCH) && (defined(_MSC_VER) || defined(__INTEL_COMPILER))
    #include <immintrin.h>
#endif

#define stringify2(x) #x
#define stringify(x) stringify2(x)

namespace YaneuraOu {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u16 = std::uint16_t;
using u8  = std::uint8_t;

using i64 = std::int64_t;
using i32 = std::int32_t;
using i16 = std::int16_t;
using i8  = std::int8_t;

using usize = std::size_t;
using isize = std::ptrdiff_t;

#if defined(__GNUC__) && defined(IS_64BIT)
__extension__ using u128 = unsigned __int128;
__extension__ using i128 = signed __int128;
#endif

// --------------------
//     engine info
// --------------------

// エンジンのバージョン情報を返す。
std::string engine_version_info();

#if STOCKFISH
// to_uciがtrueならUCI応答用、falseなら起動時出力用の文字列を返す。
std::string engine_info(bool to_uci = false);
#else
// USI応答用のエンジン名・作者・バージョン・評価関数名を含む文字列を返す。
// やねうら王ではMultiEngineを採用しているため、起動直後にはエンジン名が確定しない。
std::string engine_info(const std::string& engine_name,
                        const std::string& engine_author,
                        const std::string& engine_version,
                        const std::string& eval_name);
#endif

// 使用したコンパイラについての文字列を返す。
std::string compiler_info();

// --------------------
//    prefetch命令
// --------------------

// prefetch()は、与えられたアドレスのデータをキャッシュへ先読みするようCPUに指示する。
// ヒントなので実際の読み込みは保証されず、完了も待たない。

// Prefetch hint enums for explicit call-site control.
// 呼び出し側から読み書きと局所性のヒントを指定する。
enum class PrefetchRw {
    READ,
    WRITE
};

// NOTE: PrefetchLoc controls locality / cache level, not whether a prefetch
//       is issued. In particular, PrefetchLoc::NONE maps to a non-temporal /
//       lowest-locality prefetch (Intel: _MM_HINT_NTA, GCC/Clang: locality = 0)
//       and therefore still performs a prefetch. To completely disable
//       prefetching, define NO_PREFETCH so that prefetch() becomes a no-op.
// PrefetchLocは局所性・キャッシュ階層を指定するもので、発行の有無は指定しない。
// NONEも非一時的／最低局所性のヒントとしてプリフェッチを発行する。
// Intelでは_MM_HINT_NTA、GCC/Clangではlocality=0に対応する。
// 完全な無効化にはNO_PREFETCHを定義し、prefetch()を何もしない関数にする。
enum class PrefetchLoc {
    NONE,      // Non-temporal / no cache locality (still issues a prefetch)
               // 非一時的なアクセス。プリフェッチ自体は発行する。
    LOW,       // Low locality (e.g. T2 / L2)
               // 低い局所性。
    MODERATE,  // Moderate locality (e.g. T1 / L1)
               // 中程度の局所性。
    HIGH       // High locality (e.g. T0 / closest cache)
               // 高い局所性。
};

// Preloads the given address into cache. This is a non-blocking
// function that doesn't stall the CPU waiting for data to be loaded from memory,
// which can be quite slow.
// 指定アドレスのデータを事前にキャッシュへ読み込む。読み込み完了は待たない。
#ifdef NO_PREFETCH
template<PrefetchRw RW = PrefetchRw::READ, PrefetchLoc LOC = PrefetchLoc::HIGH>
void prefetch(const void*) {}
#elif defined(_MSC_VER) || defined(__INTEL_COMPILER)

constexpr int get_intel_hint(PrefetchRw rw, PrefetchLoc loc) {
    if (rw == PrefetchRw::WRITE)
    #ifdef _MM_HINT_ET0
        return _MM_HINT_ET0;
    #else
        // Fallback when write-prefetch hint is not available: use T0
        // 書き込み用のヒントが使えない場合はT0を使う。
        return _MM_HINT_T0;
    #endif
    switch (loc)
    {
    case PrefetchLoc::NONE :
        return _MM_HINT_NTA;
    case PrefetchLoc::LOW :
        return _MM_HINT_T2;
    case PrefetchLoc::MODERATE :
        return _MM_HINT_T1;
    case PrefetchLoc::HIGH :
        return _MM_HINT_T0;
    default :
        return _MM_HINT_T0;
    }
}

template<PrefetchRw RW = PrefetchRw::READ, PrefetchLoc LOC = PrefetchLoc::HIGH>
void prefetch(const void* addr) {
    _mm_prefetch(static_cast<const char*>(addr), get_intel_hint(RW, LOC));
}
#else
template<PrefetchRw RW = PrefetchRw::READ, PrefetchLoc LOC = PrefetchLoc::HIGH>
void prefetch(const void* addr) {
    __builtin_prefetch(addr, static_cast<int>(RW), static_cast<int>(LOC));
}
#endif

// --------------------
//  logger
// --------------------

// cin/coutの通常の入出力を維持しながら、ファイルへのログ記録を開始・終了する。
void start_logger(const std::filesystem::path& fname);

// "123"みたいな文字列を123のように数値型(usize)に変換する。
std::optional<usize> str_to_size_t(const std::string& s);

// ワイド文字列をUTF-8へ変換する。WindowsのUnicode起動引数で使用する。
std::string           utf8_from_wstring(std::wstring_view s);

// UTF-8のパスをOSのネイティブ形式へ変換する。
// WindowsではUTF-8として不正な場合にANSIコードページで再試行する。
std::filesystem::path path_from_utf8(const std::string& path);

// Reads the file as bytes.
// Returns std::nullopt if the file does not exist.

// ファイルをバイトとして読み込みます。
// ファイルを開けない場合は std::nullopt を返す。
// 相対パスはカレントディレクトリを基準に解決される。絶対パスも指定できる。

std::optional<std::string> read_file_to_string(const std::string& path);

// --------------------
//  統計情報
// --------------------

// slotごとに独立して統計を記録する。
// dbg_hit_on()はcondがtrueだった回数と呼び出し回数を記録し、condを返す。
// 平均・標準偏差・最大最小の記録関数は、観測したvalueをそのまま返す。
// dbg_correl_of()は2つの値を記録するが、戻り値はない。
bool dbg_hit_on(bool cond, int slot = 0);
i64  dbg_mean_of(i64 value, int slot = 0);
i64  dbg_stdev_of(i64 value, int slot = 0);
i64  dbg_extremes_of(i64 value, int slot = 0);
void dbg_correl_of(i64 value1, i64 value2, int slot = 0);

// 記録した統計情報をcerrに出力する。
// やねうら王探索中は約1秒ごと、benchでは終了時にも呼び出される。
void dbg_print();
void dbg_clear();

// --------------------
//  Time[ms] wrapper
// --------------------

// ms単位での時間計測しか必要ないのでこれをTimePoint型のように扱う。
using TimePoint = std::chrono::milliseconds::rep;  // A value in milliseconds
                                                 // ミリ秒単位の値。
static_assert(sizeof(TimePoint) == sizeof(i64), "TimePoint should be 64 bits");

// ms単位で現在時刻を返す
inline TimePoint now() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
    // 💡 持ち時間制御のテストなどで時間を10倍速く進める場合は、count()の結果に10を掛ける。
}



// sを文字列spで分割した文字列集合を返す。
// ※ Stockfishとの互換性のために用意。
inline std::vector<std::string_view> split(std::string_view s, std::string_view delimiter) {
    std::vector<std::string_view> res;

    if (s.empty())
        return res;

    usize begin = 0;
    for (;;)
    {
        const usize end = s.find(delimiter, begin);
        if (end == std::string_view::npos)
            break;

        res.emplace_back(s.substr(begin, end - begin));
        begin = end + delimiter.size();
    }

    res.emplace_back(s.substr(begin));

    return res;
}

// スペース相当文字列を削除する。⇨ NUMAの処理に必要
void remove_whitespace(std::string& s);

// スペース相当文字列かどうかを判定する。⇨ NUMAの処理に必要
bool is_whitespace(std::string_view s);

// --------------------
//  sync_cout/sync_endl
// --------------------

// Used to serialize access to std::cout
// to avoid multiple threads writing at the same time.

// スレッド排他しながらcoutに出力するために使う。
// 例)
// sync_cout << "bestmove " << m << sync_endl;
// のように用いる。

enum SyncCout {
	IO_LOCK,
	IO_UNLOCK
};
std::ostream& operator<<(std::ostream&, SyncCout);

#define sync_cout std::cout << IO_LOCK
#define sync_endl std::endl << IO_UNLOCK

// sync_cout / sync_endlと同等のlock～unlock。
void sync_cout_start();
void sync_cout_end();

// True if and only if the binary is compiled on a little-endian machine
// バイナリがlittle-endian環境向けにコンパイルされている場合に限りtrue。
static inline const u16  Le             = 1;
static inline const bool IsLittleEndian = *reinterpret_cast<const char*>(&Le) == 1;


#if STOCKFISH
// 📝 やねうら王では使っていない。

// std::swap is not constexpr until C++20
// std::swapがconstexprになるのはC++20以降。
template<typename T>
constexpr void swap_constexpr(T& a, T& b) {
    T tmp = a;
    a     = b;
    b     = tmp;
}
#endif

// --------------------
//      ValueList
// --------------------

//  最大サイズが固定長のvectorみたいなやつ。
template<typename T, usize MaxSize>
class ValueList {

   public:
    // 配列のsizeを返す。
    usize size() const { return size_; }
    // 配列のsizeをintで返す。
    int   ssize() const { return int(size_); }
    bool  empty() const { return size_ == 0; }
    void  clear() { size_ = 0; }
    void  push_back(const T& value) {
        assert(size_ < MaxSize);
        values_[size_++] = value;
    }
    // pushes back value if value < max
    // valueがmax未満のときだけ要素数を増やす。
    void push_back_if_lt(const T& value, const T& max) {
        assert(size_ < MaxSize);
        values_[size_] = value;
        size_ += value < max;
    }
    const T* begin() const { return values_; }
    const T* end() const { return values_ + size_; }
    const T& operator[](int index) const { return values_[index]; }
    // ⇨ ここの引数、どうせ大きな配列は確保しないのでsize_tではなくintで良い。

    // count個の要素を増やす。
    // 要素は未初期化のまま増やした要素の先頭のポインタを返す。
    T* make_space(usize count) {
        T* result = &values_[size_];
        size_ += count;
        assert(size_ <= MaxSize);
        return result;
    }
    void append(const T* first, const T* last) {
        ASSERT_LV3(usize(last - first) <= MaxSize - size_);
        std::copy(first, last, values_ + size_);
        size_ += last - first;
    }

   private:
    T     values_[MaxSize];
    usize size_ = 0;
};

// --------------------
//      MultiArray
// --------------------

template<typename T, usize Size, usize... Sizes>
class MultiArray;

namespace Detail {

template<typename T, usize Size, usize... Sizes>
struct MultiArrayHelper {
    using ChildType = MultiArray<T, Sizes...>;
};

template<typename T, usize Size>
struct MultiArrayHelper<T, Size> {
    using ChildType = T;
};

template<typename To, typename From>
constexpr bool is_strictly_assignable_v =
  std::is_assignable_v<To&, From> && (std::is_same_v<To, From> || !std::is_convertible_v<From, To>);

}

// MultiArray is a generic N-dimensional array.
// The template parameters (Size and Sizes) encode the dimensions of the array.

// MultiArray は汎用的な N 次元配列です。
// テンプレートパラメータ (Size と Sizes) が配列の次元を表します。

template<typename T, usize Size, usize... Sizes>
class MultiArray {
    using ChildType = typename Detail::MultiArrayHelper<T, Size, Sizes...>::ChildType;
    using ArrayType = std::array<ChildType, Size>;
    ArrayType data_;

   public:
    using value_type             = typename ArrayType::value_type;
    using size_type              = typename ArrayType::size_type;
    using difference_type        = typename ArrayType::difference_type;
    using reference              = typename ArrayType::reference;
    using const_reference        = typename ArrayType::const_reference;
    using pointer                = typename ArrayType::pointer;
    using const_pointer          = typename ArrayType::const_pointer;
    using iterator               = typename ArrayType::iterator;
    using const_iterator         = typename ArrayType::const_iterator;
    using reverse_iterator       = typename ArrayType::reverse_iterator;
    using const_reverse_iterator = typename ArrayType::const_reverse_iterator;

    constexpr auto&       at(size_type index) { return data_.at(index); }
    constexpr const auto& at(size_type index) const { return data_.at(index); }

    constexpr auto& operator[](size_type index) noexcept {
        assert(index < Size);
        return data_[index];
    }
    constexpr const auto& operator[](size_type index) const noexcept {
        assert(index < Size);
        return data_[index];
    }

    constexpr auto&       front() noexcept { return data_.front(); }
    constexpr const auto& front() const noexcept { return data_.front(); }
    constexpr auto&       back() noexcept { return data_.back(); }
    constexpr const auto& back() const noexcept { return data_.back(); }

    auto*       data() { return data_.data(); }
    const auto* data() const { return data_.data(); }

    constexpr auto begin() noexcept { return data_.begin(); }
    constexpr auto end() noexcept { return data_.end(); }
    constexpr auto begin() const noexcept { return data_.begin(); }
    constexpr auto end() const noexcept { return data_.end(); }
    constexpr auto cbegin() const noexcept { return data_.cbegin(); }
    constexpr auto cend() const noexcept { return data_.cend(); }

    constexpr auto rbegin() noexcept { return data_.rbegin(); }
    constexpr auto rend() noexcept { return data_.rend(); }
    constexpr auto rbegin() const noexcept { return data_.rbegin(); }
    constexpr auto rend() const noexcept { return data_.rend(); }
    constexpr auto crbegin() const noexcept { return data_.crbegin(); }
    constexpr auto crend() const noexcept { return data_.crend(); }

    constexpr bool      empty() const noexcept { return data_.empty(); }
    constexpr size_type size() const noexcept { return data_.size(); }
    constexpr size_type max_size() const noexcept { return data_.max_size(); }

    template<typename U>
    void fill(const U& v) {
        static_assert(Detail::is_strictly_assignable_v<T, U>,
                      "Cannot assign fill value to entry type");
        for (auto& ele : data_)
            if constexpr (sizeof...(Sizes) == 0)
                ele = v;
            else
                ele.fill(v);
    }

    constexpr void swap(MultiArray<T, Size, Sizes...>& other) noexcept { data_.swap(other.data_); }
};

// Wrapper around std::atomic<T> which uses relaxed accesses or plain
// accesses, depending on the config. Intended use is e.g. wasm where
// the overhead of atomic instructions can be significant, and we only
// require non-tearing for the updates, while ensuring we use relaxed
// accesses otherwise.
// 更新時に値が途中で分断されないことを保証するためのstd::atomic<T>のラッパー。
// 設定に応じてrelaxedアクセスまたは通常アクセスを使用する。
// atomic命令のコストが大きくなりうるwasmなどでの使用を想定し、
// 通常はrelaxedアクセスを使いつつ、必要に応じて通常アクセスへ切り替えられる。
template<typename T>
class RelaxedAtomic {
    static constexpr bool UseAtomic =
#ifdef USE_SLOPPY_ATOMICS
      !std::atomic<T>::is_always_lock_free || sizeof(T) > sizeof(usize);
#else
      true;
#endif

   public:
    RelaxedAtomic() = default;
    RelaxedAtomic(T val) :
        inner(val) {}
    RelaxedAtomic(const RelaxedAtomic& a) :
        inner(static_cast<T>(a)) {}

    T operator=(T val) {
        this->store(val, std::memory_order_relaxed);
        return val;
    }

    RelaxedAtomic& operator=(const RelaxedAtomic& a) {
        this->store(static_cast<T>(a), std::memory_order_relaxed);
        return *this;
    }

    operator T() const { return this->load(std::memory_order_relaxed); }

    RelaxedAtomic& operator+=(T val) {
        this->store(this->load(std::memory_order_relaxed) + val, std::memory_order_relaxed);
        return *this;
    }

    RelaxedAtomic& operator++() { return *this += 1; }

    RelaxedAtomic& operator--() { return *this -= 1; }

    T operator++(int) {
        T val = this->load(std::memory_order_relaxed);
        this->store(val + 1, std::memory_order_relaxed);
        return val;
    }

    T operator--(int) {
        T val = this->load(std::memory_order_relaxed);
        this->store(val - 1, std::memory_order_relaxed);
        return val;
    }

    RelaxedAtomic& operator-=(T val) {
        this->store(this->load(std::memory_order_relaxed) - val, std::memory_order_relaxed);
        return *this;
    }

    T load(std::memory_order order) const {
        assert(order == std::memory_order_relaxed);
        if constexpr (UseAtomic)
            return inner.load(order);
        else
            return inner;
    }

    void store(T val, std::memory_order order) {
        assert(order == std::memory_order_relaxed);
        if constexpr (UseAtomic)
            inner.store(val, order);
        else
            inner = val;
    }

   private:
    std::conditional_t<UseAtomic, std::atomic<T>, T> inner;
};

// --------------------
//       乱数
// --------------------

// xorshift64star Pseudo-Random Number Generator
// This class is based on original code written and dedicated
// to the public domain by Sebastiano Vigna (2014).
// It has the following characteristics:
//
//  -  Outputs 64-bit numbers
//  -  Passes Dieharder and SmallCrush test batteries
//  -  Does not require warm-up, no zeroland to escape
//  -  Internal state is a single 64-bit integer
//  -  Period is 2^64 - 1
//  -  Speed: 1.60 ns/call (Core i7 @3.40GHz)
//
// For further analysis see
//   <http://vigna.di.unimi.it/ftp/papers/xorshift.pdf>

// xorshift64starによる擬似乱数生成器。
// Sebastiano Vignaが2014年に作成し、パブリックドメインとして公開した
// 元のコードを基にしている。以下の特徴を持つ。
//
//  - 64bitの数値を出力する。
//  - DieharderとSmallCrushの乱数検定群を通過している。
//  - ウォームアップや、ゼロに偏った状態からの脱出処理が不要。
//  - 内部状態は64bit整数1個。
//  - 周期は2^64 - 1。
//  - 速度は1呼び出しあたり1.60ns（Core i7 @3.40GHz）。
//
// 詳細な解析については以下を参照。
//   <http://vigna.di.unimi.it/ftp/papers/xorshift.pdf>

// 擬似乱数生成器
// Stockfishで用いられているもの + 現在時刻によるseedの初期化機能。
// UniformRandomNumberGenerator互換にして、std::shuffle()等でも使えるようにするべきか？
class PRNG {

    u64 s;

    u64 rand64() {

        s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
        return s * 2685821657736338717LL;
    }

   public:
    PRNG(u64 seed) :
        s(seed) {
        ASSERT_LV1(seed);
    }

	// 乱数を一つ取り出す。
    template<typename T>
    T rand() {
        return T(rand64());
    }

#if !STOCKFISH
	// 🌈 やねうら王では、定跡選択にもこの乱数を用いるので、now()をseedとすると
	//    並列実行するときに同じ指し手を選択してしまいかねない。
	//    そこで、もうちょっと高精度な方法でseedを初期化する。
	PRNG() {
		// C++11のrandom_device()によるseedの初期化
		// std::random_device rd; s = (u64)rd() + ((u64)rd() << 32);
		// →　msys2のgccでbuildすると同じ値を返すっぽい。なんぞこれ…。

		// time値とか、thisとか色々加算しておく。
		s = (u64)(time(NULL)) + ((u64)(this) << 32)
		//	+ (u64)(std::chrono::high_resolution_clock::now().time_since_epoch().count());
		// ⇨ MSYS2 + clang18でhigh_resolution_clock::now()を使うとセグフォで落ちるようになった。
		//   代わりにsteady_clockを用いる。
			+ (u64)std::chrono::steady_clock::now().time_since_epoch().count();
	}

	// 0からn-1までの乱数を返す。(一様分布ではないが現実的にはこれで十分)
	u64 rand(u64 n) { return rand<u64>() % n; }

#endif

};


// --------------------
//  64bit×64bitの掛け算の上位64bitを取り出す関数
// --------------------

#if STOCKFISH
inline usize mul_hi64(u64 a, usize b) {
// Stockfishはテーブルの要素数と添字に合わせてusizeを使う。
#else
// やねうら王は従来どおり、両方の引数と戻り値をu64とする。
inline u64 mul_hi64(u64 a, u64 b) {
#endif
#if defined(__GNUC__) && defined(IS_64BIT) && !defined(__wasm__)
    return (u128(a) * u128(b)) >> 64;
#else
    // 64bit同士の掛け算を32bitずつに分割して上位64bitを求める。
    u64 aL = u32(a), aH = a >> 32;
    u64 bL = u32(b), bH = u64(b) >> 32;
    u64 c1 = (aL * bL) >> 32;
    u64 c2 = aH * bL + c1;
    u64 c3 = aL * bH + u32(c2);
    return aH * bH + (c2 >> 32) + (c3 >> 32);
#endif
}

template<typename T1, typename T2>
inline constexpr T2 interpolate(T1 x, T1 x0, T1 x1, T2 y0, T2 y1) {
    assert(x0 != x1);
    return T2(y0 + (y1 - y0) * (x - x0) / (x1 - x0));
}


// --------------------
//   hash値の計算
// --------------------

// 📓 SFNNのバイナリに対してhash値を計算するためのヘルパー関数群。
//     プロセス間でNNUEのパラメーター共有を行うときのチェック用。

// 任意の byte streamをバイト列そのままのハッシュとして利用し、uint64_tで返す。
u64 hash_bytes(const char*, usize);

// 任意の POD ライクなデータ構造を、バイト列そのままのハッシュとして利用し、usizeで返す。
// 📝 生のメモリをcharポインターとサイズとしてhash_bytes()へ渡す。
//     オブジェクトの表現やendianが異なる環境では、ハッシュ値も異なり得る。

template<typename T>
inline usize get_raw_data_hash(const T& value) {
    // We must have no padding bytes because we're reinterpreting as char
    // charとして再解釈するため、パディングバイトがあってはならない。
    static_assert(std::has_unique_object_representations_v<T>);

    return static_cast<usize>(hash_bytes(reinterpret_cast<const char*>(&value), sizeof(value)));
}

template<typename T>
inline void hash_combine(usize& seed, const T& v) {
    usize x;
    // For primitive types we avoid using the default hasher, which may be
    // nondeterministic across program invocations
    // 整数型には、起動ごとに値が変わりうる標準ハッシャーを使わない。
    if constexpr (std::is_integral_v<T>)
        x = v;
    else
        x = std::hash<T>{}(v);
    seed ^= x + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

// 文字列に対してそのhash値を返す。
// 💡 アルゴリズムが固定されていないと値が変わるのでC++のruntimeに依存するわけにはいかない。
inline u64 hash_string(const std::string& sv) { return hash_bytes(sv.data(), sv.size()); }


// --------------------
//   コマンドライン
// --------------------

struct CommandLine {
   public:
    CommandLine(int _argc, char** _argv);

    CommandLine(const CommandLine&)            = delete;
    CommandLine& operator=(const CommandLine&) = delete;
    CommandLine(CommandLine&&)                 = default;
    CommandLine& operator=(CommandLine&&)      = default;

#if !STOCKFISH
	// 🌈 やねうら王では、Multi Engineを採用しているので、
	//    それぞれのEngineからCommandLineを参照できる必要がある。

    CommandLine() = default;

	// コンストラクタでargc,argvを渡さなかった時に、あとから設定する。
    // WindowsではOSからUnicodeの起動引数を取得し、UTF-8へ変換して保持する。
    void set_arg(int _argc, char** _argv);

    // 相対ファイルパスの基準。通常は実行ファイルの配置先、Wasmでは仮想FSのカレントディレクトリ。
    static std::filesystem::path get_binary_directory();

	// global object
	static CommandLine g;
#endif

    // argv0で指定された実行ファイルの配置ディレクトリを返す。
    // WindowsではOSから取得した実行ファイルのパスを優先する。
    static std::filesystem::path get_binary_directory(std::filesystem::path argv0);

    int    argc;
    char** argv;

   private:
#ifdef _WIN32
    // argvが指すUTF-8文字列とポインター配列。CommandLineと同じ寿命を持つ。
    std::vector<std::string> argv_storage;
    std::vector<char*>       argv_utf8;
#endif
};

// --------------------
//     Utility
// --------------------

namespace Utility {

// vectorのなかから、条件に合致するものを探して、見つかればそれを先頭に移動させる。
// 元の先頭から、その見つけた要素の1つ前までは後方に1つずらす。
template<typename T, typename Predicate>
void move_to_front(std::vector<T>& vec, Predicate pred) {
    auto it = std::find_if(vec.begin(), vec.end(), pred);

    if (it != vec.end())
        std::rotate(vec.begin(), it, it + 1);
}
}

// コンパイラーごとのインライン化・仮定・到達不能箇所などの指定。
// sf_assumeの条件は副作用を含まず、必ず成立する式を指定する。
#ifndef __has_builtin
    #define __has_builtin(x) 0
#endif

#if defined(__GNUC__)
    #define sf_always_inline inline __attribute__((always_inline))
#elif defined(_MSC_VER)
    #define sf_always_inline __forceinline
#else
    // plain inline for other compilers
    // その他のコンパイラーでは通常のinlineを使う。
    #define sf_always_inline inline
#endif

#if !STOCKFISH
// 🌈 Windows x86-64のGCC/Clangで、対象関数にSystem V AMD64の呼び出し規約を指定する。
#if defined(_WIN64) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    #define SYSV_ABI __attribute__((sysv_abi))
#else
    #define SYSV_ABI
#endif
#endif

#if defined(__clang__)
    #define sf_assume(cond) __builtin_assume(cond)
#elif defined(__GNUC__)
    #if __GNUC__ >= 13
        #define sf_assume(cond) __attribute__((assume(cond)))
    #else
        #define sf_assume(cond) \
            do \
            { \
                if (!(cond)) \
                    __builtin_unreachable(); \
            } while (0)
    #endif
#elif defined(_MSC_VER)
    #define sf_assume(cond) __assume(cond)
#else
    // do nothing for other compilers
    // その他のコンパイラーでは何もしない。
    #define sf_assume(cond)
#endif

#ifdef __GNUC__
    #define sf_unreachable() __builtin_unreachable()
#elif defined(_MSC_VER)
    #define sf_unreachable() __assume(0)
#else
    #define sf_unreachable()
#endif

#ifdef __GNUC__
    #define RESTRICT __restrict__
#elif defined(_MSC_VER)
    #define RESTRICT __restrict
#else
    #define RESTRICT
#endif

#ifdef __clang__
    #define UNROLLED_FOR(...) _Pragma("clang loop unroll(full)") for (__VA_ARGS__)
#elif defined(__GNUC__)
    #define UNROLLED_FOR(...) _Pragma("GCC unroll 32") for (__VA_ARGS__)
#else
    #define UNROLLED_FOR(...) for (__VA_ARGS__)
#endif

void set_console_utf8();

} // namespace YaneuraOu

#endif // #ifndef MISC_H_INCLUDED
