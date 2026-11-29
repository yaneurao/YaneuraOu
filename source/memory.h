#ifndef MEMORY_H_INCLUDED
#define MEMORY_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#include "types.h"
#include "misc.h"

#if !STOCKFISH
#if defined(_WIN64)
#include <mutex>
#endif
#endif

#if defined(_WIN64)

    #if _WIN32_WINNT < 0x0601
        #undef _WIN32_WINNT
        #define _WIN32_WINNT 0x0601  // Force to include needed API prototypes
        // 必要なAPIのプロトタイプ宣言が読み込まれるようにする。
    #endif

    #if !defined(NOMINMAX)
        #define NOMINMAX
    #endif
    #include <windows.h>

    // Some Windows headers (RPC/old headers) define short macros such
    // as 'small' expanding to 'char', which breaks identifiers in the code.
    // Undefine those macros immediately after including <windows.h>.

	// いくつかの Windows ヘッダー（RPC／古いヘッダーなど）は、
	// 'small' のような短いマクロを 'char' に展開するなどして、
	// コード内の識別子を壊してしまうことがあります。
	// <windows.h> をインクルードした直後に、そうしたマクロを
	// 即座に undef してください。

    #ifdef small
        #undef small
    #endif

    #include <psapi.h>

extern "C" {
#if STOCKFISH
using OpenProcessToken_t      = bool (*)(HANDLE, DWORD, PHANDLE);
using LookupPrivilegeValueA_t = bool (*)(LPCSTR, LPCSTR, PLUID);
using AdjustTokenPrivileges_t =
  bool (*)(HANDLE, BOOL, PTOKEN_PRIVILEGES, DWORD, PTOKEN_PRIVILEGES, PDWORD);
#else
// Windows APIのBOOL戻り値と呼び出し規約を宣言どおりに使う。
using OpenProcessToken_t      = decltype(&::OpenProcessToken);
using LookupPrivilegeValueA_t = decltype(&::LookupPrivilegeValueA);
using AdjustTokenPrivileges_t = decltype(&::AdjustTokenPrivileges);
#endif
}
#endif

#if defined(__linux__) && !defined(__ANDROID__)
    #include <sys/mman.h>
    #include <unistd.h>
#endif

namespace YaneuraOu {

constexpr usize HugePageSize = usize(1) << 30;

[[noreturn]] inline void report_failed_allocation(usize bytes) {
    std::cerr << "Failed to allocate " << bytes << " bytes." << std::endl;
    std::exit(EXIT_FAILURE);
}


// 通常のメモリ確保。alignmentされたsize[byte]のメモリを確保する。
// make_unique_aligned()の内部や、大きなページを使わないメモリ確保経路から呼ぶ。
void* std_aligned_alloc(usize alignment, usize size);
void  std_aligned_free(void* ptr);

// Memory aligned by page size, min alignment: 4096 bytes
// 大きなメモリの確保用のalloc/free。4096 bytes単位でalignmentされていることは保証されている。
// 置換表やWorkerなどのメモリ確保に使われる。
// 💡 Windowsのlarge pages allocの機能が使えるなら、それを用いる。
void* aligned_large_pages_alloc_with_hint(usize size, bool hugePageHint);
void* aligned_large_pages_alloc(usize size);
void  aligned_large_pages_free(void* mem);

// WindowsではLarge Pagesの試験確保が成功するかを返す。
// LinuxではMADV_HUGEPAGEが定義されているかを返し、実際の適用は保証しない。
// それ以外の環境ではfalseを返す。
bool has_large_pages();

// Frees memory which was placed there with placement new.
// Works for both single objects and arrays of unknown bound.
// placement newで構築したメモリを解放する。単一オブジェクトと要素数不定の配列に対応する。
// ここでは単一オブジェクトを扱う。配列にはmemory_deleter_array()を使う。
template<typename T, typename FREE_FUNC>
void memory_deleter(T* ptr, FREE_FUNC free_func) {
    if (!ptr)
        return;

    // Explicitly needed to call the destructor
    // デストラクタを明示的に呼び出す必要がある。
    if constexpr (!std::is_trivially_destructible_v<T>)
        ptr->~T();

    free_func(ptr);
}

// For trivial destructible types we don't need to store the array size,
// since we don't need to destroy each object individually. However,
// for non trivial objects we need to call the destructor explictly for each element
// for which we need to know the size.
// 自明なデストラクターを持つ型は要素ごとの破棄が不要なので、配列長を保存しない。
// それ以外の型では配列長を保存し、解放時に各要素のデストラクターを呼ぶ。
template<typename T, bool = std::is_trivially_destructible_v<T>>
inline constexpr usize array_header_size = std::max(sizeof(usize), alignof(T));

template<typename T>
inline constexpr usize array_header_size<T, true> = 0;

// Frees memory which was placed there with placement new.
// Works for both single objects and arrays of unknown bound.
// placement newで構築したメモリを解放する。単一オブジェクトと要素数不定の配列に対応する。
// ここでは配列を扱う。単一オブジェクトにはmemory_deleter()を使う。
template<typename T, typename FREE_FUNC>
void memory_deleter_array(T* ptr, FREE_FUNC free_func) {
    if (!ptr)
        return;

    char* const raw_memory = reinterpret_cast<char*>(ptr) - array_header_size<T>;

    if constexpr (!std::is_trivially_destructible_v<T>)
    {
        const usize size = *std::launder(reinterpret_cast<usize*>(raw_memory));
        std::destroy_n(std::reverse_iterator(ptr + size), size);
    }

    free_func(raw_memory);
}

// Allocates memory for a single object and places it there with placement new
// 単一のオブジェクト用にメモリを確保し、placement new でその場所に配置します

template<typename T, typename ALLOC_FUNC, typename... Args>
inline std::enable_if_t<!std::is_array_v<T>, T*> memory_allocator(ALLOC_FUNC alloc_func,
                                                                  Args&&... args) {
    void* raw_memory = alloc_func(sizeof(T));
    if (raw_memory == nullptr)
        report_failed_allocation(sizeof(T));
    ASSERT_ALIGNED(raw_memory, alignof(T));
    return new (raw_memory) T(std::forward<Args>(args)...);
}

// Allocates memory for an array of unknown bound and places it there with placement new
// サイズが不明な配列用にメモリを確保し、placement new でその場所に配置します

template<typename T, typename ALLOC_FUNC>
inline std::enable_if_t<std::is_array_v<T>, std::remove_extent_t<T>*>
memory_allocator(ALLOC_FUNC alloc_func, usize num) {
    using ElementType = std::remove_extent_t<T>;

    constexpr usize array_offset = array_header_size<ElementType>;

    // ensure size is not 0
    // 要素数0でも、0バイトの確保要求にはしない。
    const usize bytes = std::max(array_offset + num * sizeof(ElementType), alignof(ElementType));
    char*       raw_memory = reinterpret_cast<char*>(alloc_func(bytes));
    if (raw_memory == nullptr)
        report_failed_allocation(bytes);
    ASSERT_ALIGNED(raw_memory, alignof(T));

    if constexpr (!std::is_trivially_destructible_v<ElementType>)
        new (raw_memory) usize(num);

    for (usize i = 0; i < num; ++i)
        new (raw_memory + array_offset + i * sizeof(ElementType)) ElementType();

    // Need to return the pointer at the start of the array so that
    // the indexing in unique_ptr<T[]> works.

	// unique_ptr<T[]> での添字アクセスが正しく動作するように、
	// 配列の先頭のポインタを返す必要があります。

    return reinterpret_cast<ElementType*>(raw_memory + array_offset);
}

//
//
// aligned large page unique ptr
//
//

template<typename T>
struct LargePageDeleter {
    void operator()(T* ptr) const { return memory_deleter<T>(ptr, aligned_large_pages_free); }
};

template<typename T>
struct LargePageArrayDeleter {
    void operator()(T* ptr) const { return memory_deleter_array<T>(ptr, aligned_large_pages_free); }
};

template<typename T>
using LargePagePtr =
  std::conditional_t<std::is_array_v<T>,
                     std::unique_ptr<T, LargePageArrayDeleter<std::remove_extent_t<T>>>,
                     std::unique_ptr<T, LargePageDeleter<T>>>;

// make_unique_large_page for single objects
// 単一オブジェクト用の make_unique_large_page

template<typename T, typename... Args>
std::enable_if_t<!std::is_array_v<T>, LargePagePtr<T>> make_unique_large_page(Args&&... args) {
    static_assert(alignof(T) <= 4096,
                  "aligned_large_pages_alloc() may fail for such a big alignment requirement of T");

    T* obj = memory_allocator<T>(aligned_large_pages_alloc, std::forward<Args>(args)...);

    return LargePagePtr<T>(obj);
}

// make_unique_large_page for arrays of unknown bound
// サイズが不明な配列用の make_unique_large_page

template<typename T>
std::enable_if_t<std::is_array_v<T>, LargePagePtr<T>> make_unique_large_page(usize num) {
    using ElementType = std::remove_extent_t<T>;

    static_assert(alignof(ElementType) <= 4096,
                  "aligned_large_pages_alloc() may fail for such a big alignment requirement of T");

    ElementType* memory = memory_allocator<T>(aligned_large_pages_alloc, num);

    return LargePagePtr<T>(memory);
}

//
//
// aligned unique ptr
//
//

template<typename T>
struct AlignedDeleter {
    void operator()(T* ptr) const { return memory_deleter<T>(ptr, std_aligned_free); }
};

template<typename T>
struct AlignedArrayDeleter {
    void operator()(T* ptr) const { return memory_deleter_array<T>(ptr, std_aligned_free); }
};

// alignされたunique_ptr<T>
template<typename T>
using AlignedPtr =
  std::conditional_t<std::is_array_v<T>,
                     std::unique_ptr<T, AlignedArrayDeleter<std::remove_extent_t<T>>>,
                     std::unique_ptr<T, AlignedDeleter<T>>>;

// make_unique_aligned for single objects
// 単一オブジェクト用の make_unique_aligned

template<typename T, typename... Args>
std::enable_if_t<!std::is_array_v<T>, AlignedPtr<T>> make_unique_aligned(Args&&... args) {
    const auto func = [](usize size) { return std_aligned_alloc(alignof(T), size); };
    T*         obj  = memory_allocator<T>(func, std::forward<Args>(args)...);

    return AlignedPtr<T>(obj);
}

// make_unique_aligned for arrays of unknown bound
// サイズが不明な配列用の make_unique_aligned

template<typename T>
std::enable_if_t<std::is_array_v<T>, AlignedPtr<T>> make_unique_aligned(usize num) {
    using ElementType = std::remove_extent_t<T>;

    const auto   func   = [](usize size) { return std_aligned_alloc(alignof(ElementType), size); };
    ElementType* memory = memory_allocator<T>(func, num);

    return AlignedPtr<T>(memory);
}


// Get the first aligned element of an array.
// ptr must point to an array of size at least `sizeof(T) * N + alignment` bytes,
// where N is the number of elements in the array.

// 配列の最初のアラインされた要素を取得します。
// ptr は、配列の要素数を N とした場合、少なくとも `sizeof(T) * N + alignment` バイト
// のサイズを持つ配列を指している必要があります。

template<uintptr_t Alignment, typename T>
T* align_ptr_up(T* ptr) {
    static_assert(alignof(T) < Alignment);

    const uintptr_t ptrint = reinterpret_cast<uintptr_t>(reinterpret_cast<char*>(ptr));
    return reinterpret_cast<T*>(
      reinterpret_cast<char*>((ptrint + (Alignment - 1)) / Alignment * Alignment));
}

#if defined(__linux__) && !defined(__ANDROID__)

// Allocate size bytes aligned to a 2 MB boundary using mmap.
// On success the returned pointer can be freed with munmap(ptr, size).
// mmapを使って2MiB境界に整列した領域を確保する。
// 成功時のポインターはmunmap(ptr, size)で解放する。
inline void* mmap_huge_aligned(usize size, int flags, int fd = -1, off_t offset = 0) {
    constexpr usize Alignment = 2 * 1024 * 1024;
    const long      pageSize  = sysconf(_SC_PAGESIZE);

    if (size >= Alignment && pageSize > 0)
    {
        const usize mappingSize =
          ((size + static_cast<usize>(pageSize) - 1) / static_cast<usize>(pageSize))
          * static_cast<usize>(pageSize);
        const usize reservationSize = mappingSize + Alignment;
        void*       reservation =
          mmap(nullptr, reservationSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

        if (reservation != MAP_FAILED)
        {
            char* const base        = static_cast<char*>(reservation);
            char* const alignedBase = align_ptr_up<Alignment>(base);

            void* mapped =
              mmap(alignedBase, size, PROT_READ | PROT_WRITE, flags | MAP_FIXED, fd, offset);

            if (mapped != MAP_FAILED)
            {
                const usize prefixSize = static_cast<usize>(alignedBase - base);
                const usize suffixSize = reservationSize - prefixSize - mappingSize;
                if (prefixSize)
                    munmap(reservation, prefixSize);
                if (suffixSize)
                    munmap(alignedBase + mappingSize, suffixSize);
                return mapped;
            }

            munmap(reservation, reservationSize);
        }
    }

    return mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, fd, offset);
}

#endif

#if defined(_WIN32)

#if !STOCKFISH
#if defined(_WIN64)
// プロセストークンの権限変更は、呼び出し元のテンプレート型に関係なく直列化する。
inline std::mutex& large_page_privilege_mutex() {
    static std::mutex mutex;
    return mutex;
}
#endif
#endif

template<typename FuncYesT, typename FuncNoT>
auto windows_try_with_large_page_privileges([[maybe_unused]] FuncYesT&& fyes, FuncNoT&& fno) {

    #if !defined(_WIN64)
    return fno();
    #else

    HANDLE hProcessToken{};
    LUID   luid{};

    const usize largePageSize = GetLargePageMinimum();
    if (!largePageSize)
        return fno();

    // Dynamically link OpenProcessToken, LookupPrivilegeValue and AdjustTokenPrivileges
    // OpenProcessToken、LookupPrivilegeValue、AdjustTokenPrivilegesを動的にリンクする。

    HMODULE hAdvapi32 = GetModuleHandle(TEXT("advapi32.dll"));

    if (!hAdvapi32)
        hAdvapi32 = LoadLibrary(TEXT("advapi32.dll"));

    auto OpenProcessToken_f =
      OpenProcessToken_t((void (*)()) GetProcAddress(hAdvapi32, "OpenProcessToken"));
    if (!OpenProcessToken_f)
        return fno();
    auto LookupPrivilegeValueA_f =
      LookupPrivilegeValueA_t((void (*)()) GetProcAddress(hAdvapi32, "LookupPrivilegeValueA"));
    if (!LookupPrivilegeValueA_f)
        return fno();
    auto AdjustTokenPrivileges_f =
      AdjustTokenPrivileges_t((void (*)()) GetProcAddress(hAdvapi32, "AdjustTokenPrivileges"));
    if (!AdjustTokenPrivileges_f)
        return fno();

    // We need SeLockMemoryPrivilege, so try to enable it for the process
    // プロセスでSeLockMemoryPrivilegeを有効にする。

#if !STOCKFISH
    // 他スレッドが権限を戻す前に、この確保と元の状態への復元を完了する。
    std::lock_guard lock(large_page_privilege_mutex());
#endif

    if (!OpenProcessToken_f(  // OpenProcessToken()
          GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &hProcessToken))
        return fno();

#if STOCKFISH
    if (!LookupPrivilegeValueA_f(nullptr, "SeLockMemoryPrivilege", &luid))
        return fno();
#else
    if (!LookupPrivilegeValueA_f(nullptr, "SeLockMemoryPrivilege", &luid))
    {
        // OpenProcessTokenで取得したハンドルを、失敗時にも解放する。
        CloseHandle(hProcessToken);
        return fno();
    }
#endif

    TOKEN_PRIVILEGES tp{};
    TOKEN_PRIVILEGES prevTp{};
    DWORD            prevTpLen = 0;

    tp.PrivilegeCount           = 1;
    tp.Privileges[0].Luid       = luid;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;

    // Try to enable SeLockMemoryPrivilege. Note that even if AdjustTokenPrivileges()
    // succeeds, we still need to query GetLastError() to ensure that the privileges
    // were actually obtained.
    // AdjustTokenPrivileges()の成功だけでは権限を取得できたとは限らないため、
    // GetLastError()も確認する。

#if STOCKFISH
    if (!AdjustTokenPrivileges_f(hProcessToken, FALSE, &tp, sizeof(TOKEN_PRIVILEGES), &prevTp,
                                 &prevTpLen)
        || GetLastError() != ERROR_SUCCESS)
        return fno();
#else
    if (!AdjustTokenPrivileges_f(hProcessToken, FALSE, &tp, sizeof(TOKEN_PRIVILEGES), &prevTp,
                                 &prevTpLen)
        || GetLastError() != ERROR_SUCCESS)
    {
        // 権限を取得できない通常のフォールバックでもハンドルを残さない。
        CloseHandle(hProcessToken);
        return fno();
    }
#endif

    auto&& ret = fyes(largePageSize);

    // Privilege no longer needed, restore previous state
    // 不要になった権限を元の状態に戻す。
    AdjustTokenPrivileges_f(hProcessToken, FALSE, &prevTp, 0, nullptr, nullptr);

    CloseHandle(hProcessToken);

    return std::forward<decltype(ret)>(ret);

    #endif
}

#endif

// Read a value from an aligned byte buffer without violating strict aliasing.
// strict aliasingに違反せず、整列したバイト列から値を読み出す。
template<typename T, typename ByteT>
T load_as(const ByteT* buffer) {
    static_assert(std::is_trivially_copyable<T>::value, "Type must be trivially copyable");
    static_assert(sizeof(ByteT) == 1);

    if (reinterpret_cast<uintptr_t>(buffer) % alignof(T) != 0)
    {
        assert(false);
#ifdef __GNUC__
        __builtin_unreachable();
#endif
    }

    T value;
    std::memcpy(&value, buffer, sizeof(T));

    return value;
}

} // namespace YaneuraOu

#endif  // #ifndef MEMORY_H_INCLUDED
