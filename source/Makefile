
# === ビルドターゲット (build target) ===

# normal     : 通常使用版(配布用の実行ファイルはこちら)
# tournament : 大会で使う用(通常版よりややEloが高いが使える機能に制限がある)
# pgo        : tournamentをPGOで最適化(Clang/GCC、生成エンジンを実行できる環境用)

# === ビルドオプション (build options) ===

# やねうら王の使いたいエディションを指定する (select YaneuraOu Edition)
# YANEURAOU_ENGINE_NNUE          : NNUE型評価関数(halfKP256),標準NNUE型
# YANEURAOU_ENGINE_NNUE_KP256    : NNUE型評価関数(KP256)
# YANEURAOU_ENGINE_NNUE_HALFKPE9 : NNUE型評価関数(halfKPE9)
# YANEURAOU_ENGINE_NNUE_HALFKP_512X2_16_32 : NNUE型評価関数(halfkp_512x2-16-32)
# YANEURAOU_ENGINE_NNUE_HALFKP_1024X2_8_32 : NNUE型評価関数(halfkp_1024x2-8-32)
# YANEURAOU_ENGINE_NNUE_HALFKP_1024X2_8_64 : NNUE型評価関数(halfkp_1024x2-8-64)
# YANEURAOU_ENGINE_NNUE_HALFKP_VM_256X2_32_32 : NNUE型評価関数(halfkp_vm_256x2-32-32)
# // ⇨ 上記以外のアーキテクチャのNNUE評価関数用のやねうら王をビルドしたい時は、
# //   やねうら王のビルド手順 - やねうら王 Wiki
# //   https://github.com/yaneurao/YaneuraOu/wiki/%E3%82%84%E3%81%AD%E3%81%86%E3%82%89%E7%8E%8B%E3%81%AE%E3%83%93%E3%83%AB%E3%83%89%E6%89%8B%E9%A0%86
# // の「NNUEの任意アーキテクチャのビルドについて」と「SFNNの任意アーキテクチャのビルドについて」をご覧ください。
# YANEURAOU_ENGINE_KPPT          : KPPT型評価関数
# YANEURAOU_ENGINE_KPP_KKPT      : KPP_KKPT型評価関数
# YANEURAOU_ENGINE_MATERIAL      : 駒得のみの評価関数(複数変種あり。MATERIAL_LEVELで選択できる)
# YANEURAOU_ENGINE_MATE          : やねうら王 詰将棋solver (旧名 YANEURAOU_MATE_ENGINE も使用可)
# USER_ENGINE                    : USER定義エンジン

# YANEURAOU_ENGINE_DEEP_TENSOR_RT_UBUNTU : ふかうら王(dlshogi互換エンジン) , TensorRT使用 , Ubuntu用build。
#                                  ビルドを確認したDocker image → nvcr.io/nvidia/tensorrt:22.12-py3


YANEURAOU_EDITION = YANEURAOU_ENGINE_NNUE
#YANEURAOU_EDITION = YANEURAOU_ENGINE_NNUE_KP256
#YANEURAOU_EDITION = YANEURAOU_ENGINE_NNUE_HALFKPE9
#YANEURAOU_EDITION = YANEURAOU_ENGINE_NNUE_HALFKP_512X2_16_32
#YANEURAOU_EDITION = YANEURAOU_ENGINE_NNUE_HALFKP_1024X2_8_32
#YANEURAOU_EDITION = YANEURAOU_ENGINE_NNUE_HALFKP_1024X2_8_64
#YANEURAOU_EDITION = YANEURAOU_ENGINE_NNUE_HALFKP_VM_256X2_32_32
#YANEURAOU_EDITION = YANEURAOU_ENGINE_SFNN_halfkahm2_1536_15_32_k3k3
#YANEURAOU_EDITION = YANEURAOU_ENGINE_KPPT
#YANEURAOU_EDITION = YANEURAOU_ENGINE_KPP_KKPT
#YANEURAOU_EDITION = YANEURAOU_ENGINE_MATERIAL
#YANEURAOU_EDITION = YANEURAOU_ENGINE_DEEP_TENSOR_RT_UBUNTU
#YANEURAOU_EDITION = YANEURAOU_ENGINE_MATE
#YANEURAOU_EDITION = USER_ENGINE

# ターゲットCPU (target cpu)

# 利用できるCPU拡張命令を指定する。
#
# AMDのRyzen(Zen/Zen2)はZEN1/ZEN2を選択するとBMI2命令が使わずに速くなる。(10%程度高速化)
# Ryzen Zen3シリーズはZEN3を選択。(clang/llvm 13.0.0以降、gcc 11.2以降)
#
# ARM系は汎用ARMv8ならARMV8、dot product対応ならARMV8_DOTPRODを指定する。
# Windows ARM64の汎用targetとしてWINARM64も指定できる。WINARM64はARMV8と同等。
# AWS Graviton2ならGRAVITON2を指定する。
# Windows x86(32bit環境)用はNO_SSEを指定する。
#
# AVX-512対応(サーバー向けSkylake以降)ならAVX512を指定する。
# AVX-512対応でさらにVNNI命令対応(Cascade Lake以降)なら、AVX512VNNIを指定する。

# macOSの場合、
# 1. IntelMacでSSE4.2までしか対応していないなら、APPLESSE42 を指定。AVX2に対応しているなら APPLEAVX2を指定する。
# 2. M1以降のCPUであれば、APPLEM1を指定する。(M2でもM3でもAPPLEM1を指定する。)

# --- Intel/AMD系 (x86/x64 Platform)
#TARGET_CPU = AVX512VNNI
#TARGET_CPU = AVX512
#TARGET_CPU = AVXVNNI
TARGET_CPU = AVX2
#TARGET_CPU = SSE42
#TARGET_CPU = SSE41
#TARGET_CPU = SSSE3
#TARGET_CPU = SSE2
#TARGET_CPU = NO_SSE
# --- AMD Ryzen
#TARGET_CPU = ZEN1
#TARGET_CPU = ZEN2
#TARGET_CPU = ZEN3
#TARGET_CPU = ZEN3AVX512VNNI
# -- ARMとか
#TARGET_CPU = OTHER
#TARGET_CPU = WINARM64
#TARGET_CPU = ARMV8
#TARGET_CPU = ARMV8_DOTPROD
#TARGET_CPU = GRAVITON2
#TARGET_CPU = WASM
# --- RISC-V (64bit, vector extension)
#TARGET_CPU = RISCV64_RVV
# --- LoongArch (64bit, LSX / LASX)
#TARGET_CPU = LOONGARCH64_LSX
#TARGET_CPU = LOONGARCH64_LASX
# -- macOS for Intel
#TARGET_CPU = APPLEAVX2
#TARGET_CPU = APPLESSE42
# -- macOS for M1/M2/M3
#TARGET_CPU = APPLEM1


# デバッガーを使用するか (debugger)
DEBUG = OFF
#DEBUG = ON


# 使用するコンパイラ (compiler)
# ※ clangでコンパイルしたほうがgccより数%速いっぽい。
#COMPILER = g++
COMPILER = clang++
#COMPILER = em++

# Python
# ※ NNUEの未知なarchitectureの時にarchitecture headerを動的に生成するのに用いる。
PYTHON = python

# PGOの訓練設定。パスはsource/からの相対パスでも指定できる。
PGO_EVAL_DIR ?= ../eval
PGO_BENCH    ?= 1024 1 14 default depth
PGO_TIMEOUT  ?= 600
# llvm-profdataはClangと同じディレクトリやバージョン付きの名前から自動検索する。
PGO_PROFDATA ?=

# 詰将棋版の新しいEdition名を、既存のソースとビルド条件で使うマクロ名に統一する。
ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_MATE)
    override YANEURAOU_EDITION := YANEURAOU_MATE_ENGINE
endif

# YANEURAOU_ENGINE_ 以降を architecture 名として扱う。
# NNUE_ prefix は任意で、SFNN_* もNNUE系のarchitectureとして解釈する。
ENGINE_ARCH       := $(patsubst YANEURAOU_ENGINE_%,%,$(YANEURAOU_EDITION))
ENGINE_ARCH_UPPER := $(shell printf '%s' '$(ENGINE_ARCH)' | tr '[:lower:]' '[:upper:]')
NNUE_ARCH         := $(shell printf '%s' '$(ENGINE_ARCH)' | sed -E 's/^[Nn][Nn][Uu][Ee]_//')
NNUE_ARCH_UPPER   := $(shell printf '%s' '$(NNUE_ARCH)' | tr '[:lower:]' '[:upper:]')
IS_NNUE_EDITION   := $(filter NNUE NNUE_% SFNN%,$(ENGINE_ARCH_UPPER))
DUAL_ENGINE ?= 0
ifneq (,$(filter SFNN2%,$(NNUE_ARCH_UPPER)))
$(error SFNN2 has been renamed; use SFNNv20)
endif
INVALID_ENGINE_ARCH := $(strip $(findstring SFNNWOP,$(ENGINE_ARCH_UPPER)) $(findstring LS9,$(ENGINE_ARCH_UPPER)))

ifneq (,$(INVALID_ENGINE_ARCH))
$(error Unsupported YANEURAOU_EDITION '$(YANEURAOU_EDITION)'. Use SFNN_... without suffix, or SFNN_..._hand4/16/64/64z/256/1024 / SFNN_..._k3k3 / SFNN_..._k8k8 / SFNN_..._k9k9 / SFNN_..._k9k9z / SFNN_..._k13k13z / SFNN_..._k21k21 / SFNN_..._k29k29 / SFNN_..._progress2/3/4/8/16/32)
endif

# エンジンの表示名 (engine displayname)
# ("usi"コマンドに対して出力される)
#ENGINE_NAME =


# developing branch // 現状、非公開 (currently private)
# dev : 開発中のbranchならdevと指定する (developing branch) :
# abe : abe
#ENGINE_BRANCH = dev


# 標準的なコンパイルオプション (standard compile options)
CPPFLAGS      = -std=c++17 -fno-exceptions -fno-rtti -Wextra -MMD -MP -fpermissive
NVCC_CPPFLAGS = -std=c++17 -x cu -maxrregcount=0 --machine 64 --compile -cudart static -DNDEBUG -Xcompiler "-Ofast"
WCPPFLAGS     =
LDFLAGS       = 
LIBS          =
INCLUDE       = # -I../include

# 再帰makeに渡すフラグ内の空白や引用符を保持する。
shell_quote = '$(subst ','"'"',$(1))'

# makeするときにCPPFLAGS,LDFLAGSを追加で指定したいときはこれを用いる。
EXTRA_CPPFLAGS =
EXTRA_LDFLAGS  =

CPPFLAGS += $(EXTRA_CPPFLAGS)
LDFLAGS  += $(EXTRA_LDFLAGS)
COMPILER_MACHINE := $(shell $(COMPILER) $(filter --target=%,$(CPPFLAGS)) -dumpmachine 2>/dev/null)

# YANEURAOU_EDITION = YANEURAOU_ENGINE_MATERIALのときに指定できる、評価関数の通し番号
#  1 : 普通の駒得のみの評価関数
#  2 : …
# cf.【連載】評価関数を作ってみよう！その1 : http://yaneuraou.yaneu.com/2020/11/17/make-evaluate-function/
MATERIAL_LEVEL = 1

# NNUE評価関数を実行ファイルに内蔵する。 ビルドするときにsourceフォルダ直下に"nn.bin"を配置する。
EVAL_EMBEDDING = OFF
# EVAL_EMBEDDING = ON

# === implementations ===

# 以下では、
#   ifneq (,$(findstring A,B))
# というイデオムが出てくる。
#
# findstringは文字列Bに文字列Aが含まれているかを判定し、含まれていればAを返す。含まれていなければ空の文字列を返す。
# なので、AがBに含まれている場合は、findstringはAを返し、ifneq(if not equal)でそれが空かどうかを判定した場合、空ではないから、ifneqは成立する。
# つまり、このイデオムは、「BにAが含まれているならば、以下を実行してください。」という意味である。
#
# ※ ifeq (A,B) は「AとBが等しいならば、以下を実行してください。」という意味。紛らわしいので気をつけよう。


# em++ では -Ofast の指定は対応していない
ifneq (,$(findstring em++,$(COMPILER)))
	CPPFLAGS += -O2
else
	CPPFLAGS += -O3 -ffast-math
endif

# デバッガーを使わないなら、NDEBUGをdefineする。
ifeq ($(DEBUG),OFF)
	CPPFLAGS += -DNDEBUG
endif

# clang用にCPPFLAGSなどを変更
ifneq (,$(findstring clang++,$(COMPILER)))

	# stdlib
	# CPPFLAGS += -stdlib=libstdc++

	# C++17のfilesystem
	# LDFLAGS += -lstdc++fs

	# 関数の引数が関数本体で使われていないときに警告出るのうざすぎるので抑制。
	CPPFLAGS += -Wno-unused-parameter

	# static リンクを行う際に __cxa_guard_acquire __cxa_guard_release の生成を抑止
	#   undefined reference to `__imp___cxa_guard_acquire'
	#   undefined reference to `__imp___cxa_guard_release'
	# static 変数を初期化したかを pthread_mutex_t でロックを取って確認し、
	# 最初の実行なら初期化するスレッドセーフなコードを生成するためのもの。
	# → 本当に消してしまっても大丈夫か？
	WCPPFLAGS += -fno-threadsafe-statics

	# note : clang++で-flto指定時に、LDFLAGSに -fuse-ld=lld を指定しないと
	#      MSYS2、Ubuntu 24.04のclang-18でのlinkに失敗する。
	#   ⇨ このオプションはそれ以前のclangでもつけて問題ないのでclangならば必ずつけるようにする。
	#   ⇨ gccでコンパイルする時にこのオプションをつけるとエラーになるので、gccの時はつけてはいけない。
	# note : macOSでは、デフォルトではclangのlinkerではなくld64を用いるので、この指定をするとエラーになる。(いまのところ)
	#   ⇨ よってTARGET_CPUにAPPLEの文字が入っている場合は、これを付与してはならない。
	ifeq (,$(findstring APPLE,$(TARGET_CPU)))
		LDFLAGS       += -fuse-ld=lld
	endif

else
	ifneq (,$(findstring g++,$(COMPILER)))
		# mingw g++ で AVX512 向けビルドを行おうとするとエラーになる問題の回避
		# https://stackoverflow.com/questions/43152633/invalid-register-for-seh-savexmm-in-cygwin
		# https://gcc.gnu.org/bugzilla/show_bug.cgi?id=65782
		WCPPFLAGS += -fno-asynchronous-unwind-tables

		# C++17のfilesystem
		# LDFLAGS += -lstdc++fs
	endif
	ifneq (,$(findstring em++,$(COMPILER)))
		EM_EXPORT_NAME=YaneuraOu
		EM_INITIAL_MEMORY_SIZE=$(shell if [ $(MATERIAL_LEVEL) -ge 5 ]; then echo 385875968; else echo 138412032; fi)
		CPPFLAGS += -Wno-unused-parameter
		# 🚧 ワークアラウンド : USE_WASM_SIMDは定義しない。
		#     nnue/wasm_simd.cppのカーネルは重みを行優先の配置で読むが、
		#     USE_SSE42からUSE_SSSE3が有効になるため、AffineTransform::GetWeightIndex()は
		#     重みをSSSE3向けに並べ替えて格納する。この不整合により、AffineTransformの
		#     出力が正しくならない。
		#     定義しなくても-msse4.2と-msimd128により、SSSE3向けの実装が
		#     wasm simd128にコンパイルされる。
		CPPFLAGS += -msimd128
		CPPFLAGS += -DUSE_SSE42 -msse4.2
		# Stockfish同様、WASMではRelaxedAtomicの軽量経路を使う。
		# ただしポインター幅より大きな型などは、RelaxedAtomic側の判定でatomicを維持する。
		CPPFLAGS += -pthread -DUSE_SLOPPY_ATOMICS
		CPPFLAGS += -s STRICT=1
		LDFLAGS += --pre-js wasm_pre.js
		# LDFLAGS += --preload-file eval/nn.bin
		LDFLAGS += -s MODULARIZE=1 -s EXPORT_NAME="$(EM_EXPORT_NAME)" -s ENVIRONMENT=web,worker,node
		LDFLAGS += -s PTHREAD_POOL_SIZE=32
		# -s PTHREAD_POOL_SIZE_STRICT=32
		LDFLAGS += -s FILESYSTEM=1 -s EXIT_RUNTIME=0 -s "EXPORTED_RUNTIME_METHODS=['FS','ccall']"
		LDFLAGS += -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=$(EM_INITIAL_MEMORY_SIZE) -s MAXIMUM_MEMORY=4294967296
		LDFLAGS += -s STACK_SIZE=67108864
		# LDFLAGS += -s PROXY_TO_PTHREAD
		# LDFLAGS += -s ALLOW_UNIMPLEMENTED_SYSCALLS
		# LDFLAGS += -s ASSERTIONS
		LDFLAGS += -s --closure 1
	endif
endif

# 64bit の詰将棋版は長手数の再帰に備えて 64 MiB を予約する。
# pthread の探索スレッドには thread_native.h で別途サイズを指定する。
ifeq ($(YANEURAOU_EDITION),YANEURAOU_MATE_ENGINE)
ifneq (,$(filter x86_64-% aarch64-% arm64-%,$(COMPILER_MACHINE)))
ifeq (,$(filter NO_SSE -m32 -mx32,$(TARGET_CPU) $(CPPFLAGS)))
    MATE_STACK_BYTES := 67108864
endif
endif
endif

TARGETDIR = .
ifneq (,$(findstring em++,$(COMPILER)))
	TARGET = $(TARGETDIR)/yaneuraou.js
else
	ifeq ($(OS),Windows_NT)
		CPPFLAGS += $(WCPPFLAGS)
		LDFLAGS += -static -Wl,--stack,$(or $(MATE_STACK_BYTES),25000000)
		# 32bit Windows版はworker/history/TT/NNUEで仮想アドレス空間を多く使う。
		# 64bit Windows上で2GB制限に当たらないよう large-address-aware を付ける。
		# 64bitビルドでは不要で、古いMSYS2/GCCのldでは未対応なので付けない。
		ifneq (,$(findstring i686,$(COMPILER_MACHINE) $(COMPILER)))
			LDFLAGS += -Wl,--large-address-aware
		endif
		TARGET = $(TARGETDIR)/YaneuraOu-by-gcc.exe
	else
		CPPFLAGS += -D_LINUX
		ifneq (,$(and $(MATE_STACK_BYTES),$(findstring linux,$(COMPILER_MACHINE))))
			# ELF の GNU_STACK に記録する。Linux の実行時の上限は ulimit -s にも依存する。
			LDFLAGS += -Wl,-z,stack-size=$(MATE_STACK_BYTES)
		endif
		TARGET = $(TARGETDIR)/YaneuraOu-by-gcc
	endif
endif

# リンク時最適化。
# CPPFLAGSとLDFLAGSの両方で-fltoを指定する必要がある。
# cf. https://gcc.gnu.org/onlinedocs/gcc-6.3.0/gcc/Optimize-Options.html#Optimize-Options
LTOFLAGS = -flto

# wstringを使うためにこのシンボル定義が必要。
CPPFLAGS  += -DUNICODE

# em++ では strip: -Wl,-s の指定はしない
ifeq (,$(findstring em++,$(COMPILER)))
# stripの指示。(実行ファイルのサイズを小さく)
LDFLAGS += -Wl,-s
endif

# mingw64では-D_WIN64,-D_WIN32は環境に応じて自動で設定されるので指定すべきではない。
# CPPFLAGS += -D_WIN64

# これを指定していると、各CPU向けの実行ファイルが生成されないので指定すべきではない。
# CPPFLAGS   += -march=native

# デバッグ情報を付加
# CPPFLAGS  += -g3 -ggdb

CPPFLAGS += -DNO_EXCEPTIONS
LDFLAGS += -lpthread
LDFLAGS += -v

OBJDIR   = ../obj
ifeq "$(strip $(OBJDIR))" ""
	OBJDIR = ..
endif

# 各実行で新しい作業ディレクトリを作り、通常ビルドや古いプロファイルと分離する。
PGO_DIR ?= $(OBJDIR)/pgo

#SOURCES  = $(wildcard *.cpp)
SOURCES  = \
	main.cpp                                                                   \
	types.cpp                                                                  \
	attacks.cpp                                                                \
	bitboard.cpp                                                               \
	misc.cpp                                                                   \
	movegen.cpp                                                                \
	position.cpp                                                               \
	usi.cpp                                                                    \
	usioption.cpp                                                              \
	thread.cpp                                                                 \
	tt.cpp                                                                     \
	movepick.cpp                                                               \
	timeman.cpp                                                                \
	memory.cpp                                                                 \
	engine.cpp                                                                 \
	score.cpp                                                                  \
	benchmark.cpp                                                              \
	tune.cpp                                                                   \
	book/book.cpp                                                              \
	book/apery_book.cpp                                                        \
	book/policybook.cpp                                                        \
	extra/bitop.cpp                                                            \
	extra/generic_thread.cpp                                                   \
	extra/tools.cpp                                                            \
	extra/system_io.cpp                                                            \
	extra/parser.cpp                                                            \
	extra/long_effect.cpp                                                      \
	extra/sfen_packer.cpp                                                      \
	mate/mate.cpp                                                              \
	mate/mate1ply_without_effect.cpp                                           \
	mate/mate1ply_with_effect.cpp                                              \
	mate/mate_solver.cpp                                                       \
	evaluate.cpp                                                          \
	eval/material/evaluate_material.cpp                                        \
	testcmd/unit_test.cpp                                                      \
	testcmd/position_test.cpp                                                  \
	testcmd/mate_test_cmd.cpp                                                  \
	testcmd/normal_test_cmd.cpp                                                

CUDA_SOURCES =

OBJC_SOURCES =

ifeq (,)
	SOURCES  +=                                                                \
		book/makebook.cpp                                                      \
		book/makebook2025.cpp
endif

ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_KPPT)
	SOURCES  +=                                                                \
		eval/kppt/evaluate_kppt.cpp                                            \
		engine/yaneuraou-engine/yaneuraou-engine.cpp \
		engine/yaneuraou-engine/qsearch_psv.cpp \
		engine/yaneuraou-engine/yaneuraou-search.cpp
endif

ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_KPP_KKPT)
	SOURCES  +=                                                                \
		eval/kppt/evaluate_kppt.cpp                                            \
		eval/kpp_kkpt/evaluate_kpp_kkpt.cpp                                    \
		engine/yaneuraou-engine/yaneuraou-engine.cpp \
		engine/yaneuraou-engine/qsearch_psv.cpp \
		engine/yaneuraou-engine/yaneuraou-search.cpp
endif

ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_MATERIAL)
	SOURCES  +=                                                                \
		engine/yaneuraou-engine/yaneuraou-engine.cpp \
		engine/yaneuraou-engine/qsearch_psv.cpp \
		engine/yaneuraou-engine/yaneuraou-search.cpp

	CPPFLAGS += -DMATERIAL_LEVEL=$(MATERIAL_LEVEL)
endif

ifneq (,$(findstring YANEURAOU_ENGINE_DEEP,$(YANEURAOU_EDITION)))
	ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_DEEP)
	else
		# YANEURAOU_EDITIONがYANEURAOU_ENGINE_DEEPの後ろに文字が入っている名前なら、
		# とりあえず"YANEURAOU_ENGINE_DEEP"というシンボルを定義してやる。
		CPPFLAGS += -DYANEURAOU_ENGINE_DEEP

		ifneq (,$(findstring TENSOR_RT,$(YANEURAOU_EDITION)))
			CPPFLAGS      += -DTENSOR_RT
			NVCC_CPPFLAGS += -DTENSOR_RT
			LDFLAGS       += -lnvinfer -lnvonnxparser -lcudart

			# YANEURAOU_EDITIONのなかにUBUNTUと言う文字列が含まれているならlinkerなどの設定をしてやる。
			ifneq (,$(findstring UBUNTU,$(YANEURAOU_EDITION)))
				CPPFLAGS += -I/usr/local/cuda/include
				LDFLAGS  += -L/usr/local/cuda/lib64
				LDFLAGS  += -L/usr/local/cuda/lib64/stubs
			endif

			CUDA_SOURCES += eval/deep/unpack.cu

		else ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_DEEP_ORT_CPU)
			CPPFLAGS += -DONNXRUNTIME -DORT_NO_EXCEPTIONS -DORT_CPU
			LDFLAGS += -lonnxruntime

		else ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_DEEP_ORT_DML)
			CPPFLAGS += -DONNXRUNTIME -DORT_NO_EXCEPTIONS -DORT_DML
			LDFLAGS += -lonnxruntime

		else ifeq ($(YANEURAOU_EDITION),YANEURAOU_ENGINE_DEEP_COREML)
			CPPFLAGS += -DCOREML
			LDFLAGS += -framework Foundation -framework CoreML
			OBJC_SOURCES += eval/deep/nn_coreml.mm

		endif

	endif

	# 大して大きなファイルではないので全部追加する。
	SOURCES += \
		eval/deep/nn_types.cpp                                          \
		eval/deep/nn.cpp                                                \
		eval/deep/nn_onnx_runtime.cpp                                   \
		eval/deep/nn_tensorrt.cpp                                       \
		engine/dlshogi-engine/dlshogi_searcher.cpp                      \
		engine/dlshogi-engine/PrintInfo.cpp                             \
		engine/dlshogi-engine/UctSearch.cpp                             \
		engine/dlshogi-engine/Node.cpp                                  \
		engine/dlshogi-engine/PvMateSearch.cpp                          \
		engine/dlshogi-engine/FukauraOuEngine.cpp                       \
		engine/dlshogi-engine/FukauraOuWorker.cpp                       \
		engine/dlshogi-engine/SearchOptions.cpp

endif

ifeq ($(DUAL_ENGINE),1)
ifeq (,$(filter SFNN%,$(NNUE_ARCH_UPPER)))
$(error DUAL_ENGINE=1 requires a YANEURAOU_ENGINE_SFNN_... edition)
endif
# 実験用: 通常のSFNNアーキテクチャを固定したまま、ふかうら王のCPU版も同じ実行ファイルに含める。
CPPFLAGS += -DYANEURAOU_DUAL_ENGINE -DYANEURAOU_ENGINE_DEEP -DONNXRUNTIME -DORT_NO_EXCEPTIONS -DORT_CPU
LDFLAGS += -lonnxruntime
SOURCES += \
		eval/deep/nn_types.cpp \
		eval/deep/nn.cpp \
		eval/deep/nn_onnx_runtime.cpp \
		eval/deep/nn_tensorrt.cpp \
		engine/dlshogi-engine/dlshogi_searcher.cpp \
		engine/dlshogi-engine/PrintInfo.cpp \
		engine/dlshogi-engine/UctSearch.cpp \
		engine/dlshogi-engine/Node.cpp \
		engine/dlshogi-engine/PvMateSearch.cpp \
		engine/dlshogi-engine/FukauraOuEngine.cpp \
		engine/dlshogi-engine/FukauraOuWorker.cpp \
		engine/dlshogi-engine/SearchOptions.cpp
endif

ifneq (,$(IS_NNUE_EDITION))
	ifeq ($(ENGINE_ARCH_UPPER),NNUE)
	else
		# architecture名に応じて、従来NNUEとSFNNの構成を切り替える。
		ifneq (,$(filter SFNN%,$(NNUE_ARCH_UPPER)))
			CPPFLAGS += -DYANEURAOU_ENGINE_SFNN
			ifneq (,$(filter SFNNV20_HALFKPE9_%,$(NNUE_ARCH_UPPER)))
				CPPFLAGS += -DLONG_EFFECT_LIBRARY -DUSE_BOARD_EFFECT_PREV
			endif
		else
			CPPFLAGS += -DYANEURAOU_ENGINE_NNUE
		endif

		ifeq ($(ENGINE_ARCH_UPPER),NNUE_KP256)
			CPPFLAGS += -DEVAL_NNUE_KP256

		else ifeq ($(ENGINE_ARCH_UPPER),NNUE_HALFKPE9)
			CPPFLAGS += -DEVAL_NNUE_HALFKPE9

		else ifeq ($(ENGINE_ARCH_UPPER),NNUE_HALFKP_VM_256X2_32_32)
			CPPFLAGS += -DEVAL_NNUE_HALFKP_VM_256X2_32_32

		else
			# 知らないNNUEのarchitectureなので、architecture headerを動的に生成する。
			ARCH_HEADER_FILE = \"architectures/$(NNUE_ARCH).h\"
			CPPFLAGS += -DNNUE_ARCHITECTURE_HEADER=$(ARCH_HEADER_FILE)
			ARCH_GEN_SCRIPT = $(PYTHON) ../tools/build/nnue_arch_gen.py $(NNUE_ARCH) nnue/architectures

			# SFNN_* の層形状に応じたSIMD経路を選択する。
			ifneq (,$(filter SFNN%,$(NNUE_ARCH_UPPER)))
				ifneq (,$(findstring _7_,$(NNUE_ARCH_UPPER)))
					CPPFLAGS += -DNNUE_SFNN_HIDDEN1_7
				endif
			endif
		endif
	endif

	# 大して大きなファイルではないので全部してしまう。
	SOURCES += \
		nnue/network.cpp                                     \
		nnue/nnue_test_command.cpp                                 \
		nnue/features/k.cpp                                        \
		nnue/features/p.cpp                                        \
		nnue/features/a2.cpp                                       \
		nnue/features/half_kp.cpp                                  \
		nnue/features/half_ka1.cpp                                 \
		nnue/features/half_ka_hm1.cpp                              \
		nnue/features/half_ka2.cpp                                 \
		nnue/features/half_ka_hm2.cpp                              \
		nnue/features/half_kp_vm.cpp                               \
		nnue/features/half_relative_kp.cpp                         \
		nnue/features/half_kpe9.cpp                                \
		nnue/features/pe9.cpp                                      \
		engine/yaneuraou-engine/yaneuraou-engine.cpp \
		engine/yaneuraou-engine/qsearch_psv.cpp \
		engine/yaneuraou-engine/yaneuraou-search.cpp

	ifneq (,$(findstring em++,$(COMPILER)))
		SOURCES += \
			nnue/wasm_simd.cpp
	endif
	ifeq ($(EVAL_EMBEDDING),ON)
		CPPFLAGS += -DNNUE_EMBEDDING
		ifneq (,$(findstring em++,$(COMPILER)))
			# 📝 incbin.hによるパラメーターの埋め込みは、.incbinで置いたデータシンボルを
			#     wasm-ldがリンクできないため使えない。代わりに、パラメーターを文字列リテラルとして
			#     持つembedded_nnue.cppをリンクする。このファイルはtools/build/wasm_build.jsが生成する。
			SOURCES += \
				nnue/embedded_nnue.cpp
		endif
	endif
endif

ifeq ($(YANEURAOU_EDITION),YANEURAOU_MATE_ENGINE)
	SOURCES += \
		engine/yaneuraou-mate-engine/yaneuraou-mate-search.cpp
endif

ifeq ($(YANEURAOU_EDITION),USER_ENGINE)
	SOURCES += \
		engine/user-engine/user-search.cpp
endif


ifneq ($(ENGINE_NAME),)
	CPPFLAGS += -DENGINE_NAME_FROM_MAKEFILE=$(ENGINE_NAME)
endif


# 開発用branch
ifneq (,$(findstring dev,$(ENGINE_BRANCH)))
	# SuperSort使ってみよう。
	CPPFLAGS += -DDEV_BRANCH
endif

# abe
ifneq (,$(findstring abe,$(ENGINE_BRANCH)))
	CPPFLAGS += -DPV_OUTPUT_DRAW_ONLY
endif


# CPU判別

# TARGET_CPUシンボルを定義してやる。
CPPFLAGS += -DTARGET_CPU=\"$(TARGET_CPU)\"

# AMD Ryzenシリーズ

# ZEN1/ZEN2はBMI2命令を使わずPEXTはSoftware Emulationしたほうが速い。
# USE_BMI2を指定しなければ、PEXTを使う箇所ではソフトウェア実装を使用する。
# 飛車・角の利き計算は、BMI2の有無によらずQugiy系の実装を使用する。
# ZEN3でPEXTの速度がまともになったらしいのでZEN3以降ではBMI2命令を使うようにする。

ifeq ($(TARGET_CPU),ZEN1)
	CPPFLAGS += -DUSE_AVX2 -mbmi -mno-bmi2 -mavx2 -march=znver1

else ifeq ($(TARGET_CPU),ZEN2)
	CPPFLAGS += -DUSE_AVX2 -mbmi -mno-bmi2 -mavx2 -march=znver2

else ifeq ($(TARGET_CPU),ZEN3)
	CPPFLAGS += -DUSE_AVX2 -DUSE_BMI2 -mbmi -mbmi2 -mavx2 -march=znver3

else ifeq ($(TARGET_CPU),ZEN3AVX512VNNI)
	CPPFLAGS += -DUSE_AVX512 -DUSE_BMI2 -DUSE_VNNI -march=znver3 -mbmi -mbmi2 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mprefer-vector-width=512

# それ以外は、AVX512,AVX2,SSE4.2,SSE4.1,SSE2のように利用できるCPU拡張命令で振り分ける。
# AVX2より上位のCPUなら普通は(Intel系なら)BMI2命令を使ったほうが速いので"USE_BMI2"を指定しておく。

# メモ) AVX512について
#   skylake     : -DUSE_AVX512 -DUSE_AVX512VLBWDQ -march=skylake-avx512
#   cascadelake : -DUSE_AVX512 -DUSE_AVX512VLBWDQ -DUSE_VNNI -march=cascadelake
#   icelake     : -DUSE_AVX512 -DUSE_AVX512VLBWDQ -DUSE_VNNI -DUSE_AVX512VBMI -DUSE_AVX512IFMA -USE_GFNI -march=icelake-client

else ifeq ($(TARGET_CPU),AVX512VNNI)

	CPPFLAGS += -DUSE_AVX512 -DUSE_BMI2 -DUSE_VNNI -march=cascadelake
	# NNUEのコード、USE_VNNIが指定されているとVNNI対応のコードになる。
	# cascadelakeとicelakeとの違いがあるのかは知らないので、cascadelakeのみでいいや。

else ifeq ($(TARGET_CPU),AVXVNNI)
	CPPFLAGS += -DUSE_AVX2 -DUSE_BMI2 -DUSE_VNNI -DUSE_AVXVNNI -march=alderlake
	# NNUEのコード、USE_VNNIが指定されているとVNNI対応のコードになる。
	# Intel Alder Lake、Sapphire Rapids 以降追加の命令群。LLVM12, GCC11 以降。
	# AVXVNNI (AVX2VNNI という表記も有り?) は AVX512VNNIの256bit幅以下限定版。

else ifeq ($(TARGET_CPU),AVX512)

	CPPFLAGS += -DUSE_AVX512 -DUSE_BMI2 -march=skylake-avx512

else ifeq ($(TARGET_CPU),AVX2)
	CPPFLAGS += -DUSE_AVX2 -DUSE_BMI2 -mbmi -mbmi2 -mavx2 -march=corei7-avx

else ifeq ($(TARGET_CPU),SSE42)
	CPPFLAGS += -DUSE_SSE42 -msse4.2 -march=corei7

else ifeq ($(TARGET_CPU),SSE41)
	CPPFLAGS += -DUSE_SSE41 -msse4.1 -march=core2

else ifeq ($(TARGET_CPU),SSSE3)
	CPPFLAGS += -DUSE_SSSE3 -msse3 -march=core2

else ifeq ($(TARGET_CPU),SSE2)
	CPPFLAGS += -DUSE_SSE2 -msse2 -march=core2

else ifeq ($(TARGET_CPU),NO_SSE)
	# 32bit用。-m32は、MSYS2 MinGW-64だと無視されるので、
	# MinGW-64の32bit環境用でコンパイルする必要がある。
	CPPFLAGS += -DNO_SSE -m32 -march=pentium3
else ifeq ($(TARGET_CPU),GRAVITON2)
	# for Amazon Web Servece EC2, the Graviton2 CPU [M6g/M6gd, C6g/C6gd/C6gn, R6g/R6gd, T4g, X2gd] instances
	# https://github.com/aws/aws-graviton-getting-started/blob/main/c-c++.md
	CPPFLAGS += -DIS_64BIT -DUSE_NEON=8 -march=armv8.2-a+fp16+rcpc+dotprod+crypto
else ifeq ($(TARGET_CPU),WINARM64)
	# Windows ARM64 baseline. Stockfishのarmv8相当。
	CPPFLAGS += -DIS_64BIT -DUSE_NEON=8
else ifeq ($(TARGET_CPU),ARMV8)
	# Generic AArch64 baseline. Stockfishのarmv8相当。
	CPPFLAGS += -DIS_64BIT -DUSE_NEON=8
else ifeq ($(TARGET_CPU),ARMV8_DOTPROD)
	# ARMv8 + Int8 dot product. Stockfishのarmv8-dotprod相当。
	CPPFLAGS += -DIS_64BIT -DUSE_NEON=8 -DUSE_NEON_DOTPROD -march=armv8.2-a+dotprod
else ifeq ($(TARGET_CPU),RISCV64_RVV)
	# RISC-V 64bit + RVV 1.0。対応するRISC-V向けコンパイラーを指定する。
	CPPFLAGS += -DIS_64BIT -DNO_SSE -DUSE_RVV=1 -march=rv64gcv
else ifeq ($(TARGET_CPU),LOONGARCH64_LSX)
	# LoongArch 64bit + LSX。LSX対応のLoongArch向けコンパイラーを指定する。
	CPPFLAGS += -DIS_64BIT -DNO_SSE -DUSE_LSX=1 -mlsx
else ifeq ($(TARGET_CPU),LOONGARCH64_LASX)
	# LoongArch 64bit + LASX。LASX対応のLoongArch向けコンパイラーを指定する。
	CPPFLAGS += -DIS_64BIT -DNO_SSE -DUSE_LASX=1 -mlasx
else ifeq ($(TARGET_CPU),APPLEAVX2)
	CPPFLAGS += -DIS_64BIT -DUSE_AVX2 -DUSE_BMI2 -target x86_64-apple-macos11 -mbmi -mbmi2 -mavx2 -mpopcnt
else ifeq ($(TARGET_CPU),APPLESSE42)
	CPPFLAGS += -DIS_64BIT -DUSE_SSE42 -target x86_64-apple-macos11
else ifeq ($(TARGET_CPU),APPLEM1)
	CPPFLAGS += -DIS_64BIT -DUSE_NEON -target arm64-apple-macos11
else ifeq ($(TARGET_CPU),WASM)

else ifeq ($(TARGET_CPU),OTHER)
	CPPFLAGS += -DNO_SSE

endif

# YANEURAOU_EDITION , CPUターゲット名 などのシンボルをコンパイル時に定義してやる。
CPPFLAGS += -D$(YANEURAOU_EDITION) -DTARGET_CPU=\"$(TARGET_CPU)\"
NVCC_CPPFLAGS += -D$(YANEURAOU_EDITION) -DTARGET_CPU=\"$(TARGET_CPU)\"

# config.h で USE_MATE_DFPN が有効になるNNUE・SFNN・詰将棋版・ふかうら王（兼用版を含む）と明示指定時のみ。
ifneq (,$(filter -DYANEURAOU_ENGINE_NNUE -DYANEURAOU_ENGINE_SFNN -DYANEURAOU_MATE_ENGINE -DYANEURAOU_ENGINE_DEEP -DUSE_MATE_DFPN -DUSE_MATE_DFPN=%,$(CPPFLAGS)))
	SOURCES += mate/gps_dfpn/osl_arena_map.cpp
endif

ifeq ($(DUAL_ENGINE_SMOKE),1)
ifneq ($(DUAL_ENGINE),1)
$(error DUAL_ENGINE_SMOKE=1 requires DUAL_ENGINE=1)
endif
# テスト専用のmainで両エンジンを同時に起動する。
SOURCES := $(filter-out main.cpp,$(SOURCES)) testcmd/dual_engine_smoke.cpp
endif

ifeq ($(MATE_ENGINE_INSTANCE_SMOKE),1)
ifneq ($(YANEURAOU_EDITION),YANEURAOU_MATE_ENGINE)
$(error MATE_ENGINE_INSTANCE_SMOKE=1 requires YANEURAOU_ENGINE_MATE or YANEURAOU_MATE_ENGINE)
endif
# 実装ファイルをテスト側で読み込み、２つの詰将棋エンジンを検証する。
SOURCES := $(filter-out main.cpp engine/yaneuraou-mate-engine/yaneuraou-mate-search.cpp,$(SOURCES)) testcmd/mate_engine_instance_smoke.cpp
endif

ifeq ($(GPS_ENGINE_INTERFACE_CORPUS),1)
ifeq ($(MATE_ENGINE_INSTANCE_SMOKE),1)
$(error GPS_ENGINE_INTERFACE_CORPUS and MATE_ENGINE_INSTANCE_SMOKE cannot be combined)
endif
ifneq ($(YANEURAOU_EDITION),YANEURAOU_MATE_ENGINE)
$(error GPS_ENGINE_INTERFACE_CORPUS=1 requires YANEURAOU_ENGINE_MATE or YANEURAOU_MATE_ENGINE)
endif
# USI経由と直接呼び出しの局面集比較用main。
SOURCES := $(filter-out main.cpp,$(SOURCES)) testcmd/gps_engine_interface_corpus.cpp
endif

OBJECTS  = $(addprefix $(OBJDIR)/, $(SOURCES:.cpp=.o))
CUDA_OBJECTS = $(addprefix $(OBJDIR)/, $(CUDA_SOURCES:.cu=.o))
OBJC_OBJECTS = $(addprefix $(OBJDIR)/, $(OBJC_SOURCES:.mm=.o))
DEPENDS  = $(OBJECTS:.o=.d) $(OBJC_OBJECTS:.o=.d)

# コマンド変更を検出するため、通常ビルドではcleanを強制しない。
all: $(TARGET)
.PHONY : all normal tournament prof profgen profuse pgo clean run_python_script FORCE

.DELETE_ON_ERROR:

pound     := \#
backslash := $(strip \ )
define newline


endef

# A *.cmd file is a small Makefile stub which keeps the (escaped) command that
# is used to build the target (either *.o or the engine executable).
# 各ターゲットの隣にコマンドを記録し、フラグやコンパイラーが変われば再ビルドする。

escape_cmd = \
  $(subst $(newline),$$(newline),\
  $(subst $(pound),$$(pound),\
  $(subst $(backslash),$$(backslash),\
  $(subst $$,$$$$,$(1)))))

cmd_file = $(dir $(1)).$(notdir $(1)).cmd
# C:/...のコロンを変数名に残すと、ターゲット固有変数として解釈されるため符号化する。
cmd_key = saved_cmd_$(subst :,%3A,$(1))
cmd_record = $(call shell_quote,$(1)) $(call shell_quote,$(compiler_path)) $(call shell_quote,$(compiler_version))$(if $(2), $(call shell_quote,$(2)))
check_force = $(if $(and $(wildcard $@),$(findstring $(1),$($(call cmd_key,$@))),$(findstring $($(call cmd_key,$@)),$(1))),,FORCE)

make_short_flags = $(filter-out -%,$(firstword $(MAKEFLAGS)))
make_inspection = $(strip $(foreach mode,n q t,$(findstring $(mode),$(make_short_flags))))

ifeq ($(OS),Windows_NT)
# MinGWの長いリンク命令を表示・実行・記録用に1つのシェル行へ3重に埋め込むと、
# Windows/MSYS2の起動経路で引用符付きコマンドが壊れる。表示と記録はmake自身で行う。
# Stockfishの通常の相対パスと異なり、やねうら王のWindows CIは長い絶対パスのOBJDIRを使う。
# .dは独立したファイルなので、.cmd.tmpを先に書き、ビルド成功時だけ公開できる。
# レシピは実行前に展開されるため、$(file)用のディレクトリも展開時に用意する。
define build_and_record
$(if $(make_inspection),$(1),$(if $(findstring s,$(make_short_flags)),,$(info $(1)))$(if $(wildcard $(dir $@)),,$(shell mkdir -p $(call shell_quote,$(dir $@))))$(file >$(call cmd_file,$@).tmp,$(call cmd_key,$@) := $(call escape_cmd,$(call cmd_record,$(1),$(2))))rm -f $(call shell_quote,$(call cmd_file,$@))
$(1)
mv -f $(call shell_quote,$(call cmd_file,$@).tmp) $(call shell_quote,$(call cmd_file,$@)))
endef
else
build_and_record = $(if $(findstring s,$(make_short_flags)),,printf '%s\n' $(call shell_quote,$(1)) &&) \
	record=$(call shell_quote,$(call cmd_file,$@)) && \
	rm -f "$$record" "$$record.tmp" && \
	$(1) && \
	$(if $(3),test -s "$$record.tmp" &&) \
	printf '\n%s\n' $(call shell_quote,$(call cmd_key,$@) := $(call escape_cmd,$(call cmd_record,$(1),$(2)))) \
	  $(if $(3),$(call shell_quote,$(call escape_cmd,$(3)):)) >> "$$record.tmp" && \
	mv -f "$$record.tmp" "$$record"
endif

compiler_path := $(realpath $(shell command -v $(call shell_quote,$(firstword $(COMPILER))) 2>/dev/null))
compiler_version := $(shell $(COMPILER) --version 2>/dev/null)
ifneq ($(strip $(CUDA_OBJECTS)),)
  nvcc_path := $(realpath $(shell command -v nvcc 2>/dev/null))
  nvcc_version := $(shell nvcc --version 2>/dev/null)
endif

tracked_targets := $(TARGET) $(OBJECTS) $(CUDA_OBJECTS) $(OBJC_OBJECTS)
CMD_FILES = $(foreach target,$(tracked_targets),$(call cmd_file,$(target)))
ifneq ($(MAKECMDGOALS),clean)
  -include $(CMD_FILES)
endif

.SECONDEXPANSION:

ifneq (,$(findstring em++,$(COMPILER)))
ifeq ($(YANEURAOU_EDITION),YANEURAOU_MATE_ENGINE)
# 巨大な Position::UnitTest の最適化で emsdk 3.1.43 の wasm-ld が約12GiBを消費する。
# -fno-lto だけでは clang 側に負荷が移るため、テスト用の翻訳単位だけ最適化を外す。
$(OBJDIR)/testcmd/position_test.o: override CPPFLAGS += -fno-lto -O0
endif
endif

link_cmd = $(COMPILER) -o $@ $(OBJECTS) $(CUDA_OBJECTS) $(OBJC_OBJECTS) $(LDFLAGS) $(CPPFLAGS) $(LIBS)
compile_cpp_cmd = $(COMPILER) $(CPPFLAGS) $(INCLUDE) -o $@ -c $*.cpp
compile_cuda_cmd = nvcc $(NVCC_CPPFLAGS) $(INCLUDE) -o $@ $*.cu
compile_objc_cmd = $(COMPILER) $(CPPFLAGS) -fobjc-arc $(INCLUDE) -o $@ -c $*.mm

$(TARGET): $(OBJECTS) $(CUDA_OBJECTS) $(OBJC_OBJECTS) $$(call check_force,$$(call cmd_record,$$(link_cmd)))
ifeq (,$(make_inspection))
	+@$(call build_and_record,$(link_cmd))
else
	@$(call build_and_record,$(link_cmd))
endif

$(OBJDIR)/%.o: %.cpp $$(call check_force,$$(call cmd_record,$$(compile_cpp_cmd)))
	@[ -d $(dir $@) ] || mkdir -p $(dir $@)
	@$(call build_and_record,$(compile_cpp_cmd))

$(OBJDIR)/%.o: %.cu $$(call check_force,$$(call cmd_record,$$(compile_cuda_cmd),$$(nvcc_path) $$(nvcc_version)))
	@[ -d $(dir $@) ] || mkdir -p $(dir $@)
	@$(call build_and_record,$(compile_cuda_cmd),$(nvcc_path) $(nvcc_version))

$(OBJDIR)/%.o: %.mm $$(call check_force,$$(call cmd_record,$$(compile_objc_cmd)))
	@[ -d $(dir $@) ] || mkdir -p $(dir $@)
	@$(call build_and_record,$(compile_objc_cmd))

FORCE:

# https://gcc.gnu.org/onlinedocs/gcc/x86-Options.html


# ビルドターゲット

# Pythonスクリプトを実行する共通のターゲット
run_python_script:
ifneq ($(ARCH_GEN_SCRIPT),)
	$(ARCH_GEN_SCRIPT)
endif

# 通常使用。
normal: run_python_script
	$(MAKE) CPPFLAGS=$(call shell_quote,$(CPPFLAGS) $(LTOFLAGS)) LDFLAGS=$(call shell_quote,$(LDFLAGS) $(LTOFLAGS)) $(TARGET)

# トーナメント用
tournament: run_python_script
	$(MAKE) CPPFLAGS=$(call shell_quote,$(CPPFLAGS) $(LTOFLAGS) -DFOR_TOURNAMENT) LDFLAGS=$(call shell_quote,$(LDFLAGS) $(LTOFLAGS)) $(TARGET)

# gprof用の計測ビルド。
prof:
	$(MAKE) CPPFLAGS='$(CPPFLAGS) -pg' tournament

PGO_COMMAND = $(PYTHON) ../tools/build/pgo.py \
	--make $(call shell_quote,$(MAKE)) \
	--compiler $(call shell_quote,$(COMPILER)) \
	--edition $(call shell_quote,$(YANEURAOU_EDITION)) \
	--cpu $(call shell_quote,$(TARGET_CPU)) \
	--target $(call shell_quote,$(TARGET)) \
	--work-dir $(call shell_quote,$(PGO_DIR)) \
	--cppflags=$(call shell_quote,$(EXTRA_CPPFLAGS)) \
	--ldflags=$(call shell_quote,$(EXTRA_LDFLAGS)) \
	--eval-dir $(call shell_quote,$(PGO_EVAL_DIR)) \
	--bench $(call shell_quote,$(PGO_BENCH)) \
	--timeout $(call shell_quote,$(PGO_TIMEOUT)) \
	--profdata $(call shell_quote,$(PGO_PROFDATA))

# 個別実行も可能。profgenの出力で手動訓練した後、同じ設定でprofuseを呼ぶ。
profgen:
	+$(PGO_COMMAND) generate

profuse:
	+$(PGO_COMMAND) use

# 計測用ビルド→benchによる訓練→集約→本番ビルドをすべてtournamentで行う。
pgo:
	+$(PGO_COMMAND) all

clean:
	rm -f $(OBJECTS) $(CUDA_OBJECTS) $(OBJC_OBJECTS) $(DEPENDS) $(TARGET) ${OBJECTS:.o=.gcda} $(CMD_FILES) $(addsuffix .tmp,$(CMD_FILES))

-include $(DEPENDS)
