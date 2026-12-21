# ビルド用スクリプト

Linux・Windows・Android・WebAssembly向けのビルド補助ツールです。コマンド例はリポジトリのルート（`source/`と`tools/`がある場所）から実行します。

## 目次

- [Linux・Windows](#ビルド)
- [NNUE/SFNNの生成ツール](#nnuesfnnの生成ツール)
- [PGO](#pgo)
- [Android](#android)
- [WebAssembly](#webassembly)

## ビルド

### 実験用の両エンジン同時ビルド

Linux の ONNX Runtime CPU 版を用意し、`source/` で次のように指定すると、固定した SFNN とふかうら王を同じ実行ファイルに組み込めます。`ORT_DIR` は ONNX Runtime の `include/` と `lib/` を含むディレクトリです。

```sh
make -C source -j8 normal COMPILER=clang++ TARGET_CPU=AVX2 \
  YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfka2_1024_7_64_k3k3z \
  DUAL_ENGINE=1 \
  EXTRA_CPPFLAGS="-I$ORT_DIR/include" \
  EXTRA_LDFLAGS="-L$ORT_DIR/lib -Wl,-rpath,$ORT_DIR/lib"
```

通常の USI エントリーポイントはやねうら王です。同一プロセスで両方を起動する実験用のテストは、上記に `DUAL_ENGINE_SMOKE=1` と別の `OBJDIR`、`TARGET` を加えてビルドし、生成した実行ファイルに SFNN の評価関数ディレクトリと ONNX モデルファイルを順に渡します。このテストは同時探索、それぞれの停止・再開、片方の再初期化や破棄の間ももう片方が探索を続けられることを確認します。両者を操作する USI インターフェースはまだ実装していません。

テストの末尾に `--pv-mate` を指定すると、ふかうら王の PV 詰み探索を有効にした同時実行も確認できます。
`--reload-eval DIR` を指定すると、同じ SFNN 構成の別の評価関数へ切り替えて探索し、元に戻ることも確認します。ふかうら王が探索中の場合も切り替え、探索の継続を確認します。２つの評価関数は異なる内容である必要があります。
さらに `--split-numa POLICY` を指定すると、読み替え時に２ノードの NUMA 設定も適用し、各ノードへのスレッド割り当てと評価関数の複製内容を確認します。CI では利用可能な CPU が２個以上ある場合、それぞれを別の論理ノードに割り当てます。

Linux の ONNX Runtime CPU 用 CI では、この同時利用テストをビルドします。さらに一時コピーにダミー SFNN 評価関数とテスト用の定数推論を組み込み、同時探索と停止・破棄を実行します。評価関数ファイルが存在しない場合、途中で切れている場合、ヘッダーが異常な場合のエラー通知も検査します。実際の ONNX モデルを使った推論はこの CI テストの対象外です。

MinGW-w64 による Windows x64 向けクロスビルドも、ONNX Runtime 1.12.1 の Windows 用インポートライブラリとヘッダーを使って CI で確認します。上記の `COMPILER` を `x86_64-w64-mingw32-g++-posix` に変え、`OS=Windows_NT` と Windows 用 `ORT_DIR` を指定します。実行時には対応する `onnxruntime.dll` も必要です。Windows 上での同時利用テストの実行は未確認です。

CI では SFNN 2304 progress8 の通常探索もビルドし、ダミー評価関数での探索と `progress.bin` の欠落・途中切れ・非数値に対するエラー通知を確認します。

ふかうら王は汎用スレッドプールを使用します。Wasmでのスレッド動作はテスト専用のダミー推論で確認しますが、実際のWasm向け推論バックエンドは用意していません。汎用プールを使用するエンジンからそのプールを取得するには `IEngine::get_generic_threads()` を使います。通常探索のプールは `get_threads()` で取得し、そのプールを持たないエンジンでは `nullptr` です。

やねうら王詰将棋エンジン（`YANEURAOU_MATE_ENGINE`）はネイティブ版・Wasm 版ともに汎用プールを使用します。既定の探索は `GPSdfpn` の `AnyMate` です。[ソルバーと最短手順の設定](../../source/mate/gps_dfpn/README.md)を参照してください。

詰将棋エンジン２個の独立性は、`YANEURAOU_EDITION=YANEURAOU_MATE_ENGINE` に `MATE_ENGINE_INSTANCE_SMOKE=1` と専用の `OBJDIR`・`TARGET` を指定してビルドし、生成した実行ファイルを起動して確認できます。

ユーザーエンジンはネイティブと Wasm の両方で汎用プールを使います。Wasm では USI コマンドを専用スレッドで直列に処理し、プールの待機中もブラウザのイベント処理を継続します。`tools/tests/wasm/wasm_generic_user_smoke.js` は Wasm の実行ファイルを引数に受け、スレッド数の変更と探索を確認します。

`Engine` の派生クラスは `resize_threads()` と `go()` を実装し、使用するプールの初期化と探索開始を行います。既定のダミー Worker は生成されません。停止・待機を含む構成と実装例は [エンジンとスレッドの構成](../../source/engine/README.md) を参照してください。

NNUE/SFNNを持つエンジンでは `get_network()` が評価関数へのポインタを返します。NNUE/SFNNを所有しないエンジンでは `nullptr` です。

詰将棋エンジンの Wasm 版ではユーザーエンジンと同様に USI コマンドを専用スレッドで処理します。`tools/tests/wasm/wasm_generic_mate_smoke.js` は詰将棋エンジンの探索、スレッド数変更、停止と再探索を確認します。

`source/Makefile`はコンパイル・リンクのコマンドを出力ファイルの隣の`.cmd`ファイルへ記録します。コンパイラー・CPU・フラグを変えると、必要なオブジェクトを再コンパイルします。リンク設定だけの変更では再リンクし、同じ設定での再実行では既存の成果物を再利用します。`make clean`で記録も削除できます。

各スクリプトに列挙されたエディション・コンパイラ・CPU・makeターゲットの組み合わせをビルドします。引数を省略すると多数の組み合わせが対象になるので、単一構成を作る場合は条件を指定してください。

| ファイル | 実行環境・役割 | 出力先（リポジトリルート基準） |
| --- | --- | --- |
| [build.sh](build.sh) | LinuxのBash向け。`make`、Clang/GCCなどを使う一括ビルド。GitHub Actionsでも使用。 | `build/<OS>/<edition別ディレクトリ>/`。OSの既定値は`linux`。 |
| [mingw_gcc.sh](mingw_gcc.sh) | Linux上からMinGW-w64でWindows向けにクロスビルド。既定コンパイラは`x86_64-w64-mingw32-g++-posix`と`i686-w64-mingw32-g++-posix`。 | `build/mingw/<edition別ディレクトリ>/` |
| [msys2_build.sh](msys2_build.sh) | WindowsのMSYS2 / MinGW向け。`mingw32-make`、Clang/GCCを使用。 | `build/windows/<edition別ディレクトリ>/` |
| [msys2_build32.sh](msys2_build32.sh) | MSYS2 / MinGWの32bit版。`TARGET_CPU=NO_SSE`でビルド。 | `build/windows/<edition別ディレクトリ>/` |
| [msys2_build.ps1](msys2_build.ps1) | PowerShellから`msys2_shell.cmd`を呼ぶWindowsビルド。構成ごとに一時ディレクトリを使用し、PowerShell 7以上では複数構成を並列処理。 | `build/windows/<edition別ディレクトリ>/` |

### Bash版の指定方法

| オプション | 意味 | 対応スクリプト |
| --- | --- | --- |
| `-e` | エディションの選択 | 上記Bash版すべて |
| `-c` | コンパイラの選択 | 上記Bash版すべて |
| `-t` | makeターゲット（`normal`、`tournament`など）の選択 | 上記Bash版すべて |
| `-a` | CPUターゲットの選択 | `build.sh`、`mingw_gcc.sh`、`msys2_build.sh` |
| `-x` | makeへ渡す追加の変数指定 | 上記Bash版すべて |
| `-o` | 出力ディレクトリ名に使うOS名 | `build.sh` |

選択肢は各ファイル内の配列で定義されています。複数指定はカンマ区切りで、選択パターンにはワイルドカードも使えます。シェルによる展開を避けるため、`'*NNUE*'`のように引用してください。任意のアーキテクチャ名をそのまま受け付ける仕組みではなく、配列にない構成は`source/Makefile`を直接使ってビルドします。

```sh
bash tools/build/build.sh \
  -e YANEURAOU_ENGINE_NNUE -c clang++ -t normal -a AVX2

bash tools/build/mingw_gcc.sh \
  -e YANEURAOU_ENGINE_NNUE -c x86_64-w64-mingw32-g++-posix -t normal -a AVX2
```

これらのBash版は`source/`で`make clean`を実行します。同じソースツリーで別のビルドを同時に走らせる用途には向きません。

`msys2_build.sh`の出力名にはCPU名が含まれないため、CPUを複数選ぶと同じ名前の実行ファイルとログが上書きされます。CPUごとの成果物を残す場合は、CPU名が出力名に含まれるPowerShell版を使うか、構成ごとに退避してください。

### PowerShell版の指定方法

`msys2_build.ps1`は`-Edition`、`-Compiler`、`-Target`、`-Cpu`で対象を絞り、`-Extra`でmakeの追加変数を渡します。MSYS2と必要なツールチェーンが導入され、`msys2_shell.cmd`にPATHが通っている必要があります。導入例はスクリプト冒頭にもあります。

```powershell
.\tools\build\msys2_build.ps1 -Edition YANEURAOU_ENGINE_NNUE -Compiler clang++ -Target normal -Cpu AVX2
```

## NNUE/SFNNの生成ツール

| ファイル | 役割 |
| --- | --- |
| [nnue_arch_gen.py](nnue_arch_gen.py) | アーキテクチャ名からC++ヘッダーを生成。既定の出力先は`source/nnue/architectures/`。Makefileからも呼び出す。 |
| [nnue_dummy_gen.py](nnue_dummy_gen.py) | ビルド・動作検証用のダミー`nn.bin`を生成。`nnue_arch_gen.py --write-dummy-nn`からも呼び出せる。棋力評価用の学習済みモデルではない。 |

```sh
python3 tools/build/nnue_arch_gen.py NNUE_halfkp_512x2_16_32
```

アーキテクチャ名、出力先、ダミー生成の指定は[アーキテクチャのREADME](../../source/nnue/architectures/README.md#generated-headers)を参照してください。

## PGO

`source/Makefile`の`pgo`ターゲットで、計測用ビルド、benchによる訓練、プロファイルの集約、本番ビルドを順番に実行します。**すべて`tournament`でビルド**します。Clang/GCC、Python 3.8以上、および生成したエンジンを実行できる環境が必要です。Clangでは対応する`llvm-profdata`も必要です。

次の例は`source/`から実行します。`PGO_EVAL_DIR`には使用する評価関数のフォルダを指定してください。エディションとCPU、追加フラグは通常のmakeと同様です。

```sh
make -j16 pgo \
  COMPILER=clang++ TARGET_CPU=AVX512VNNI \
  YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfkahm2_2304_15_64_k9k9_progress8 \
  PGO_EVAL_DIR=../../inbox/SFNN_halfkahm2_2304_15_64_k9k9_progress8-20261109 \
  EXTRA_CPPFLAGS="-DUSE_LAZY_EVALUATE -DUSE_FINNY_TABLES -DUSE_FINNY_RESET -DNNUE_FT_SPARSE8"
```

最後に通常の`TARGET`へPGO済みの実行ファイルを出力します。訓練やビルドに失敗した場合、既存の実行ファイルは置き換えません。定跡は訓練時に無効にします。モデルの`eval_options.txt`は通常どおり読み込まれます。

| 変数 | 既定値・役割 |
| --- | --- |
| `PGO_EVAL_DIR` | `../eval`。訓練用エンジンの`EvalDir`。`source/`からの相対パスまたは絶対パス。 |
| `PGO_BENCH` | `1024 1 14 default depth`。`bench`の後ろに渡す引数。既定はHash 1024MiB、1スレッド、既定4局面を深さ14まで探索。 |
| `PGO_DIR` | `$(OBJDIR)/pgo`。各実行のオブジェクト・プロファイル・訓練ログの保存先。`source/`からの相対パスに空白がない場所を指定。 |
| `PGO_PROFDATA` | Clang用の`llvm-profdata`。未指定ならClangと同じディレクトリ、バージョン付きの名前、PATHから検索。例：`llvm-profdata-14`。 |
| `PGO_TIMEOUT` | `600`。エンジン起動から訓練終了までの上限秒数。ビルド時間は含まない。 |

例えば独自のSFEN局面集を使う場合は、`PGO_BENCH="1024 1 150000 /path/to/training.sfen nodes"`を追加します。これは各局面を15万ノードまで探索する指定です。局面集のパスはbenchの仕様により空白を含まないものを使ってください。

GCCでは`COMPILER=g++`を指定します。Clangのprofrawは`llvm-profdata`で集約し、GCCのgcdaは同じオブジェクト・実行ファイルパスで利用します。通常ビルドのオブジェクトを流用せず、ソースの`touch`も行いません。ビルドの補助処理は[pgo.py](pgo.py)にあります。

訓練を手動で行う場合は、同じビルド設定で`make profgen`、計測用エンジンの実行、`make profuse`の順でも使えます。`profgen`は計測用エンジンを`TARGET`へ出力します。`pgo`と`profgen`は毎回新しい作業ディレクトリを作るので、古いプロファイルは混ざりません。`profuse`は直前の`profgen`のデータを使い、コンパイラ・エディション・CPU・追加フラグが異なる場合はエラーにします。

## Android

| ファイル | 内容 |
| --- | --- |
| [android_build.sh](android_build.sh) | BashからAndroid NDKの`ndk-build`を実行。`-e`でエディション、`-x`で追加のmake変数を指定。 |
| [android_build.ps1](android_build.ps1) | PowerShellから`ndk-build.cmd`を実行。`-Edition`でエディション、`-Extra`で追加変数を指定。 |
| [jni/Android.mk](jni/Android.mk) | NDK用のソース一覧、エディション別の定義、ABI別のコンパイル設定。 |
| [jni/Application.mk](jni/Application.mk) | NDKの共通設定。`APP_ABI := all`、`APP_STL := c++_static`、`APP_PLATFORM = android-19`。 |

NDKの実行ファイルにPATHを通してから実行します。成果物とビルドログは`build/android/<edition別ディレクトリ>/`に保存します。

```sh
bash tools/build/android_build.sh -e YANEURAOU_ENGINE_NNUE
```

対象エディションやABIの設定は各ファイルに列挙されています。使用するNDKがその設定・ABIに対応しているか確認してください。

## WebAssembly

| ファイル | 内容 |
| --- | --- |
| [wasm_build.js](wasm_build.js) | Node.jsで動く生成本体。Emscriptenの`em++`とmakeを使い、エンジン、USI起動用JS/TS、型定義、gzip/Brotli圧縮ファイルを生成。 |
| [wasm_docker_build.js](wasm_docker_build.js) | Dockerイメージ`emscripten/emsdk:3.1.43`をpullし、コンテナ内で生成本体を実行。引数のパッケージ名を引き継ぎます。 |
| [wasm_build.sh](wasm_build.sh) | Bash用のDocker起動ラッパー。パッケージ指定を渡さず、定義された全構成を生成。 |
| [wasm_build.cmd](wasm_build.cmd) | Windowsのコマンドプロンプト用Dockerラッパー。パッケージ指定を渡さず、定義された全構成を生成。 |

生成本体とNode.js版Dockerラッパーは、ルートで実行してください。成果物は`build/wasm/<パッケージ名>/`、エンジン本体はその下の`lib/`に置かれます。

```sh
# ローカルにNode.jsとEmscriptenのビルド環境がある場合
node tools/build/wasm_build.js halfkp.noeval

# Node.jsとDockerを使う場合
node tools/build/wasm_docker_build.js halfkp.noeval
```

パッケージ名は`halfkp`、`k-p`、`halfkp.noeval`、`halfkpe9.noeval`、`halfkpvm.noeval`、`k-p.noeval`、`material`、`material9`、`yaneuraou-mate`です。生成本体では引数なしで全構成、引数ありで指定名に一致した構成を生成します。

`halfkp`と`k-p`は評価関数のC++データをダウンロードし、`source/nnue/embedded_nnue.cpp`へ展開します。ダウンロード先は`.dl/`です。`noeval`は評価関数を埋め込まない構成です。

## 関連資料

- [速度比較・自己対局](../script/README.md)
- [Dockerでのエンジンビルド](../docker/README.md)
- [調査・実験メモ](../memo/README.md)
