# fc_0 に足す入力 `_l1decl` / `_l1kingpos` / `_l1hand` / `_l1progressN` / `_l1pawnfile` / `_l1pawnrank`

SFNN の fc_0 (L1) に、FT の出力とは別に 0/1 の入力を足します。

> **パッチの分け方 (2026-12-02)**: やねうら王パッチを、l1x (`YaneuraOu-masterX-l1x`。l1x の高速化も含む) と、
> それ以外の追加パッチ (`YaneuraOu-masterX-extra`) に分けました。
> 本家の最新版に `-l1x` を上書きし、追加パッチも使うときはその上に `-extra` を上書きしてください (順番が大事です)。
> 2 つを上書きしたものは、分ける前のパッチと同じです。追加パッチの説明は、`-extra` の `PATCH_README.md` にあります。
> BulletOu パッチは分けていません (l1x とそれ以外を合わせた 1 つのパッチのままです)。
> (この README の「最新版への移植」の節には、分ける前の記録として l1x 以外の変更のことも書いてあります)
アーキテクチャ名の最後に付けると有効になります。いくつでも組み合わせられます (`_l1pawnfile` と `_l1pawnrank` は一緒には使えません)。

| 接尾辞 | 内容 | 入力の数 |
|---|---|---|
| `_l1decl` | 入玉宣言 (27 点法) の点数と枚数 | 32 (手番側 16 + 相手側 16) |
| `_l1kingpos` | 双方の玉の段と筋 | 24 (手番側 12 + 相手側 12) |
| `_l1hand` | 双方の持ち駒の枚数 | 76 (手番側 38 + 相手側 38) |
| `_l1progressN` | 進行度 (N = 2, 3, 4, 8, 16, 32) | N − 1 |
| `_l1pawnfile` | 筋ごとの双方の歩の有無 | 18 (手番側 9 + 相手側 9) |
| `_l1pawnrank` | 筋ごとの双方の歩の有無と段 | 144 (手番側 72 + 相手側 72) |

    SFNN_halfka2_1024_7_64_progress8_l1decl_l1kingpos
    SFNN_halfka2_1024_7_64_k3k3_l1hand
    SFNN_halfka2_1024_7_64_k3k3_l1progress8
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnfile
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank

- どの順で書いてもかまいません。
  - 入力の並びと nn.bin のブロックの順は、常に `_l1decl` → `_l1kingpos` → `_l1hand` → `_l1progressN` → `_l1pawnfile` → `_l1pawnrank` です。
  - BulletOu が出力する名前もこの順になります。
- 全部付けると最大 32 + 24 + 76 + 31 + 144 = 307 個です (上限は 512 個)。
- `_l1pawnfile` と `_l1pawnrank` は一緒には使えません。`_l1pawnrank` の各筋の一番下の bit が `_l1pawnfile` と同じ内容だからです。
  - 一緒に指定すると、やねうら王の生成スクリプトでも BulletOu でもエラーになります。
- `_l1progressN` は、LayerStack の `_progressN` と一緒に使っても、代わりに使ってもかまいません。
  - 例: `_progress8_l1progress16`、`_k3k3_l1progress8`
  - どちらも同じ progress.bin を使います。
- 前の版の `_ek` は削除しました。
  - `_ek` を指定すると、やねうら王の生成スクリプトでも BulletOu でもエラーになります。
  - `_ek` の内容は `_l1decl_l1kingpos` と同じ入力の組です。ただし bit の並びが違うので、`_ek` の nn.bin や checkpoint はそのままでは使えません。

## 入力の定義 (やねうら王と BulletOu で同じ)

どれも温度計の形です。点が足りるほど、玉が前に出るほど、端に寄るほど、低い bit から順に 1 になります。

### `_l1decl` (32 bit)

手番側を bit 0..15、相手側を bit 16..31 とし、それぞれ次の 16 bit です。

| bit | 意味 |
|---|---|
| 0..11 | `d <= {20,15,12,10,8,6,4,3,2,1,0,-2}` |
| 12..15 | `e <= {6,3,1,0}` |

- `d = 必要点 (先手 28 / 後手 27) − 持ち点`
  - 持ち点 = 敵陣三段目以内の自駒 (玉を除く。大駒 5 点・小駒 1 点) + 持ち駒 (大駒 5 点・小駒 1 点)
- `e = 10 − 敵陣三段目以内の自駒 (玉を除く) の数`

### `_l1kingpos` (24 bit)

手番側を bit 0..11、相手側を bit 12..23 とし、それぞれ次の 12 bit です。

| bit | 意味 |
|---|---|
| 0..7 | `r >= {1,2,3,4,5,6,7,8}` |
| 8..11 | `f >= {1,2,3,4}` |

- `r` = その側の玉が、自陣の一番奥の段から何段前に出ているか
  - 0..8。先手なら九段目が 0、一段目が 8
- `f` = その側の玉の 5 筋からの距離
  - 0..4。1 筋と 9 筋が 4
- 玉がいない側 (詰将棋の片玉など) は、12 bit すべて 0 です。

### `_l1hand` (76 bit)

手番側を bit 0..37、相手側を bit 38..75 とし、それぞれ持ち駒の枚数 n について次の 38 bit です。
どの駒も、すべての枚数に bit を置いた温度計です。

| bit | 意味 |
|---|---|
| 0..17 | 歩 `n >= {1..18}` |
| 18..21 | 香 `n >= {1..4}` |
| 22..25 | 桂 `n >= {1..4}` |
| 26..29 | 銀 `n >= {1..4}` |
| 30..33 | 金 `n >= {1..4}` |
| 34..35 | 角 `n >= {1,2}` |
| 36..37 | 飛 `n >= {1,2}` |

- L1 は線形なので、全段階の温度計は one-hot (n 枚のとき 1 bit) と表現力が同じです。
- 違いは学習のしやすさです。珍しい枚数 (金 4 枚など) も、少ない枚数の bit の和になるので学習されやすくなります。

### `_l1progressN` (N − 1 bit)

進行度 v (0..255) を N 区間に分けた `b = min(v × N / 256, N − 1)` について、bit k (0..N−2) が `b >= k + 1` です。

- 進行度 v は、LayerStack の progressN と同じ progress.bin から求めた値です。BulletOu の `shogi_sfnn_progress_0_to_255` と同じです。
- N = 2, 4, 8, 16, 32 の区間は、LayerStack の progressN の区間と同じです。
- N = 3 だけは、`v × 3 / 256` の区間なので、やねうら王の LayerStack の progress3 の区間 (`logit(1/3)`, `logit(2/3)` が境目) とはわずかに違います。
  - `_l1progress3` は、やねうら王と BulletOu で同じ値になります。

### `_l1pawnfile` (18 bit)

手番側を bit 0..8、相手側を bit 9..17 とし、それぞれ次の 9 bit です。

| bit | 意味 |
|---|---|
| f (0..8) | 筋 f に、その側の歩 (成っていない歩) がある |

### `_l1pawnrank` (144 bit)

手番側を bit 0..71、相手側を bit 72..143 とし、それぞれ筋 f (0..8) ごとに次の 8 bit (筋 f の分は bit `f × 8` から) です。

| bit | 意味 |
|---|---|
| f × 8 + k (k = 0..7) | 筋 f にその側の歩があり、`a >= k` |

- `a` = その歩が、その側の自陣の一番奥の段から何段前に出ているか
  - 0..7。先手なら九段目が 0、七段目 (初期配置) が 2、二段目が 7
- k = 0 の bit は「歩がある」なので、`_l1pawnfile` と同じ内容を含みます。
- 例: 初期配置なら、双方とも 9 筋すべて `0b00000111`

### 歩の筋の向き (`_l1pawnfile` と `_l1pawnrank`)

- 筋 f は、手番側から見た筋です。手番側の歩も相手側の歩も、同じ向きで数えます。
  - 手番が先手なら `f = 筋 − 1` (1 筋が 0、9 筋が 8)
  - 手番が後手なら `f = 9 − 筋` (9 筋が 0、1 筋が 8。盤を 180 度回した向き)
  - 同じ f の手番側と相手側の bit は、盤の同じ筋の歩を表します。
- と金は数えません。
- 同じ筋にその側の歩が 2 枚ある (二歩の) 局面では、進んでいるほうの歩を使います (ふつうは起きません)。

### 組み合わせたとき

有効なものを `_l1decl` (32) → `_l1kingpos` (24) → `_l1hand` (76) → `_l1progressN` (N−1) → `_l1pawnfile` (18) → `_l1pawnrank` (144) の順に詰めて並べます。

- 例: `_l1decl_l1kingpos` なら bit 0..31 が `_l1decl`、bit 32..55 が `_l1kingpos`
- 例: `_l1hand_l1progress8` なら bit 0..75 が `_l1hand`、bit 76..82 が `_l1progress8`
- 例: `_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank` なら bit 139..282 が `_l1pawnrank`

## nn.bin の形式

各 LayerStack で、fc_0 (l1b, l1w) のすぐ後ろに、有効なものごとに次のブロックを置きます (上の並びの順)。

    u32 magic
    u32 入力数
    int8 w[入力数][fc_0 の出力数]   (重み × 64。fc_0 の出力に 127 × w を足す)

| | magic | 入力数 | network hash の xor |
|---|---|---|---|
| `_l1decl` | `0x4344314C` ("L1DC") | 32 | `0x1DEC1A12` |
| `_l1kingpos` | `0x504B314C` ("L1KP") | 24 | `0x2B9F0C47` |
| `_l1hand` | `0x4448314C` ("L1HD") | 76 | `0x4A3D5E61` |
| `_l1progressN` | `0x4750314C` ("L1PG") | N − 1 | `0x6B1F2C00 ^ N` |
| `_l1pawnfile` | `0x4650314C` ("L1PF") | 18 | `0x3C5A7E19` |
| `_l1pawnrank` | `0x5250314C` ("L1PR") | 144 | `0x5D2B91E3` |

- 各 LayerStack の network hash は、`0x6333718A` に、有効なものの値をすべて xor したものです。
- 組み合わせの違う nn.bin を取り違えて読ませると、読み込みエラーになります。
- アーキテクチャ文字列の最後には、`;L1Decl=32`、`;L1KingPos=24`、`;L1Hand=76`、`;L1Progress=N`、`;L1PawnFile=18`、`;L1PawnRank=144` が付きます (読み込み時には見ていません)。

## やねうら王

    make -j normal TARGET_CPU=SANDYBRIDGE YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8 COMPILER=clang++

- `TARGET_CPU=SANDYBRIDGE` は追加パッチ (`-extra`) の `Makefile` で増えるものです。`-l1x` だけのときは、本家にある `SSE42` や `AVX2` などを使ってください。

- progressN か `_l1progressN` のときは、`EvalDir` に `nn.bin` と `progress.bin` を置きます。
- 変更したファイル:
  - `tools/build/nnue_arch_gen.py`
  - `tools/build/nnue_dummy_gen.py`: `_L1DECL` / `_L1KINGPOS` / `_L1HAND` / `_L1PROGRESSN` / `_L1PAWNFILE` / `_L1PAWNRANK` のダミーを作れます。
  - `source/nnue/architectures/sfnn_network.h`
  - `source/nnue/network.cpp` (bit の計算 `l1x_bits_for_nnue()` はここ)
  - `source/nnue/network.h`、`source/nnue/nnue_accumulator.h`、`source/nnue/nnue_test_command.cpp`
    - 進行度を使う条件を、`NNUE_SFNN_USES_PROGRESS` (LayerStack の progressN か `_l1progressN`) にしました。
    - これで `_l1progressN` だけのときも、progress.bin を読み、進行度の差分計算を使います。
- fc_0 の SIMD 経路には手を入れていません。fc_0 の出力に後から足しています。
  - 整数の結果は、fc_0 の入力を増やしたのと同じです。
- 評価時には bit を作りません。どの入力も温度計の区間を並べたもの (立っている bit は区間ごとに下から n 個) なので、
  区間ごとの n だけを求め、読み込み時に作っておいた「その区間の下から n 個の重みの和 (127 倍)」を区間ごとに 1 回足します。
  整数の結果は bit ごとに足すのと同じです (下の「l1x の高速化」を参照)。
- nn16 (`ENABLE_SFNN_16BIT_WEIGHT`) は、本家のやねうら王から削除されました。
  - そのため、BulletOu の `export-nn16` で書き出した nn16.bin は、今のやねうら王では読めません。

## BulletOu

    --arch SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8 --sfnn-progress-bin D:\path\progress.bin

- `_l1progressN` は、LayerStack の progressN と同じく、学習中は進行度のパラメーターを固定します。
  - パラメーターは `--sfnn-progress-bin` か、再開するときの state.bin から読みます。どちらもないときは、決まった乱数の値になります (LayerStack の progressN と同じ)。
  - checkpoint には progress.bin を書き出します。やねうら王ではこれを `EvalDir` に置きます。
  - LayerStack の progressN がなく `_l1progressN` だけのときも、`--sfnn-progress-bin` を使えます。
- 重みは `[stack][入力][l1_out]` で、0 から始まります。
  - 学習率は L1 の重みと同じです。`--sfnn-l1-lr-mult` と `--sfnn-freeze-l1` も効きます。
  - 範囲は ±127/64 で、decay はかけません。
- L1 QAT、dense QAT、量子化した重みでの検証では、nn.bin と同じ int8 の格子に丸めた重みを使います。
- FT/L1/L2 revival も使えます。
  - 測定には追加の入力も含めます。
  - L1 revival で作り直した unit は、追加の入力の重みと optimizer の状態も 0 に戻します。

### l1x.bin

checkpoint のフォルダと `cuda-cpp-direct` に `l1x.bin` を書きます。中身は追加の入力の重みと Ranger の状態です。

- 再開するときと `--initial-state` のときは、同じフォルダの `l1x.bin` を読みます。
- `l1x.bin` がないときは、警告を出して重みを 0 から始めます。
  - そのため、同じ LayerStack 構成で何も付けていない state.bin から、そのまま始められます。
- `l1x.bin` には、どの組み合わせで学習したかが入っています。組み合わせが違うときは、共通のものだけを引き継ぎます。起動時に警告が出ます。
  - 例: `_l1decl` の checkpoint から `_l1decl_l1kingpos` を始めると、`_l1decl` は引き継ぎ、`_l1kingpos` は 0 から始めます。
  - 例: `_l1decl_l1kingpos` の checkpoint から `_l1kingpos` を始めると、`_l1kingpos` だけを引き継ぎます。
  - `_l1progressN` は N が同じときだけ引き継ぎます (`_l1progress8` から `_l1progress16` には引き継ぎません)。
  - 例: `_l1decl_l1kingpos_l1hand_l1progress8` の checkpoint から `..._l1progress8_l1pawnrank` を始めると、前の 4 つは引き継ぎ、`_l1pawnrank` は 0 から始めます。
  - `_l1pawnfile` と `_l1pawnrank` は別のものとして扱います (`_l1pawnfile` の重みを `_l1pawnrank` には引き継ぎません)。
- この版の `l1x.bin` は、前の版 (`_l1decl` / `_l1kingpos` だけの版) の `l1x.bin` と同じ形式なので、そのまま読めます。
- 前の版の `ek.bin` は読みません。

### 組み合わせられないもの

次のものとは組み合わせられません (起動時にエラーになります)。

- BatchNorm
- common+shard L1
- `--sfnn-gptq`
- `--quantized-validation-exact`
- `--lr-schedule plateau`
- `worker`
- nn.bin を読み書きするサブコマンド (quantized-test / export-nn16 など)

### 前の版から上書きするとき

次のファイルを消してください。残っていてもビルドは通りますが、もう使っていません。

- `EK_README.md` (この `L1X_README.md` に置き換えました)
- `crates/bulletou_lib/src/value/sfnn_ek.rs` (`sfnn_l1x.rs` に置き換えました)
- `crates/bulletou_lib/src/value/sfnn_decl.rs` (さらに前の版のもの。あれば)

## 確認したこと (GPU のない環境で確認しました)

1. bit の定義を、やねうら王と BulletOu (Rust) で比べました。
   - 1580 局面 × 4 つの組み合わせで、すべて一致しました。
     - 局面: 乱数で作った局面と、持ち駒の多い局面
     - 組み合わせ: 全部 + `_l1progress8`、全部 + `_l1progress32`、`_l1hand`、`_l1progress3`
     - 進行度には、重みを大きめの乱数にした progress.bin を使いました。
   - 163 bit のどれも 0 と 1 の両方になりました。
2. やねうら王で、重みの範囲を広げたダミーの nn.bin を使って `bench` (深さ 12、1 スレッド) を比べました。どれも探索結果が完全に一致しました。
   - 重みを 0 にした `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` = 何も付けていない `_k3k3`
   - 重みを 0 にした `_progress8_l1progress8` = 本家の `_progress8` (LayerStack の progressN が変わっていないことの確認)
   - (前の版の確認) `_l1decl_l1kingpos` で片方の重みを 0 にしたもの = もう片方だけのもの
3. やねうら王の `test nn test_accumulator 60` (差分計算と全計算の比較) が通りました。`_k3k3_l1progress8` と、全部 + `_l1progress8` で確認しました。
   - `ENABLE_TEST_CMD` 付きでビルドしたときに使えます。
   - `_l1progressN` だけのときも、進行度の差分計算を調べるようにしました。
4. BulletOu が出力した nn.bin を、7 つの組み合わせそれぞれでやねうら王に読ませました。280 局面で、評価値から逆算した bit がすべて期待どおりでした。
   - 組み合わせ: `_l1decl`、`_l1kingpos`、`_l1decl_l1kingpos`、`_l1hand`、`_l1progress8`、`_l1progress3`、全部 + `_l1progress32`
5. BulletOu の CUDA コードは、ビルドが通るところまで確認しました (nvcc 13.5)。GPU での学習はまだ動かしていません。
   - テストは、GPU を使う 5 件 (本家のままでも同じく失敗する) 以外すべて通りました。
   - `l1x.bin` の書き込み・読み込み・引き継ぎのテストもあります。

確認用の test:

    cargo test -p bulletou_lib --lib sfnn_l1x
    BULLETOU_L1X_SFEN_FILE=positions.txt BULLETOU_L1X_PROGRESS_BIN=progress.bin cargo test -p bulletou_lib --lib sfnn_l1x -- --ignored
    cargo test --example bulletou --features cuda-cpp-backend sfnn_l1x
    BULLETOU_L1X_EXPORT_DIR=dir cargo test --example bulletou --features cuda-cpp-backend sfnn_l1x_export -- --ignored

- `positions.txt` は 1 行 1 局面で、`SFEN<TAB>spec (16 進)<TAB>bit (16 進 64 桁。上位から)` です。
  - spec は、bit 0 = `_l1decl`、bit 1 = `_l1kingpos`、bit 2 = `_l1hand`、bit 3 = `_l1progressN`、bit 8..15 = N です。
  - 例: 全部 + `_l1progress8` は `80f` です。
- `BULLETOU_L1X_PROGRESS_BIN` は、`_l1progressN` を含む行があるときに指定します。

## 最新版への移植 (2026-11-30)

2026-11-30 時点のやねうら王 master (9.96git) と BulletOu shogi-support に合わせました。パッチの内容は変えていません。

- やねうら王で変えたのは、`affine_transform_sparse_input.h` と `network.h` の、本家の変更と重なった数行だけです (include と注釈)。
- BulletOu では、本家の変更に合わせて次のところを直しました。
  - nn.bin の書き出しが「先に重みを全部調べてからファイルを作る」形になったので、l1x の重みもファイルを作る前に調べます (NaN・無限大なら書き出しません)。
  - checkpoint が「state.bin を先に確定してから nn.bin を書き出す」形になったので、`l1x.bin` は state.bin と一緒に先に書きます。
  - L1 revival の後の L1 の学習率の抑制 (本家で追加) は、l1x の重みにもそのまま効きます (l1x の学習率は L1 の重みと同じなので)。
  - SGD で学習率が切り替わるときの momentum の直し方が層ごとになったので、l1x の momentum も L1 の重みと同じ比で直すようにしました。(前の版では直していませんでした)

確認したこと (この移植で):

1. やねうら王の bench (深さ 12、1 スレッド) のノード数が、本家と完全に一致しました。
   - `_k3k3` (本家 SSE42 / パッチ SANDYBRIDGE)、重み 0 の `_k3k3_l1decl_l1kingpos_l1hand_l1progress8`、
     重み 0 の `_progress8_l1progress8` = 本家の `_progress8`、従来 NNUE (halfkp_256x2-32-32)、駒得 (MaterialLv1 / Lv9)
   - SANDYBRIDGE ビルドに AVX2 / BMI2 の命令が入っていないことも確かめました。
2. `test nn test_accumulator 60` が通りました (全部 + `_l1progress8`、`_k3k3_l1progress8`)。
3. BulletOu が書き出した nn.bin (7 つの組み合わせ) をやねうら王に読ませ、480 局面の評価値から逆算した bit が、BulletOu (Rust) の計算とすべて一致しました (3,360 件。163 bit のどれも 0 と 1 の両方になりました)。
4. BulletOu のテストは、本家のままでも失敗する GPU・環境依存のもの以外すべて通りました (CUDA 13.5 でビルド)。GPU での学習は動かしていません。
5. `MOVE_ORDER_LOG` ビルドのログを fit_move_order.py で読み、検算 (元の式の再現) が全件一致しました。

## 最新版への移植 (2026-12-01)

2026-12-01 時点のやねうら王 master (9.96git) に合わせました。パッチの内容は変えていません。BulletOu はこの移植では触っていません。

本家の主な変更と、パッチとの関係は次のとおりです。

- `YaneuraOuWorker` が `Worker` に統合されました (`yaneuraou-search.cpp`)。
  - パッチが探索に足している 2 か所 (子局面に進む前の差分計算と、`MOVE_ORDER_LOG` のログ) が使う `network[numaAccessToken]`・`accumulatorStack`・`refreshTable`・`mp` は、統合後の `Worker` にもそのまま残っているので、パッチ側の変更はいりませんでした。
- `Makefile` に `DUAL_ENGINE` (SFNN + ふかうら王 CPU 版を 1 つの実行ファイルに入れる実験用) と、テスト用の `DUAL_ENGINE_SMOKE` / `MATE_ENGINE_INSTANCE_SMOKE` が追加されました。
  - パッチの変更 (SANDYBRIDGE、Finny Tables、Full LTO、`STRIP`、`objclean`) とは重ならず、そのまま合わせられました。
- 駒得評価の `add_options()` の引数から `ThreadPool&` がなくなりました (`evaluate_material.cpp`)。パッチの変更 (Lv9 の `compute_eval()` の高速化) とは別の場所です。
- `nnue_test_command.cpp` に `test nn test_leb128` が追加され、`test_accumulator` は network がないエンジンでも落ちないようになりました。パッチの変更 (`NNUE_SFNN_USES_PROGRESS`) とは別の場所です。
- LEB128 (FT の重み) の読み込みが、壊れたファイルを読み込みエラーにするようになりました (`nnue_common.h`)。パッチは FT の読み込みに手を入れていないので、影響はありません。

上の 4 ファイル (`Makefile`、`yaneuraou-search.cpp`、`evaluate_material.cpp`、`nnue_test_command.cpp`) は 3-way マージで、衝突なしで合わせました。ほかのファイルは本家で変わっていないので、パッチのものをそのまま使っています。

確認したこと (この移植で、clang++ 18 の `make normal` で確認しました):

1. bench (深さ 12、1 スレッド、既定の 4 局面) のノード数と読み筋が、本家と完全に一致しました。
   - `_k3k3`: 本家 (SSE42) = パッチ (SANDYBRIDGE) = 重み 0 の `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` (3,255,873 ノード)
   - 本家の `_progress8` = 重み 0 の `_progress8_l1progress8` (2,064,922 ノード)
   - 従来 NNUE (halfkp_256x2-32-32) (333,045 ノード)
   - 駒得 MaterialLv9 (832,359 ノード)、MaterialLv1 (629,998 ノード)
   - ダミーの nn.bin は、本体の重み (fc_0〜fc_2) を ±40 の乱数にし、l1x 有り・無しで本体の重みが同じになるように作りました。
   - l1x の重みを乱数にすると探索結果が変わること (追加の入力が効いていること) と、組み合わせの違う nn.bin が読み込みエラーになることも確かめました。
2. `test nn test_accumulator 60`、`test_leb128`、`test_sparse_affine`、`test_dense_affine`、`test_activation` が通りました (全部 + `_l1progress8`、l1x の重みは乱数)。
3. SANDYBRIDGE のビルドに AVX2 / BMI2 / FMA の命令が入っていないことを確かめました。
4. `MOVE_ORDER_LOG` ビルドでログが書き出されることと、`MOVE_ORDER_LOG_EXPLORE=0` のときの bench が通常ビルドと完全に一致することを確かめました。
   - 既定 (`MOVE_ORDER_LOG_EXPLORE=1`) では学習用に指し手の順を揺らすので、ノード数は変わります。
5. 本家の `tools/build/tests/test_makefile.py` と `test_pgo.py` (25 件) が通りました。
6. パッチ由来のコンパイル警告はありません。
- `DUAL_ENGINE=1` は onnxruntime が必要なので、ビルドしていません。

## 最新版への移植 (2026-12-02)

2026-12-02 時点のやねうら王 master (9.96git) に合わせました。パッチの内容は変えていません。BulletOu・cshogi はこの移植では触っていません (どちらのパッチも、それぞれの最新版にそのまま当たります)。

本家の主な変更と、パッチとの関係は次のとおりです。

- nn16 (`ENABLE_SFNN_16BIT_WEIGHT`、`sfnn_network_16.h`) が削除されました。
  - `nnue_arch_gen.py` で衝突したので、nn16 の分岐を外して `SfnnNetwork<..., kL1xSpec>` だけにしました。
  - `network.cpp` の fc_0 の 2 バイト経路の条件から、`!defined(ENABLE_SFNN_16BIT_WEIGHT)` を外しました (注釈も直しました)。
- `yaneuraou-search.cpp` が `yaneuraou-engine.cpp`・`qsearch_psv.cpp`・`search_tuning.h` に分けられ、`source/search.cpp` はなくなりました。
  - `do_move()` で、本家が足した `#if STOCKFISH` の行 (`ss.captureToAttacked`) と衝突しました。その行の後に、パッチの「子局面に進む前の差分計算」を置きました。
  - `MOVE_ORDER_LOG` のログ (`mp.log_result()`) は、衝突なしで合わせられました。
- `movepick.cpp` の Stockfish 側 (`#if STOCKFISH`) の指し手ループの書き方が変わり、パッチの quiet の高速版 (pass 1 / pass 2) と衝突しました。
  - 高速版をループの前に置き直しました。将棋側の式・しきい値 (-14000、-3560 × depth、see_ge(-75)) は本家でも変わっていません。
- `Makefile` は、本家で増えたソース (`yaneuraou-engine.cpp`、`qsearch_psv.cpp`、`FukauraOuWorker.cpp`) とパッチの変更が重ならず、衝突なしで合わせられました。
- 本家に USI の拡張コマンド `qsearch_psv 入力.psv 出力.psv スレッド数` (PSV の各局面を、qsearch の読み筋の末端の局面に置き換える) が増えました。パッチを当てても使えます。

確認したこと (この移植で。GPU のない Linux、clang++ 18):

1. bench (1 スレッド、既定の 4 局面) のノード数が、パッチなしの本家と完全に一致しました。
   - `_k3k3`: 本家 (SSE42) = パッチ (SANDYBRIDGE) = 重み 0 の `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` (深さ 11 で 451,904 ノード、深さ 14 で 37,992,339 ノード)
   - 従来 NNUE (halfkp_256x2-32-32) (深さ 12 で 333,045 ノード)、駒得 MaterialLv9 (深さ 12 で 832,359 ノード)
2. l1x の重みを乱数にした `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` で、前の版 (b54318d + パッチ) と bench が一致しました (normal で 767,400、tournament で 780,901 ノード)。
3. `test nn test_accumulator 60` が通りました (全部 + `_l1progress8`、l1x の重みは乱数)。
4. `MOVE_ORDER_LOG` ビルドでログが書き出されることと、`MOVE_ORDER_LOG_EXPLORE=0` のときの bench が通常ビルドと一致することを確かめました。
5. `make pgo` (clang++、Full LTO) が通り、できた実行ファイルの bench も tournament ビルドと一致しました。
6. 本家の `tools/build/tests` の test_makefile.py・test_pgo.py・test_stockfish_conditionals.py (32 件) が通りました。
7. `qsearch_psv` の出力が、パッチなしの本家と同じでした (`_k3k3`、従来 NNUE)。
8. ほかに、`SFNN_halfkahm2_1536_15_32_k3k3`、`SFNN_ka2_2048_8_64_progress8`、`_l1kingpos_l1progress8`、詰将棋エンジンがビルドでき、動くことを確かめました。

## 歩の入力 `_l1pawnfile` / `_l1pawnrank` の追加 (2026-12-02)

筋ごとに、手番側と相手側の歩があるかを fc_0 に足す入力を 2 種類追加しました。定義は上の「入力の定義」を見てください。

- `_l1pawnfile` (18 個): 段を持たないパターン。筋ごとに歩があるかだけ。
- `_l1pawnrank` (144 個): 段も持つパターン。筋ごとに歩があるかと、その歩が何段進んでいるか (温度計)。

入力の数の上限を 256 から 512 に増やしました (全部付けると 307 個になるため)。

- やねうら王: bit を入れる u64 を 4 個から 8 個にしました (`kSfnnL1xMaxWords`)。
  - (このあとの「l1x の高速化」で、評価時に bit を作らない形にしたので、この定数はなくなりました。上限は `kSfnnL1xMaxDims` = 512 です)
- BulletOu: GPU に渡す bit を 1 局面あたり i32 8 個から 16 個にしました (`SFNN_L1X_MAX_DIMS` = 512。Rust の 2 か所と CUDA の 1 か所)。
  - 教師バッチのメモリが 1 局面あたり 32 バイト増えます (16384 局面のバッチで 0.5 MB)。
  - `matches_reference_file` の参照ファイルの bit は、16 進 128 桁になりました。spec の bit 4 = `_l1pawnfile`、bit 5 = `_l1pawnrank` です。
- 今までのアーキテクチャの bit の並び・nn.bin・`l1x.bin` は変わっていません。

変更したファイル:

- やねうら王: `sfnn_network.h`、`network.cpp`、`nnue_arch_gen.py`、`nnue_dummy_gen.py`、`L1X_README.md`
- BulletOu: `crates/bulletou_lib/src/value/sfnn_l1x.rs`、`examples/bulletou.rs` (名前の読み取りと説明・テスト)、
  `crates/cuda_cpp/src/lib.rs` と `crates/cuda_cpp/cpp/bulletou_cuda_backend.cu` (上限)、
  `crates/bulletou_lib/src/value/teacher_batch.rs` と `fast_batch.rs` (説明だけ)、`L1X_README.md`

確認したこと (GPU のない Linux、clang++ 18 / rustc):

1. 乱数で指した 1500 局面 (後手番 676) で、やねうら王と BulletOu (Rust) の bit がすべて一致しました。
   - `_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank` (283 bit) と `_l1pawnfile` (18 bit) の 2 通り、計 3000 件。
   - 歩の bit (`_l1pawnfile` の 18 bit、`_l1pawnrank` の 144 bit) は、どれも 0 と 1 の両方になりました。
   - やねうら王の bit は、テスト用に bit を書き出すようにしたビルドで取りました (この変更は含めていません)。
2. 歩の重みを 0 にした nn.bin で、bench が何も付けていない `_k3k3` と一致しました (`_l1pawnfile`、全部 + `_l1progress8_l1pawnrank`)。
   - 重みを乱数にすると探索結果が変わること、組み合わせの違う nn.bin が読み込みエラーになることも確かめました。
3. `test nn test_accumulator` が通りました (全部 + `_l1progress8_l1pawnrank`、重みは乱数)。
4. `_l1pawnrank` の高速化 (筋ごとの重みの和) の前後で、bench の探索結果が一致しました。
5. 今までの `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` の bench も、変更前と一致しました。
6. BulletOu: `cargo test -p bulletou_lib --lib` (304 件) が通りました。歩の bit のテスト (`pawn_bits`) と名前の読み取りのテストを足しました。
   - `examples/bulletou.rs` と CUDA 側の Rust は、型検査 (`cargo check --features cuda-cpp-backend`、テストも含む) までです。GPU での学習と、CUDA のカーネルのビルドはしていません (CUDA 側は上限の数字を変えただけです)。
7. 速さ (bench の深さ 12、1 スレッド。この環境は計測のばらつきが大きいので目安です):
   - `_l1pawnfile` は、付けないときとほぼ同じでした。
   - `_l1pawnrank` は、付けないときより 1 割ほど遅くなりました。(このあとの「l1x の高速化」で速くしました)

## l1x の高速化 (2026-12-02)

やねうら王の評価時の l1x の計算を速くしました。nn.bin の形式、bit の定義、評価値は変わりません。BulletOu は変えていません。

前の版では、局面ごとに bit を作り、立っている bit ごとに fc_0 の出力 (8 個) に 127 × 重みを足していました。
温度計は bit がたくさん立つ (持ち駒の歩 10 枚なら 10 bit) ので、この加算が評価 1 回あたり約 2,200 命令かかっていました。

- どの入力も、温度計の区間を並べたものになっています。区間のなかで立っている bit は、いつも下から n 個です。
  - `_l1decl`: d (12)、e (4) × 2。`_l1kingpos`: r (8)、f (4) × 2。`_l1hand`: 駒ごと 7 区間 × 2。`_l1progressN`: 1 区間。
  - `_l1pawnfile`: 長さ 1 の区間 × 18。`_l1pawnrank`: 長さ 8 の区間 × 18。
  - 全部 + `_l1progress8_l1pawnrank` で 41 区間です。
- 読み込み時に、区間ごとに「下から n 個の重みの和 × 127」の表 (i32) を作っておきます (`SfnnNetwork::build_l1x_table()`)。
  - n = 0 の行は 0 なので、評価時は分岐しないで区間ごとに 1 行足すだけです (`add_l1x()`)。
  - 表の大きさは、全部 + `_l1progress8_l1pawnrank` で LayerStack 1 つあたり 10 KB です。
- 評価時は bit を作らず、区間ごとの n を直接求めます (`network.cpp` の `l1x_counts_for_nnue()`)。
  - `_l1decl` の d、e は表引きにしました。
  - 歩は、Bitboard から筋ごとに 9 bit の列を取り出し、先手なら一番上、後手なら一番下の bit の位置から a を求めます (歩を 1 枚ずつ数えません)。
- 変更したファイル: `source/nnue/architectures/sfnn_network.h`、`source/nnue/network.cpp`

確認したこと:

1. 前の版と、評価値がすべて一致しました。
   - 乱数で指した 1500 局面と、入玉宣言の bit が出るように作った 1500 局面 (敵陣に駒が多い、持ち駒が多い) で、`e` コマンドの評価値を比べました。
   - 全部 + `_l1progress8_l1pawnrank`、全部 + `_l1progress8`、`_l1pawnfile` の 3 通り (l1x の重みは乱数)。
   - 2 つ目の局面集で、`_l1decl` を含め、入力の bit がほぼすべて 0 と 1 の両方になることを確かめました (出なかったのは、持ち駒の歩 11 枚以上などだけ)。
2. bench の探索結果が前の版と一致しました (SANDYBRIDGE、AVX2、AVX512)。`test nn test_accumulator` も通りました (checksum も同じ)。
3. 命令数 (valgrind callgrind。bench の深さ 9、全部 + `_l1progress8_l1pawnrank`、l1x を付けない `_k3k3` との差):
   - 探索部分で l1x のために増える命令数が、前の版の 3.76 億から 1.37 億に減りました (約 64% 減)。
   - 評価 1 回あたりにすると、約 4,400 命令から約 1,600 命令です (このうち約 350 命令は `_l1progress8` の進行度の計算)。
   - そのうち `add_l1x()` は約 2,200 命令から約 430 命令、歩の入力は約 680 命令から約 170 命令になりました。
4. 速さ (bench の深さ 12、1 スレッド、4 回の平均。ばらつきが大きいので目安です):
   - 全部 + `_l1progress8_l1pawnrank`: 433k → 456k nps (+5%)
   - 全部 + `_l1progress8`: 452k → 464k nps (+3%)
   - (参考) l1x を付けない `_k3k3`: 500k nps

## l1x と追加パッチへの分割 (2026-12-02)

やねうら王パッチを、l1x (`YaneuraOu-masterX-l1x`) と、それ以外の追加パッチ (`YaneuraOu-masterX-extra`) に分けました。中身は変えていません。

- `-l1x` は、本家の最新版にそのまま当たります。入っているファイル:
  - `source/nnue/architectures/sfnn_network.h`、`source/nnue/network.cpp` (l1x だけを入れた版)
  - `source/nnue/network.h`、`source/nnue/nnue_accumulator.h`、`source/nnue/nnue_test_command.cpp` (`NNUE_SFNN_USES_PROGRESS` と `value_0_to_255()`)
  - `tools/build/nnue_arch_gen.py`、`tools/build/nnue_dummy_gen.py`、`L1X_README.md`
- `-extra` は、`-l1x` を当てた上に当てます。`sfnn_network.h` と `network.cpp` は、l1x と追加パッチの両方の変更が入った版です。
- BulletOu パッチと cshogi パッチは分けていません。

確かめたこと (GPU のない Linux、clang++ 18):

1. `-l1x` だけ (本家の SSE42 / AVX2) で、分ける前のパッチと同じ結果になりました。
   - bench のノード数: 全部 + `_l1progress8_l1pawnrank` (重みが乱数で 106,656、重みが 0 で 451,904 = 本家の `_k3k3`)、
     全部 + `_l1progress8` (767,400)、`_l1pawnfile` (601,182)、`_k3k3_progress8` (226,282)。どれも深さ 11。
   - `e` コマンドの評価値: 乱数で指した 1500 局面と、入玉宣言の bit が出るように作った 1500 局面で、すべて一致しました
     (全部 + `_l1progress8_l1pawnrank`、全部 + `_l1progress8`、`_l1pawnfile`)。
   - `test nn test_accumulator` が通り、checksum も同じでした。
   - 本家の `tools/build/tests` (test_makefile.py・test_pgo.py・test_stockfish_conditionals.py。32 件) が通りました。
2. 本家 + `-l1x` + `-extra` は、分ける前のパッチと 1 バイトも違いません (README を除く)。

## 最新版への移植 (2026-12-05)

2026-12-04 時点のやねうら王 master (10.00beta) に合わせました。パッチの内容は変えていません。
BulletOu shogi-support と cshogi master は、パッチを作ったときの版 (BulletOu 82a8d34、cshogi 5e9e03d) から変わっていないので、
BulletOu パッチと cshogi パッチはそのまま使えます (BulletOu パッチで変わったのは、この README だけです)。

本家の変更 (11 ファイル) と、パッチとの関係は次のとおりです。

- `-l1x` のファイルは、どれも本家で変わっていません。`-l1x` はそのまま当たります。
- 本家で変わったファイルのうち、パッチと重なったのは `-extra` の 2 ファイルだけです。どちらも 3-way マージで、衝突なしで合わせました。
  - `yaneuraou-search.cpp`: 本家に、探索中に評価した局面を PSV に書き出す機能 (`ENABLE_SEARCH_TREE_SAMPLING`) が増えました。
    - USI オプション `SearchTreeSampleFile` と `SearchTreeSampleRate` (0.0〜1.0) で使います。`EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING` でビルドしたときだけ有効です。
    - 書き出しは `Worker::evaluate()` の中です。パッチの「子局面に進む前の差分計算」は `Eval::evaluate_with_no_return()` を直接呼ぶので、書き出される局面は増えも減りもしません。
    - 書き出す PSV の指し手は 0、勝敗は 0 (引き分け) で、対局の順にも並んでいません。
  - `nnue_feature_transformer.h`: 本家に、AVX2 (AVX-512 なし) の FT の差分計算で次のタイルの重みを先読みする処理が増えました。
    - `NNUE_FT_PACKED8` (AVX2 以上のときだけ) の経路なので、SANDYBRIDGE のビルドでは使われません。パッチの `transform_two_byte()` / `transform_four_byte()` とは別の場所です。
- ほかの本家の変更 (バージョンが 10.00beta に、`sfen_pack()` が const に、Stockfish 用のコードの `#if STOCKFISH` の整理、include の場所) は、パッチと関係ありません。

確認したこと (この移植で。GPU のない Linux、clang++ 18、`make normal`):

1. bench (1 スレッド、既定の 4 局面、`bench 64 1 N default depth`) のノード数が、パッチなしの本家と完全に一致しました。
   - `_k3k3` (深さ 11): 本家 SSE42 = パッチ SANDYBRIDGE = 本家 AVX2 = パッチ AVX2 (1,800,279 ノード)
   - 従来 NNUE (halfkp_256x2-32-32。深さ 12): 27,953,569 ノード
   - 駒得 MaterialLv9 (深さ 12): 832,359 ノード (前の版の記録と同じ)
   - ダミーの nn.bin は、FT の重みを ±15、fc_0〜fc_2 の重みを ±40 の乱数にしたものです。
2. 全部 + `_l1progress8_l1pawnrank` で、前の版 (550a822 + パッチ) と bench が一致しました (深さ 11)。
   - l1x の重みが乱数: 2,207,822 ノード。l1x の重みが 0: 3,110,118 ノード。
3. `ENABLE_SEARCH_TREE_SAMPLING` (`SearchTreeSampleRate=1.0`、深さ 9 の bench) で、本家とパッチ (SANDYBRIDGE) の書き出した PSV が 1 バイトも違いませんでした (393,031 局面)。
   - `ENABLE_SEARCH_TREE_SAMPLING` と `MOVE_ORDER_LOG` を一緒に付けたビルドもでき、`MOVE_ORDER_LOG_EXPLORE=0` のときの bench が通常のビルドと一致しました。
4. SANDYBRIDGE のビルドに AVX2 / BMI2 / FMA の命令が入っていないことを確かめました (`ENABLE_SEARCH_TREE_SAMPLING` / `MOVE_ORDER_LOG` 付きも)。
5. パッチ由来のコンパイル警告はありません (駒得のビルドの `-Winvalid-offsetof` の警告は本家と同じです)。
