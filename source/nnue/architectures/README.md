# NNUE Architecture Headers

このディレクトリにはNNUE/SFNN評価関数のarchitecture headerを置く。
`nnue_arch_gen.py`で生成されるSFNN headerは、LayerStackのbucket数を
`LayerStacks`、手駒bucket数を`NNUE_SFNN_HAND_BUCKETS`、手駒bucket種別を
`NNUE_SFNN_HAND_BUCKET_TYPE`、玉位置bucket数を`NNUE_SFNN_KING_BUCKETS`、
進行度bucket数を`NNUE_SFNN_PROGRESS_BUCKETS`として出力する。

学習器側も、ここに書かれている入力特徴量、network形状、bucket番号と完全に同じものを
使う必要がある。どれか1つでもずれると、学習した`nn.bin`と探索時の評価関数が一致しない。

## Name Format

通常NNUEは次の形で指定する。

```text
NNUE_<feature>_<FT>x2_<H1>_<H2>
<feature>_<FT>x2_<H1>_<H2>
```

例:

```text
NNUE_halfkp_256x2_32_32
halfkp_512x2-16-32
kp_256x2-32-32
```

`FT`はFeatureTransformerの片側出力次元数、`x2`は手番側視点と相手側視点の2本の
accumulatorを後段に渡すことを表す。したがって通常NNUEの後段入力は`FT * 2`次元になる。
`H1`と`H2`は後段の2つの隠れ層の次元数。

SFNNとSFNNv20は次の形で指定する。

```text
SFNN_<feature>_<FT>_<H1>_<H2>[_cC_sSxG][_<layer_stack>]
SFNNv20_<feature>_<FT>_<H1>_<H2>[_cC_sSxG][_<layer_stack>]
```

例:

```text
SFNN_halfka2_1024_7_64_k3k3
SFNN_halfka2_1024_7_64_k3k3z
SFNNv20_halfkahm2_1024_16_32_k5k5_progress8
SFNN_halfka2_1536_7_64_k3k3z
SFNN_halfka2_1024_7_64
SFNN_halfka2_1024_7_64_hand4_k13k13z
SFNN_halfka2_1024_7_64_hand16_k13k13z
SFNN_halfka2_1024_7_64_hand64_k3k3
SFNN_halfka2_1024_7_64_hand64z_k3k3
SFNN_halfka2_1024_7_64_k3k3_progress8
SFNN_halfka2_1024_7_64_hand256_k3k3_progress16
SFNN_halfka2_1024_7_64_k9k9z
SFNN_halfka2_1024_7_64_k13k13z
SFNN_halfka2_1024_7_64_k21k21
SFNN_halfka2_1024_7_64_k29k29
SFNN_ka2_8192_7_64_c0_s1024x8_k3k3
SFNN_halfka2_3072_7_64_c1024_s256x8_k3k3
```

`feature`は入力特徴量、`FT`はSFNN後段に渡す変換後特徴量の次元数、`H1`と`H2`は
SFNN後段の次元数。通常NNUEと違って、SFNNの名前には`x2`を書かない。
`layer_stack`は局面ごとに切り替える後段networkのbucket方式。省略するとbucketなしで、
後段networkは1つだけになる。
`cC_sSxG`はSFNNの`fc_0`を軽くするためのcommon+shard分割指定で、詳細は後述する。

## Normal NNUE

通常NNUEの構造は次の通り。

```text
sparse input features
  -> FeatureTransformer
  -> accumulator[side_to_move] + accumulator[opponent]
  -> InputSlice<FT * 2>
  -> AffineTransformSparseInput<FT * 2, H1>
  -> ClippedReLU
  -> AffineTransform<H1, H2>
  -> ClippedReLU
  -> AffineTransform<H2, 1>
```

`halfkp_256x2-32-32`なら、FeatureTransformer出力は片側256次元で、後段には
`256 * 2 = 512`次元が入力される。そのあと`512 -> 32 -> 32 -> 1`で評価値を出す。

通常NNUEではLayerStackを使わない。入力特徴量を変えたい場合は`halfkp`、`kp`、
`ka2`などの`feature`部分を変える。後段を太くしたい場合は`FT`、`H1`、`H2`を変える。

## SFNN

SFNNは通常NNUEと同じくFeatureTransformerとaccumulatorを使うが、変換後特徴量と
後段networkが通常NNUEと異なる。
SFNN・従来NNUEとも、累積値と着手の差分は探索Workerの`AccumulatorStack`で管理する。`EVAL_SFNN`と`EVAL_NNUE`は排他的に定義する。

`SFNN_*`でビルドすると`EVAL_SFNN`が定義される。FeatureTransformerは
各視点のaccumulatorをそれぞれ前半と後半に分け、同じ視点内でelement-wise multiplyを行う。
手番側、相手側の順に各`FT/2`次元を連結し、合計`FT`次元を後段に渡す。
そのため、SFNNのarchitecture名は`1024_7_64`のようになり、通常NNUEの
`256x2_32_32`のような`x2`表記を持たない。

```text
sparse input features
  -> FeatureTransformer
  -> transformed features
  -> selected LayerStack network
       fc_0: FT -> H1 or H1 + 1
       ClippedReLU(fc_0[0..H1))
       SqrClippedReLU(fc_0[0..H1))
       concat: H1 * 2
       fc_1: H1 * 2 -> H2
       ClippedReLU
       fc_2: H2 -> 1
       if shortcut enabled: output += fc_0[H1]
```

ここまでの後段network図と次のshortcut規則は従来の`SFNN`用であり、`SFNNv20`には適用しない。

SFNNの`H1`は、shortcutの有無を次の規則で決める。

```text
H1 が 8n - 1: shortcutあり。fc_0出力は H1 + 1。
H1 が 8n    : shortcutなし。fc_0出力は H1。
```

例えば`SFNN_halfka2_1024_7_64_k3k3`は`7`個のhidden出力と`1`個のshortcut出力を持つ。
一方、`SFNN_halfka2_1024_8_64_k3k3`は`8`個のhidden出力だけを持ち、shortcutは使わない。
shortcutの有無はこの`H1`規則で決まる。

SFNNでは`LayerStacks`個の後段networkを`nn.bin`に持ち、局面ごとに1つを選んで使う。
例えば`k3k3`なら9個、`k4k4`なら16個、`k5k5`なら25個、`k8k8`なら64個、`k21k21`なら441個、`k29k29`なら841個、`hand64_k3k3`なら576個、
`k3k3_progress8`なら72個、`k5k5_progress8`なら200個の後段networkを持つ。
FeatureTransformerはLayerStackごとに増えないが、`fc_0`以降の後段パラメータは
基本的にLayerStack数に比例して増える。

`kTransformedFeatureDimensions`が128未満の小幅SFNNでは、生成ヘッダが
`NNUE_SMALL_SFNN_FT`を定義する。この場合だけFeatureTransformerのEWM変換で小幅専用経路を
使う。従来幅のSFNNではこのマクロを定義せず、既存のAVX2/AVX512高速経路をそのまま使う。

### LayerStack Bucket

LayerStackのsuffixは、手駒bucket、玉位置bucket、進行度bucketを直交合成できる。

```text
SFNN_halfka2_1024_7_64_hand256_k3k3_progress16
```

この例では、手駒256通り、玉位置9通り、進行度16通りなので、
`LayerStacks = 256 * 9 * 16 = 36864`となる。実行時のindexは次の順で合成する。

```text
idx = hand_bucket
idx = idx * king_bucket_count + king_bucket
idx = idx * progress_bucket_count + progress_bucket
```

名前上は`k3k3_hand256_progress16`のような順でも受け付けるが、生成されるindexの合成順は
常に手駒、玉位置、進行度で固定する。学習器側もこの順序に合わせる必要がある。

玉位置bucketは次の種類を使える。

| suffix | bucket数 | 内容 |
| --- | ---: | --- |
| 省略 | 1 | 玉位置で分けない。 |
| `k3k3` / `king3_by_king3` | 9 | 手番側玉と相手側玉の段を1-3、4-6、7-9段に丸める。 |
| `k3k3z` / `king3z_by_king3z` | 9 | 各玉の自陣最奥段を0、最奥から2段目を1、それ以外を2とする。 |
| `k4k4` / `king4_by_king4` | 16 | 各玉の段を1-3、4-7、8、9段の4区分に分ける。 |
| `k5k5` / `king5_by_king5` | 25 | 各玉の段を1-3、4-6、7、8、9段の5区分に分ける。 |
| `k8k8` / `king8_by_king8` | 64 | 各玉を穴熊、居玉、中住まい、残りの9段、8段、7段、4-6段、1-3段の8区分に分ける。 |
| `k9k9` / `king9_by_king9` | 81 | 手番側玉と相手側玉の段を9通りずつ使う。 |
| `k9k9z` | 81 | 玉1つを9 zoneに分ける。1-3段、4-6段、7段、8段の筋3分割、9段の筋3分割。 |
| `k13k13z` | 169 | 玉1つを13 zoneに分ける。1-7段は段ごと、8段と9段は筋3分割。 |
| `k21k21` / `king21_by_king21` | 441 | 玉1つを21通りに分ける。1-3段、4-6段、7段、自陣8-9段の各マス。 |
| `k29k29` / `king29_by_king29` | 841 | 玉1つを29通りに分ける。1-3段、4-6段、7-9段の各マス。 |

手駒bucketは次の種類を使える。

| suffix | bucket数 | 内容 |
| --- | ---: | --- |
| 省略 | 1 | 手駒で分けない。 |
| `hand4` | 4 | 角を1枚以上持っているかを手番側/非手番側で見る。 |
| `hand16` | 16 | 歩と角を1枚以上持っているかを手番側/非手番側で見る。 |
| `hand64` | 64 | 歩香桂、金銀飛、角の有無3bitを手番側/非手番側で見る。 |
| `hand64z` | 64 | 手番側/非手番側の手駒点zoneを8段階ずつに丸める。 |
| `hand256` | 256 | 歩香桂、銀金、角、飛の有無4bitを手番側/非手番側で見る。 |
| `hand1024` | 1024 | 歩、香桂、銀金、角、飛の有無5bitを手番側/非手番側で見る。 |

進行度bucketは`progress2`、`progress3`、`progress4`、`progress8`、`progress16`、
`progress32`を指定できる。進行度の和をQ16で求め、sigmoidを等分した境界値との比較で
bucketを選ぶ。整数の`0..255`へ丸める処理は挟まない。

進行度パラメーターは`EvalDir/progress.bin`から読み込む。ヘッダー・ハッシュ・biasを持たない
little-endianの`double weights[81][1548]`であり、読み込み時にQ16へ変換する。
`nn.bin`には進行度のセクションを追加せず、通常どおりFTの後に後段ネットワークを並べる。

```text
NNUE header
FeatureTransformer section
LayerStack network section 0
LayerStack network section 1
...
```

### Progress 実装上の注意

`progressN`は評価関数の一部なので、進行度計算用の型や読み書き処理は
`source/nnue/network.h`と`source/nnue/network.cpp`に置く。
`source/nnue_progress.h`や`source/nnue_progress.cpp`のような評価関数外の専用ファイルは
作らない。

また、従来のSFNN/NNUEのNPSを落とさないために、progress bucket用の処理は必ず次の条件で
囲む。

```cpp
#if defined(EVAL_SFNN) && NNUE_SFNN_PROGRESS_BUCKETS != 1
```

進行度の計算済みの和は、評価用の`AccumulatorState`に保持する。
`StateInfo`には進行度キャッシュを追加しない。`StateInfo`は`do_move()`時にコピーされるため、
評価用のフィールドを置くとコピー量やcache footprintが増える。

計算済みの祖先が使える場合は、`DirtyPiece`から進行度を差分更新する。
それ以外の場合は、盤面と手駒から和を直接求め、中間の駒リストは作らない。
計算した子から、玉位置の変わらない未計算の親の進行度も差分で準備する。
これらの進行度専用の処理・フィールドは、次の条件でのみ有効にする。

```cpp
#if defined(EVAL_SFNN) && NNUE_SFNN_PROGRESS_BUCKETS != 1
```

同じ理由で、Makefileでprogress専用の`.cpp`を追加する設計にはしない。progress未使用時は
`NNUE_SFNN_PROGRESS_BUCKETS`が`1`になり、progress用の読み込み・bucket計算、
`Eval::NNUE::Network`内の追加パラメータ、評価用の進行度cacheがすべてコンパイル対象外になる
必要がある。

## SFNNv20

`SFNNv20`はLayerStackの指定・番号順をSFNNと共有するが、後段の構造と`nn.bin`形式は別である。
例えば`SFNNv20_halfkahm2_1024_16_32_k5k5_progress8`はFT幅1024、後段16・32次元、
LayerStack 200個の構成を表す。FT幅は正の偶数、H1は2以上、H2は1以上を指定する。
従来SFNNのH1に対する`8n` / `8n-1`の制限・shortcut規則は適用しない。

各視点のFT累積値を前半と後半に分けて0〜255に制限し、要素ごとの積を512で割る。
手番側と相手側の結果をこの順に連結したFT次元の入力から、後段を計算する。
FT累積値の型はi16で、加算は16bitのwrap加算である。

```text
fc_0: FT -> H1
活性化: fc_0の平方・通常の2種類を連結 -> 2 * H1
fc_1: 2 * H1 -> H2
活性化: fc_1の平方・通常の2種類を連結 -> 2 * H2
fc_2: 2 * (H1 + H2) -> 1  // 両層の活性化を入力に使う
raw = fc_2 + fc_0[H1 - 2] - fc_0[H1 - 1]
```

平方活性化は符号付き入力を二乗してL1では21bit、L2では19bit右シフトし、
0〜127に制限する。通常活性化はそれぞれ7bit、6bit右シフトして0〜127に制限する。`FV_SCALE=16`のとき、内部評価値は
`trunc(raw * 600 / 16384)`を範囲内に収めた値である。

`nn.bin`はlittle-endianで、version `0x32534659`、全体識別値 `0x32534E4E`、
arch文字列、FT hash `0x5F134AB8`、FT bias `i16[FT]`、
FT重み `i8[入力特徴数][FT]`の順に格納する。各LayerStackはbucket番号順で、
それぞれ識別値 `0x32534E4E`に続き、L1 bias `i32[H1]`、L1重み `i8[H1][FT]`、
L2 bias `i32[H2]`、L2重み `i8[H2][2*H1]`、出力bias `i32[1]`、
出力重み `i8[2*(H1+H2)]`を格納する。ファイル上の重みは行優先でpaddingはない。
`progressN`使用時の進行度パラメーターはSFNNと同様に別ファイル`progress.bin`に置く。
読み込める重みはi8で-127〜127、biasはi16で-32767〜32767、i32で-2147483647〜2147483647。
範囲外の値や不正なhash、余分な末尾データは拒否する。

SFNNv20のFT重みはi8で、従来の`SFNN`とは保存形式が互換でない。
旧`SFNN_FT8`は廃止されており、代わりに`SFNNv20`を指定する。

### CYF入力特徴

`halfkahm2`では`CYF`を使って、駒配置にThreat特徴と入玉（EK）特徴を追加できる。
SFNNとSFNNv20で指定方法は同じである。

```text
SFNNv20_halfkahm2_CYF_ThreatFull_1024_16_32_progress8
SFNNv20_halfkahm2_CYF_ThreatFull_NEE_1024_16_32_progress8
SFNNv20_halfkahm2_CYF_EK_1024_16_32_progress8
SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_16_32_progress8
```

`ThreatFull`は利きの特徴、`NEE`は評価視点から見て敵駒同士の利きを除く指定、
`CYF_EK`は入玉に関する特徴である。`NEE`は`ThreatFull`とともに使う。
追加特徴の行数はThreatが216720、EKが1296で、ファイル上は駒配置、Threat、EKの順に格納する。
`NEE`によってThreat重みの行数は変わらない。SFNNのCYFではFT幅は64の倍数が必要である。
SFNNv20ではFT幅は正の偶数でよい。

### SFNNv20のThreatFullとThreatFullSD

```text
SFNNv20_halfkahm2_ThreatFull_1536_16_64_k4k4
SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k4k4
```

両方とも駒配置73,305行とThreat 216,720行を使い、玉を利きの両端から除く。
敵駒同士も対象に含み、NEEや入玉特徴（EK）は付けない。全幅と下記の部分幅に対応する。

- `ThreatFull` は両方向の利きを使う。
- `ThreatFullSD`（SymDedup）は相互に利く場合だけ、駒種が大きい側からの利きを残す。
  昇順は歩、香、桂、銀、金（成小駒を含む）、角、飛、馬、龍。
  同じ駒種なら各視点でhalfkahm2と同じ回転・左右反転を適用後、升番号が大きい側を残す。

SDでも行を詰めず、重みが非ゼロでも除外した方向は加算しない。
nn.binのヘッダーはそれぞれのarch名を大文字にしたもので、両者を区別する。

### SFNNv20のThreat部分幅

BulletOuで次のように学習した場合、ビルドには `arch` の値だけを指定する。
`k4k4` 単独なら後段は16個で、`progress.bin` は不要。

```json
{
  "arch": "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4",
  "sfnn_threat_width": 512
}
```

FT幅を L とすると、部分幅 T は L 未満の正の偶数で、`nn.bin` のarch文字列の末尾に
`,ThreatWidth=T` が付く。全幅ではこの指定を省略する。駒配置とEKは各行 L 個のi8のまま、
Threatのみ各行 T 個のi8を格納する。factorizerの共有重みはBulletOu側で合成済み。

Threat行の前半と後半はそれぞれFTの0番と L/2 番から T/2 個ずつに対応する。
上例の L=1536、T=512 では、重みを512列のまま保持し、差分更新でも
0〜255番と768〜1023番だけにThreatを加減算する。駒配置とEKは全列を更新する。
他の部分幅は読み込み時に全幅へゼロ拡張する。どちらもネットワークの確保領域は
全幅分を維持し、やねうら王からの再出力は全幅形式を使う。

## SFNN Common+Shard fc_0

`cC_sSxG`を指定すると、SFNNの`fc_0`をcommon部分とshard部分に分ける。

```text
SFNN_halfka2_3072_7_64_c1024_s256x8_k3k3
```

この例では、FeatureTransformer出力3072次元を次のように見る。

```text
common = 1024
shard  = 256 * 8
total  = 1024 + 256 * 8 = 3072
```

全ての`fc_0`出力はcommon 1024次元を見る。一方、各出力groupは対応するshard
256次元だけを見る。fc0出力次元が8、`G = 8`なら、各出力は
`common 1024 + shard 256 = 1280`次元だけを使う。

`c0_s1024x8`のように`common = 0`も指定できる。この場合は、共通入力なしで、
各出力groupが対応するshardだけを見る。

`cC_sSxG`には制約がある。

```text
C + S * G == FT
fc0出力次元 % G == 0
従来SFNNでは C と S は64の倍数
SFNNv20では C と S に64の倍数の制限はない
G > 1
```

## Input Feature Summary

`nnue_arch_gen.py`が生成できる入力特徴量は次の通り。
次元数の記号は、`SQ_NB = 81`、`FILE_NB = 9`、`FE_END = 1548`、
`E_KING = FE_END + SQ_NB = 1629`、`FE_END2 = E_KING + SQ_NB = 1710`。

| feature | RawFeatures | 入力次元数 | 概要 |
| --- | --- | ---: | --- |
| `halfkp` | `HalfKP(Friend)` | `81 * 1548 = 125388` | 関連玉の位置と、玉以外の駒のBonaPieceの組み合わせ。標準的なNNUE特徴量。 |
| `kp` | `K + P` | `81 * 2 + 1548 = 1710` | 玉位置`K`と、玉以外の駒`P`を足し合わせる軽量特徴量。 |
| `ka2` | `K + A2` | `81 * 2 + 1629 = 1791` | 玉位置`K`と、玉を含む全駒`A2`を足し合わせる軽量特徴量。 |
| `halfkpe9` | `HalfKPE9(Friend)` | `81 * 1548 * 9 = 1128492` | `HalfKP`に先後の利き数bucketを掛けた特徴量。 |
| `halfkpvm` | `HalfKP_vm(Friend)` | `5 * 9 * 1548 = 69660` | `HalfKP`を玉の筋で左右反転して圧縮した特徴量。 |
| `halfka1` | `HalfKA1(Friend)` | `81 * 1710 = 138510` | 関連玉と、両玉を区別して含む全駒BonaPieceの組み合わせ。 |
| `halfkahm1` | `HalfKA_hm1(Friend)` | `5 * 9 * 1710 = 76950` | `halfka1`を玉の筋で左右反転して圧縮した特徴量。 |
| `halfka2` | `HalfKA2(Friend)` | `81 * 1629 = 131949` | 関連玉と、玉を含む全駒`A2`の組み合わせ。 |
| `halfkahm2` | `HalfKA_hm2(Friend)` | `5 * 9 * 1629 = 73305` | `halfka2`を玉の筋で左右反転して圧縮した特徴量。 |

`Friend`は手番側、`Enemy`は相手側を意味する。通常は`Friend`特徴量だけをheaderに書くが、
評価時には手番側視点と相手側視点のaccumulatorを使う。

## Input Feature Details

### halfkp

`halfkp`は、関連玉の位置と玉以外の駒を掛け合わせる。

```text
index = king_square * FE_END + bona_piece
```

玉と各駒の関係を直接表現できるので、通常NNUEの標準的な特徴量として使いやすい。
一方、関連玉が動いたときは、その玉に対応するaccumulatorを全再計算する必要がある。

### kp

`kp`は`K`と`P`のFeatureSetである。

```text
K: 先手玉/後手玉の位置
P: 玉以外の駒のBonaPiece
```

`halfkp`のように「玉位置 x 駒」の直積を持たないので、入力次元数は非常に小さい。
玉が動いても全再計算になりにくいが、表現力は`halfkp`より低い。

### ka2

`ka2`は`K`と`A2`のFeatureSetである。
`A2`は玉を含む全駒のBonaPieceで、後手玉planeを自玉planeにマージするv2 encodingを使う。

`kp`より盤上情報は多いが、`halfka2`のような「関連玉 x 全駒」の直積は持たない。
大きなFeatureTransformerを使うSFNN実験では、`halfka2`よりFT更新が軽い候補になる。

### halfka1

`halfka1`は、関連玉の位置と、両玉を区別して含む全駒BonaPieceを掛け合わせる。
`halfkp`より全駒情報が多いが、入力次元数も大きい。

現在は、玉planeを圧縮した`halfka2`のほうが使いやすいことが多い。

### halfka2

`halfka2`は、関連玉の位置と`A2`を掛け合わせる。

```text
index = king_square * E_KING + a2_piece
```

玉を含む全駒情報を、関連玉との直積として表現できる。`SFNN_halfka2_...`系の
主な入力特徴量である。関連玉が動いたときは全再計算になる。

### halfkpvm / halfkahm1 / halfkahm2

これらは玉が6筋から9筋にいる場合、盤面を左右反転して1筋から4筋側に寄せる。
玉の筋方向の対称性を使うので、関連玉の筋は9通りではなく5通り相当になる。

```text
dimensions = 5 * FILE_NB * piece_dimensions
```

パラメータ数を減らせる一方、左右非対称な情報はnetwork側で表現しにくくなる。

### halfkpe9

`halfkpe9`は`halfkp`に利き数bucketを掛けた特徴量である。
先手の利き数と後手の利き数をそれぞれ0、1、2以上の3段階に丸め、`3 * 3 = 9`
通りを使う。持ち駒は利き数0として扱う。

入力次元数が`halfkp`の9倍になるので、表現力は上がるが、メモリ量と更新コストが重い。

## Architecture Choices

`halfkp_256x2_32_32`は、従来型の標準NNUEとして扱いやすい。
比較基準や小さめの評価関数を作るときに向く。

`halfkp_1024x2_8_64`のようにFTを太くして後段を細くする形は、FeatureTransformer側に
表現力を寄せる設計である。FT更新コストと後段計算量のバランスを見る必要がある。

`SFNN_halfka2_1024_7_64_k3k3`は、`halfka2`入力、1024次元FT、`7 -> 64`の後段、
玉段による9 LayerStackを持つSFNNである。SFNN系の基本形として使いやすい。

`SFNN_halfka2_1024_7_64_hand64`のようなhand bucket系は、手駒状態によって後段networkを
切り替える。終盤寄りの手駒が多い局面と、序盤寄りの手駒が少ない局面で別の後段を
使えるが、bucket数に比例して後段パラメータが増え、bucketごとの教師密度は下がる。

`SFNN_ka2_8192_7_64_c0_s1024x8_k3k3`のような大きなFT + shard splitは、
FTの表現力を増やしつつ、後段`fc_0`の計算量を抑えるための実験用構成である。
実測NPSはaccumulatorのコピー、メモリアクセス、SIMD実装の有無にも左右されるため、
MAC数だけでは決まらない。

## LayerStack Name

SFNN architecture名の末尾でLayerStackの分岐方式を指定する。
suffixを付けない場合は、LayerStackを分岐させず、1個の後段networkだけを使う。

```text
SFNN_halfka2_1024_7_64
SFNN_halfka2_1024_7_64_k3k3
SFNN_halfka2_1024_7_64_k9k9
SFNN_halfka2_1024_7_64_k9k9z
SFNN_halfka2_1024_7_64_k13k13z
SFNN_halfka2_1024_7_64_k21k21
SFNN_halfka2_1024_7_64_k29k29
SFNN_halfka2_1024_7_64_hand4
SFNN_halfka2_1024_7_64_hand16
SFNN_halfka2_1024_7_64_hand64
SFNN_halfka2_1024_7_64_hand64z
SFNN_halfka2_1024_7_64_hand256
SFNN_halfka2_1024_7_64_hand1024
SFNN_halfka2_1024_7_64_hand4_k13k13z
SFNN_halfka2_1024_7_64_hand16_k13k13z
SFNN_halfka2_1024_7_64_hand64_k3k3
SFNN_halfka2_1024_7_64_hand64z_k3k3
SFNN_halfka2_1024_7_64_hand256_k9k9
SFNN_halfka2_1024_7_64_hand256_k9k9z
SFNN_halfka2_1024_7_64_hand64z_k13k13z
SFNN_halfka2_1024_7_64_hand64z_k21k21
SFNN_halfka2_1024_7_64_hand64z_k29k29
```

`king3_by_king3`は`k3k3`、`king4_by_king4`は`k4k4`、`king5_by_king5`は`k5k5`、`king8_by_king8`は`k8k8`、`king9_by_king9`は`k9k9`、
`king21_by_king21`は`k21k21`、`king29_by_king29`は`k29k29`の別名として使える。
同様に、`hand64_king3_by_king3`や`hand64z_king3_by_king3`なども対応する。

## King Buckets

玉位置bucketは、各玉の自陣が9段側になる向きにそろえて計算する。
手番側の玉を上位、非手番側の玉を下位として組み合わせる。

`stm`を手番、`f_king`を手番側玉、`e_king`を非手番側玉とする。

```cpp
f_rank = stm == BLACK ? rank_of(f_king)      : rank_of(Inv(f_king));
e_rank = stm == BLACK ? rank_of(Inv(e_king)) : rank_of(e_king);
```

`rank_of()`の値は0..8。

### k3k3

`k3k3`は、手番側玉の段を3区分、非手番側玉の段を3区分に分ける。
合計は`3 * 3 = 9` bucket。

```cpp
f_index = [0,0,0,3,3,3,6,6,6][f_rank];
e_index = [0,0,0,1,1,1,2,2,2][e_rank];
king_bucket = f_index + e_index; // 0..8
```

### k4k4

後手玉の段を反転し、各玉の自陣が9段側になるようにする。
1〜3段、4〜7段、8段、9段を順に0〜3へ分類し、
`手番側の区分 * 4 + 相手側の区分` で0〜15の後段を選ぶ。

### k5k5

`k5k5`は各玉の段を1-3段、4-6段、7段、8段、9段の順に0〜4へ分類する。
上記のように後手玉を反転してから分類し、手番側を上位、非手番側を下位として
`5 * 5 = 25` bucketに分ける。

```cpp
rank_to_bucket = [0,0,0,1,1,1,2,3,4];
f_zone = rank_to_bucket[f_rank];
e_zone = rank_to_bucket[e_rank];
king_bucket = f_zone * 5 + e_zone; // 0..24
```

先手基準の座標では、先手玉は1-3、4-6、7、8、9段がそれぞれ0〜4、
後手玉は9-7、6-4、3、2、1段がそれぞれ0〜4となる。
例えば両玉が自陣最奥段にいる場合は手番によらず`4 * 5 + 4 = 24`である。
`k5k5_progress8`では、進行度を下位側に置き、
`layer_stack = king_bucket * 8 + progress_bucket`（0..199）となる。
この番号順で後段networkを`nn.bin`に格納する。

### k8k8

各玉を自陣が9段側になる向きに正規化し、上から順に次の8区分へ分類する。
1九・9九を0、5九を1、5八を2、残りの9段を3、残りの8段を4、
7段を5、4〜6段を6、1〜3段を7とする。玉がない場合も7とする。
後手玉は180度反転してから分類する。左右対称の位置は同じ区分になる。

手番側玉を上位、非手番側玉を下位として `king_bucket = 8 * f_zone + e_zone` とする。
`k8k8`は64個、`k8k8_progress8`は進行度を下位側に置く512個のLayerStackを使う。
手駒bucketも指定する場合は `(hand_bucket * 64 + king_bucket) * progress_buckets + progress_bucket` の順に並ぶ。

### k3k3z

`k3k3z`は、各玉の自陣最奥段を0、最奥から2段目を1、それ以外を2に分類する。
手番側玉の分類を上位、非手番側玉の分類を下位として、合計9 bucketに分ける。
後手玉については盤面を180度反転してから段を分類する。

```cpp
rank_to_bucket = [2,2,2,2,2,2,2,1,0];
f_zone = rank_to_bucket[f_rank];
e_zone = rank_to_bucket[e_rank];
king_bucket = f_zone * 3 + e_zone; // 0..8
```

ここで`f_rank`、`e_rank`は前述の0..8の値。先手基準の盤面座標では、
先手玉は9段=0、8段=1、1-7段=2、後手玉は1段=0、2段=1、3-9段=2となる。
例えば、双方が自陣最奥段なら`king_bucket = 0`、手番側が最奥から2段目で
相手側が最奥段なら`king_bucket = 1 * 3 + 0 = 3`となる。
区切る段だけでなく分類番号の順序も、評価関数の学習時と一致させる必要がある。
既存の`k3k3`とは分類が異なるため、学習時の分類と一致する名前を指定すること。

### k9k9

`k9k9`は、手番側玉の段を9区分、非手番側玉の段を9区分に分ける。
合計は`9 * 9 = 81` bucket。

```cpp
king_bucket = f_rank * 9 + e_rank; // 0..80
```

`k9k9`は`k3k3`より細かい局面分類になるが、LayerStack数が9倍になる。
教師密度、ファイルサイズ、メモリ使用量とのトレードオフを確認すること。

### k9k9z

`k9k9z`は、`k9k9`と同じく合計`9 * 9 = 81` bucketだが、玉1つの9分類の意味が違う。
末尾の`z`はzone分類を表し、単純な段分類ではなく、自陣深くの段だけ筋方向を3分割する。

玉1つのbucketは、玉側から見た正規化後の座標で次のように決める。

```text
1段目から3段目: 0
4段目から6段目: 1
7段目          : 2
8段目 左/中/右: 3, 4, 5
9段目 左/中/右: 6, 7, 8
```

実装上は、8段目と9段目だけ`file / 3`で左・中・右に分ける。

```cpp
if (rank < 3) single = 0;
else if (rank < 6) single = 1;
else if (rank == 6) single = 2;
else single = 3 + (rank - 7) * 3 + file / 3; // 3..8

king_bucket = stm_single * 9 + non_stm_single; // 0..80
```

`k9k9`より終盤で重要になりやすい自陣8-9段の横位置を見たいが、bucket数を増やしたくない
場合に使う。

### k13k13z

`k13k13z`は、玉1つを13 zoneに分ける。手番側玉と非手番側玉の組み合わせなので、
合計は`13 * 13 = 169` bucket。

玉1つのbucketは、玉側から見た正規化後の座標で次のように決める。

```text
1段目: 0
2段目: 1
3段目: 2
4段目: 3
5段目: 4
6段目: 5
7段目: 6
8段目 左/中/右: 7, 8, 9
9段目 左/中/右: 10, 11, 12
```

実装上は、1-7段目は段だけを使い、8段目と9段目だけ`file / 3`で左・中・右に分ける。

```cpp
if (rank < 7) single = rank;                 // 0..6
else single = 7 + (rank - 7) * 3 + file / 3; // 7..12

king_bucket = stm_single * 13 + non_stm_single; // 0..168
```

`k9k9`より細かく、`k21k21`よりLayerStack数を抑えたい場合の中間案として使う。

### k21k21

`k21k21`は、玉1つを21 bucketに分ける。手番側玉と非手番側玉の組み合わせなので、
合計は`21 * 21 = 441` bucket。

玉1つのbucketは、玉側から見た正規化後の座標で次のように決める。

```text
1段目から3段目: 0
4段目から6段目: 1
7段目          : 2
8段目から9段目: 3..20
```

8段目から9段目は、2段 x 9筋 = 18マスをそのまま区別する。
実装上は、正規化後の`rank`と`file`を使って次の番号にする。

```cpp
if (rank < 3) single = 0;
else if (rank < 6) single = 1;
else if (rank == 6) single = 2;
else single = 3 + (rank - 7) * 9 + file; // 3..20

king_bucket = stm_single * 21 + non_stm_single; // 0..440
```

`k29k29`より自陣付近の分類を少し粗くし、LayerStack数を抑えたい場合に使う。

### k29k29

`k29k29`は、玉1つを29 bucketに分ける。手番側玉と非手番側玉の組み合わせなので、
合計は`29 * 29 = 841` bucket。

玉1つのbucketは、玉側から見た正規化後の座標で次のように決める。

```text
1段目から3段目: 0
4段目から6段目: 1
7段目から9段目: 2..28
```

7段目から9段目は、3段 x 9筋 = 27マスをそのまま区別する。
実装上は、正規化後の`rank`と`file`を使って次の番号にする。

```cpp
if (rank < 3) single = 0;
else if (rank < 6) single = 1;
else single = 2 + (rank - 6) * 9 + file; // 2..28

king_bucket = stm_single * 29 + non_stm_single; // 0..840
```

`k9k9`より自陣付近の玉位置を細かく分ける一方、敵陣側と中央は粗くまとめる。
自玉が自陣にいる通常局面の差を見たい場合に使う。

## Hand Buckets

手駒bucketは、手番側の手駒bucketを上位側、非手番側の手駒bucketを下位側に置く。

### hand4

`hand4`は、角を1枚以上手駒に持っているかだけを見る。
片側2通り、合計は`2 * 2 = 4` bucket。

```cpp
single = bishop_count > 0 ? 1 : 0;
hand_bucket = stm_single * 2 + non_stm_single; // 0..3
```

角持ちは局面の性質を大きく変える一方、bucket数は非常に少ない。
`k13k13z`などの玉位置bucketと組み合わせてもLayerStack数を抑えたい場合に使う。

### hand16

`hand16`は、歩と角を1枚以上手駒に持っているかを2bitで表す。
片側4通り、合計は`4 * 4 = 16` bucket。

```cpp
single = 0;
if (pawn_count > 0)   single |= 1;
if (bishop_count > 0) single |= 2;

hand_bucket = stm_single * 4 + non_stm_single; // 0..15
```

`hand4`より少し細かく、歩持ちによる攻防の自由度も見たい場合に使う。
`hand64/64z/256/1024`よりはかなり軽い。

### hand64

`hand64`は、手駒の種類グループの有無を3bitで表す。
片側8通り、合計は`8 * 8 = 64` bucket。

```cpp
single = 0;
if (pawn_count + lance_count + knight_count > 0) single |= 1;
if (gold_count + silver_count + rook_count > 0)  single |= 2;
if (bishop_count > 0)                            single |= 4;

hand_bucket = stm_single * 8 + non_stm_single; // 0..63
```

`hand64`は、角持ちを独立に扱いながら、細かすぎる手駒分類を避けたい場合に使う。
同じ64 bucketでも、駒点zoneで分ける`hand64z`とは互換性がない。

### hand64z

`hand64z`は、手駒を点数化して片側8段階のzoneに分ける。
合計は`8 * 8 = 64` bucket。

```cpp
score =
    pawn_count
  + (lance_count + knight_count) * 2
  + (silver_count + gold_count) * 3
  + (bishop_count + rook_count) * 5;

single = min((score + 3) / 4, 7); // 0..7
hand_bucket = stm_single * 8 + non_stm_single; // 0..63
```

点数範囲は次の通り。

```text
single 0: score 0
single 1: score 1..4
single 2: score 5..8
single 3: score 9..12
single 4: score 13..16
single 5: score 17..20
single 6: score 21..24
single 7: score 25以上
```

`hand64z`は手駒量による粗い進行度分類である。手駒の種類を細かく区別しないので、
bucket数を抑えながら序盤/中盤/終盤の違いを後段に渡したい場合に使う。

### hand256

`hand256`は、手駒の種類グループの有無を4bitで表す。
片側16通り、合計は`16 * 16 = 256` bucket。

```cpp
single = 0;
if (pawn_count + lance_count + knight_count > 0) single |= 1;
if (silver_count + gold_count > 0)               single |= 2;
if (bishop_count > 0)                            single |= 4;
if (rook_count > 0)                              single |= 8;

hand_bucket = stm_single * 16 + non_stm_single; // 0..255
```

`hand256`は、手駒量ではなく手駒の種類を見たい場合のbucketである。
歩香桂を同じ軽い駒グループ、金銀を同じ金駒グループとしてまとめる。

### hand1024

`hand1024`は、手駒の種類グループの有無を5bitで表す。
片側32通り、合計は`32 * 32 = 1024` bucket。

```cpp
single = 0;
if (pawn_count > 0)                  single |= 1;
if (lance_count + knight_count > 0)  single |= 2;
if (silver_count + gold_count > 0)   single |= 4;
if (bishop_count > 0)                single |= 8;
if (rook_count > 0)                  single |= 16;

hand_bucket = stm_single * 32 + non_stm_single; // 0..1023
```

`hand1024`は`hand256`より歩の有無を独立に扱う。手駒状態の分類は細かくなるが、
LayerStack数が増えるため、教師密度が足りないと過学習しやすい。

## Combined Buckets

手駒bucketと玉位置bucketを組み合わせるときは、手駒bucketを上位側に置く。

```cpp
final_bucket = hand_bucket * king_bucket_count + king_bucket;
```

例:

```text
hand4_k3k3      : 4 * 9      = 36 buckets
hand4_k9k9      : 4 * 81     = 324 buckets
hand4_k9k9z     : 4 * 81     = 324 buckets
hand4_k13k13z   : 4 * 169    = 676 buckets
hand16_k3k3     : 16 * 9     = 144 buckets
hand16_k9k9     : 16 * 81    = 1296 buckets
hand16_k9k9z    : 16 * 81    = 1296 buckets
hand16_k13k13z  : 16 * 169   = 2704 buckets
hand64_k3k3     : 64 * 9     = 576 buckets
hand64_k9k9     : 64 * 81    = 5184 buckets
hand64_k9k9z    : 64 * 81    = 5184 buckets
hand64_k13k13z  : 64 * 169   = 10816 buckets
hand64_k21k21   : 64 * 441   = 28224 buckets
hand64_k29k29   : 64 * 841   = 53824 buckets
hand64z_k3k3    : 64 * 9     = 576 buckets
hand64z_k9k9    : 64 * 81    = 5184 buckets
hand64z_k9k9z   : 64 * 81    = 5184 buckets
hand64z_k13k13z : 64 * 169   = 10816 buckets
hand64z_k21k21  : 64 * 441   = 28224 buckets
hand64z_k29k29  : 64 * 841   = 53824 buckets
hand256_k3k3    : 256 * 9    = 2304 buckets
hand256_k9k9    : 256 * 81   = 20736 buckets
hand256_k9k9z   : 256 * 81   = 20736 buckets
hand256_k13k13z : 256 * 169  = 43264 buckets
hand256_k21k21  : 256 * 441  = 112896 buckets
hand256_k29k29  : 256 * 841  = 215296 buckets
hand1024_k3k3   : 1024 * 9   = 9216 buckets
hand1024_k9k9   : 1024 * 81  = 82944 buckets
hand1024_k9k9z  : 1024 * 81  = 82944 buckets
hand1024_k13k13z: 1024 * 169 = 173056 buckets
hand1024_k21k21 : 1024 * 441 = 451584 buckets
hand1024_k29k29 : 1024 * 841 = 861184 buckets
```

手駒bucketを使わない場合は`hand_bucket = 0`相当、玉位置bucketを使わない場合は
`king_bucket_count = 1`、`king_bucket = 0`相当として扱う。

## Generated Headers

`tools/build/nnue_arch_gen.py`はarchitecture名からheaderを生成する。
出力先を省略すると、実行ディレクトリによらず`source/nnue/architectures/`に出力する。

```bash
python3 tools/build/nnue_arch_gen.py \
  SFNN_halfka2_1024_7_64_hand64_k3k3
```

第2引数を指定すると、出力先ディレクトリを変更できる。

```bash
python3 tools/build/nnue_arch_gen.py \
  SFNN_halfka2_1024_7_64_hand64_k3k3 \
  /tmp/nnue_arch
```

探索速度の概算だけ見たい場合は、dummyの`nn.bin`を生成できる。

```bash
python3 tools/build/nnue_arch_gen.py \
  SFNN_halfka2_1024_7_64_hand64_k3k3 \
  --write-dummy-nn /tmp/nn.bin
```

dummyのデフォルトは`random-small`である。完全に0で初期化したい場合は
`--dummy-mode zero`を指定する。`progressN`付きの構成では、`nn.bin`と同じフォルダに
`progress.bin`も生成する。使用する評価関数とは別のダミー専用フォルダを指定すること。

## Finny reset updates

`-DUSE_LAZY_EVALUATE -DUSE_FINNY_TABLES`を指定すると、FT幅4096以下で
玉位置別・視点別のFinnyキャッシュを各Workerの`refreshTable`が所有する。
担当スレッド上でLarge Pageに確保し、対局の初期化や評価関数の再読み込み後に無効化する。
通常の`go`開始時は累積値スタックだけをリセットし、Finnyキャッシュは再利用する。
追加で`-DUSE_FINNY_RESET`を指定した場合のみ、通常の差分更新でresetになった視点も、
`refresh_accumulator()`と同じキャッシュを参照する。
`USE_FINNY_RESET`未定義時は従来のreset処理を使う。
resetしない視点は従来どおり直前局面から差分更新する。

キャッシュが未初期化の場合はbiasから全再計算する。`USE_FINNY_RESET`定義時は、
remove/addする重み列の合計が全特徴量の加算本数以上になる場合も全再計算する。
それ以外ではキャッシュから変化した特徴量だけを更新する。
追加の重みテーブルやモデル形式の変更は不要である。

`isready`後の`test nn test_accumulator 100`では、通常差分更新とFinnyによるrefreshを、
キャッシュを通さない全再計算と比較する。accumulator全要素、評価値、undo/redoを検証する。

`test nn test_nnz`は、疎な全結合層で使う非ゼロ入力の列挙を検査する。
SIMDの処理単位の端数を含む複数の入力を単純な走査結果と照合し、成功時に`test_nnz passed`を出力する。
SSSE3以上のx86またはNEON 8以上のテストコマンド有効ビルドで使え、評価関数の読み込みは不要である。

SFNN版の`test nn test_sparse_affine`と`test nn test_dense_affine`は、それぞれ疎な層と通常の
全結合層の出力を通常の行列積と照合し、パラメーターの読み書きも検査する。
疎な層は入力幅32・66・96・1536、出力幅8・16を検査する。
通常の層は入力幅32・64・96、出力幅1・3・8・16の組み合わせを検査する。
幅32と96は、AVX512の非ゼロ入力列挙でSIMD単位の端数が出る構成を含む。
いずれも評価関数の読み込みは不要である。

SFNN版の`test nn test_activation`は、活性化層の個別計算と融合計算を検査する。
入力幅7・8・15・16・32を対象とし、評価関数の読み込みは不要である。

変更前後の比較は、リポジトリルートから次のように実行できる。

```sh
python3 tools/memo/bench_finny_reset.py --build \
  --extra-cppflags='-DUSE_LAZY_EVALUATE -DUSE_FINNY_TABLES' \
  --eval-dir ../inbox/evalTuyo12-20261025 \
  --arch SFNN_halfka2_2304_15_64_progress8 \
  --nodes 2000000 --warmup-nodes 500000 --rounds 4
```

`finny_reset`だけに`USE_FINNY_RESET`を定義する。
`baseline`には定義せず、従来のreset処理とFinny更新条件を使う。
両方ともAVX512VNNI、Lazy Evaluate、Finny Tablesを有効にしてビルドする。
オブジェクトと実行ファイルは構成ごとに分離する。

`bench`標準4局面を使い、実行順を交互に入れ替える。モデル読み込み後に
ウォームアップし、実測ノード数と時間からNPSを集計する。
`build/finny-reset/`にバイナリ、生ログ、モデルとバイナリのハッシュ、`results.json`を保存する。
4・8スレッドでは`--threads`と`--pin`を変更し、同じバイナリを`--bin-dir`で再利用する。
`--checks-from build/finny-reset/results.json`で同じバイナリ・モデルの検証を再利用できる。
再利用時も同じ`--extra-cppflags`を指定すること。

## Additional SFNN experiments

FTタイルのレジスタ数は、FT幅とSIMD幅からコンパイル時に選ぶ。
AVX512では既定の上限を24本とし、タイルがFT幅を割り切る範囲で使用本数を決める。

次の実験用指定で候補を個別に比較できる。モデル形式と評価値は変更しない。
専用化・融合はデフォルトでは無効である。

| EXTRA_CPPFLAGS | 対象 |
| --- | --- |
| `-DNNUE_FT_SPECIALIZED` | 通常更新のremove 1/add 1とremove 2/add 2を固定本数のループで処理する。 |
| `-DNNUE_FT_SPARSE8` | AVX2／AVX512・SFNN向け。FT1024・1536・2304などで、FT重みを8bit＋少数の補正値として格納し、差分更新の重み転送量を減らす。 |
| `-DNNUE_FT_REGS=8` / `12` / `24` | AVX512のFTタイル用レジスタ数の上限を指定する。実際の使用本数はFT幅に応じて選ばれる。 |
| `-DNNUE_SFNN_FUSED_FT` | EWM変換と疎入力の第1層を融合する。生成architectureの16出力・FT幅128の倍数・8bit重み向け。 |

`NNUE_FT_SPARSE8`は読み込み時の可逆な変換であり、モデルファイルと評価値は変更しない。
重みの確保領域は従来のままで、よく読む重みをその前半に詰める。
補正位置の索引として、入力特徴量ごとに4バイトを追加する。
補正が必要な重みが全体の1/128を超えるモデルでは、従来の16bit方式を使う。
8bit方式では通常更新の1対1・2対2の専用処理も内部で使うため、`NNUE_FT_SPECIALIZED`の追加は不要。
本方式はデフォルト無効。使用時は既存の`-DUSE_LAZY_EVALUATE -DUSE_FINNY_TABLES -DUSE_FINNY_RESET`に
`-DNNUE_FT_SPARSE8`を追加する。AVX2／AVX512以外ではこの指定を無視する。

SFNNv20のThreatFull／ThreatFullSDはFT重みを最初から8bitで保持するため、
`NNUE_FT_SPARSE8`による変換は行わない。
AVX512のSFNN探索では、この設定にかかわらず着手時に履歴テーブルを先読みする。
共通の`prefetch()`を無効にするには`-DNO_PREFETCH`を指定する。

融合版は、既存の8出力用カーネルとは別にAVX512VNNIの16出力用カーネルを使う。
`test nn test_accumulator`では、融合前後の第1層の生の整数出力も比較する。
Finnyの相殺除去は重複する特徴量の個数を保ち、駒落ちなどの重複にも対応する。

```sh
python3 tools/memo/bench_sfnn_experiments.py --build \
  --eval-dir ../inbox/evalTuyo12-20261025 \
  --arch SFNN_halfka2_2304_15_64_progress8 \
  --threads 1 --pin 2 --nodes 2000000 --warmup-nodes 500000 --rounds 4
```

全構成で`-DUSE_LAZY_EVALUATE -DUSE_FINNY_TABLES -DUSE_FINNY_RESET`とAVX512VNNIを使う。
実験の基準は8レジスタに固定し、レジスタ数以外の候補も8レジスタで比較する。
各バイナリをロードしたまま保持し、探索は1構成ずつ実行する。
`bench`標準4局面を使い、各測定にウォームアップを付け、順序を入れ替えて比較する。
`build/sfnn-experiments/`にバイナリ・生ログ・検証結果・`results.json`を保存する。
8・32スレッドは同じバイナリを`--bin-dir`で指定し、`--checks-from`に
最初の`results.json`を指定して検証を再利用する。CPU listとノード数も変更すること。

## Implementation

探索時のbucket計算は`source/nnue/network.cpp`の
`stack_index_for_nnue()`に実装されている。

architecture headerの生成は`tools/build/nnue_arch_gen.py`が行う。
このスクリプトはarchitecture名の解析、入力特徴量、次元数、LayerStack数、
bucket数、`Fc0Layer`と`NetworkArchitecture`型の選択だけを生成する。

SFNNの具体的な推論処理は`source/nnue/architectures/sfnn_network.h`に置く。
`propagate()`や`propagate_from_accumulator()`など、探索速度に影響する処理を
`nnue_arch_gen.py`の文字列生成に埋め込まない。

dummy `nn.bin`の生成処理は`tools/build/nnue_dummy_gen.py`に置く。
互換のため、`nnue_arch_gen.py --write-dummy-nn`からも呼び出せる。

新しい入力特徴量やLayerStack方式を追加するときは、生成器、探索時bucket計算、
学習器側のbucket計算を同時に更新すること。

## NNUE/SFNNのNUMAノード別重み複製

NNUE/SFNNの重みは、Stockfishと同じ`LazyNumaReplicatedSystemWide`で
NUMAノード別に配置する。追加のビルドオプションは不要。
Engineが重みを所有し、`isready`で読み込んだ後、各Workerが必要なノードの複製を参照する。

```sh
make -j tournament COMPILER=clang++ \
  YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfkahm2_2304_15_64_k9k9_progress8 \
  TARGET_CPU=AVX512VNNI \
  EXTRA_CPPFLAGS='-DUSE_LAZY_EVALUATE=4 -DUSE_FINNY_TABLES -DUSE_FINNY_RESET -DNNUE_FT_SPARSE8'
```

`NumaPolicy`は従来どおり指定する。`auto`では必要に応じてバインドし、`none`では
全Workerがノード0の重みを参照する。明示的なCPU割り当ても使用できる。
FT、後段の全LayerStack、進行度パラメーターをまとめて複製し、探索前に
各Workerが参照する複製を準備する。NUMA設定変更時には複製も作り直す。

共有メモリはOSの物理NUMAノードを識別して使い分ける。同じOSノード内を
L3や手動設定で分割した論理ノードでは、重みの実体を共有できる。
実際に複数の物理ノードへ配置する場合は、その分のメモリを消費する。
1物理ノードのPCでは、ノード間メモリアクセスを減らす効果は検証できない。
