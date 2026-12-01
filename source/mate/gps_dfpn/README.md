# GPS将棋の df-pn 移植

OpenShogiLib の `osl::checkmate::Dfpn` を、やねうら王の局面・指し手・手駒を使う詰み探索として移植する作業です。現段階では証明数・反証数、証明駒・反証駒の逆変換・集約、手順の符号化、局面の記録型、同じ盤面内の優越判定、手順依存の循環記録と探索結果の親局面への伝播処理を移植しており、ソルバーとしてはまだ利用できません。

移植元として、[OpenShogiLib](https://github.com/TadaoYamaoka/osl) のコミット `3528a3f32230b4595ce9c383d3e19a8d3c662377` を参照しています。`proof_disproof.h` は `core/osl/checkmate/proofDisproof.h`、`proof_pieces.h` は `std/osl/checkmate/proofPieces.h`、`disproofPieces.h`、`proofPiecesUtil.h` と `core/osl/bits/pieceStand.h`、`record.h` は `std/osl/checkmate/dfpnRecord.h` を基にしています。著作権表示とライセンス条件は [OSL-LICENSE.txt](OSL-LICENSE.txt) に記載しています。

実装は現在のやねうら王の df-pn とは独立させます。証明・反証に必要な手駒、循環、合流、置換表、指し手生成、探索停止と読み筋の各処理を移植し、原実装との結果比較を行ってから、詰将棋エンジンへ接続します。

`RecordTable` は攻方を固定し、盤面キーごとに `RecordList` を保持します。単一スレッド専用で、並列探索時の記録統合、探索量・メモリ使用率に応じた自動回収は未移植です。

`RecordList` は、同じ盤面・手番・攻方と駒の総数を持つ局面同士でのみ使います。元実装は同じ盤面と先手の手駒から後手の手駒も一意に定まる前提です。駒落ちや片玉など、初期局面間で駒の総数が異なる場合は、表の所有者が記録をクリアする必要があります。循環の結果は手順依存なので `RecordList` へは保存しません。並列利用時の同期も表の所有者が担当します。

`PathTable` は攻方を固定し、手番を含む盤面キーごとに `PathList` を保持します。盤面キーの全ビットで一致を判定します。駒の総数が変わる初期局面では所有者が表をクリアします。元実装のメモリ使用率による回収閾値の追加調整は未接続です。

`PathList` は同じ盤面・手番・攻方・駒の総数の探索内で使います。循環を手順ごとに記録し、訪問中の局面について持ち駒の優劣も調べます。不要な記録の回収時には、訪問中以外の記録への参照は無効になり得ます。並列利用時の同期は所有者が担当します。

GPS将棋の王手生成は打歩詰め候補を記録しますが、やねうら王の通常の指し手生成は打歩詰めを除外します。打歩詰め候補を別途検出し、やねうら王の合法手から攻方の王手を生成する処理を追加しています。王手の順序はGPS将棋と異なり、原実装との網羅的な比較は未実施です。受方の応手生成と終端判定は未移植です。

手順の符号化は [cshogi の OslDfPn](https://github.com/TadaoYamaoka/cshogi/blob/5e9e03d81fe2717cd8e2e3bfdbc849a75f2e495f/src/osl_dfpn.cpp) と同じ初期乱数表を使用します。通常手、成り、駒打ちの符号が一致することを確認しています。現在の `PathEncoding` はnull moveを受け付けません。

証明数・反証数の値、攻防の順序、打歩詰め判定、手駒の変換、手順符号と優越判定は次で確認できます。

```sh
python3 -m unittest tools.build.tests.test_gps_dfpn_proof
```
