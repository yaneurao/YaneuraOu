# GPS将棋の df-pn 移植

OpenShogiLib の `osl::checkmate::Dfpn` を、やねうら王の局面・指し手・手駒を使う詰み探索として移植する作業です。現段階では証明数・反証数の型と、着手を戻すときの証明駒・反証駒の変換を移植しており、ソルバーとしてはまだ利用できません。

移植元として、[OpenShogiLib](https://github.com/TadaoYamaoka/osl) のコミット `3528a3f32230b4595ce9c383d3e19a8d3c662377` を参照しています。`proof_disproof.h` は `core/osl/checkmate/proofDisproof.h`、`proof_pieces.h` は `std/osl/checkmate/proofPieces.h` と `disproofPieces.h` を基にしています。著作権表示とライセンス条件は [OSL-LICENSE.txt](OSL-LICENSE.txt) に記載しています。

実装は現在のやねうら王の df-pn とは独立させます。証明・反証に必要な手駒、循環、合流、置換表、指し手生成、探索停止と読み筋の各処理を移植し、原実装との結果比較を行ってから、詰将棋エンジンへ接続します。

証明数・反証数の値、攻方・受方にとっての順序、打歩詰め判定、手駒の変換は次で確認できます。

```sh
python3 -m unittest tools.build.tests.test_gps_dfpn_proof
```
