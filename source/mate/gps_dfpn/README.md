# GPS将棋の df-pn 移植

このディレクトリには、GPS将棋の OpenShogiLib の df-pn を、やねうら王の局面・指し手・手駒に対応させた実装を置いています。実装は移植・検証中です。

通常のやねうら王詰将棋エンジンでは、`SolverType` で `GPSHistoryExperimental` を選ぶと履歴付きの試験ソルバーを使えます。`isready` で `USI_Hash` に設定した上限の表用領域を確保し、別のソルバーに切り替えると解放します。履歴や探索中の一時領域はこの上限に含まれません。

`Threads` が２以上なら既存のスレッドプールを使って同一局面を並列に調べます。実際のワーカー数は探索状況によって変わり、速度向上は保証されません。深さは固定19手ではなく、探索器の `MAX_PLY - 1`、局面履歴の残容量、および指定された深さ・対局手数の上限に制約されます。返す詰み手順は最短とは限りません。

制限内に結論が得られない場合や循環を判断できない場合は `checkmate none` を返します。`go mate` の制限時間を過ぎた場合は `checkmate timeout` を返します。`position sfen` より前の履歴は分からないため、そのSFENを履歴の始点とみなします。

本家との探索順・局面表の比較は、別の本家型試験経路で進めています。`GPSHistoryExperimental` は現在も履歴付き探索を使っており、その比較結果を実用経路の速度や動作の一致として扱うことはできません。

## 駒番号付き利き表の実験

詰将棋エンジンのビルドに `-DGPS_PACKED_EFFECT_STUDY` を指定すると、本家の駒番号付き64bit利き表と方向別到達端を参考にした試験実装を使用します。通常ビルドでは無効です。試験版は各着手・取り消しで短い利きと、遮断・開放される長い利きの区間を更新し、GPS df-pn の利き数の照会に使います。盤上・手駒を通じて駒番号を保持し、駒の総数が通常の将棋の上限を超える局面では既存の利き計算へ戻ります。各駒への長い利きを記録する `EffectedNumTable` 相当と、盤上駒・成駒・利きを受けた駒の集合、変化した升・駒の情報、玉から各方向の障害物、pin/open、King8Info も保持します。差分更新の細部や本家との全情報の一致は引き続き検証中です。

検証用にさらに `-DGPS_PACKED_EFFECT_VERIFY` を指定すると、局面設定と各着手・取り消しの後に利き表を再構築して比較し、先後の利き数を既存の `attackers_to()` と照合します。検証は遅いため、速度計測には付けません。2026-12-17 の旧試作の10問計測では通常版より遅く、標準採用に向けた速度改善は未確認です。

さらに `-DGPS_LAZY_PROBE_STUDY` を指定すると、履歴付き置換表で子局面を一時的に照会する間は利き表の更新を保留します。その間の利き数は通常の盤面から求め、着手を取り消してから利き表の使用を再開します。検証付きビルドでは再開時に利き表の整合性も確認します。この設定は `GPS_PACKED_EFFECT_STUDY` が必要です。

移植元は [OpenShogiLib](https://github.com/TadaoYamaoka/osl) のコミット `3528a3f32230b4595ce9c383d3e19a8d3c662377` です。`proof_disproof.h` は `core/osl/checkmate/proofDisproof.h`、`proof_pieces.h` は `std/osl/checkmate/proofPieces.h`、`disproofPieces.h`、`proofPiecesUtil.h` と `core/osl/bits/pieceStand.h`、`record.h` は `std/osl/checkmate/dfpnRecord.h` を基にしています。著作権表示とライセンス条件は [OSL-LICENSE.txt](OSL-LICENSE.txt) を参照してください。
