# GPS将棋の df-pn 移植

このディレクトリには、GPS将棋の OpenShogiLib の df-pn を、やねうら王の局面・指し手・手駒に対応させた実装を置いています。実装は移植・検証中です。

通常のやねうら王詰将棋エンジンでは、`SolverType` で `GPSHistoryExperimental` を選ぶと履歴付きの試験ソルバーを使えます。`isready` で `USI_Hash` に設定した上限の表用領域を確保し、別のソルバーに切り替えると解放します。履歴や探索中の一時領域はこの上限に含まれません。

`Threads` が２以上なら既存のスレッドプールを使って同一局面を並列に調べます。実際のワーカー数は探索状況によって変わり、速度向上は保証されません。深さは固定19手ではなく、探索器の `MAX_PLY - 1`、局面履歴の残容量、および指定された深さ・対局手数の上限に制約されます。返す詰み手順は最短とは限りません。

制限内に結論が得られない場合や循環を判断できない場合は `checkmate none` を返します。`go mate` の制限時間を過ぎた場合は `checkmate timeout` を返します。`position sfen` より前の履歴は分からないため、そのSFENを履歴の始点とみなします。

本家との探索順・局面表の比較は、別の本家型試験経路で進めています。`GPSHistoryExperimental` は現在も履歴付き探索を使っており、その比較結果を実用経路の速度や動作の一致として扱うことはできません。

移植元は [OpenShogiLib](https://github.com/TadaoYamaoka/osl) のコミット `3528a3f32230b4595ce9c383d3e19a8d3c662377` です。`proof_disproof.h` は `core/osl/checkmate/proofDisproof.h`、`proof_pieces.h` は `std/osl/checkmate/proofPieces.h`、`disproofPieces.h`、`proofPiecesUtil.h` と `core/osl/bits/pieceStand.h`、`record.h` は `std/osl/checkmate/dfpnRecord.h` を基にしています。著作権表示とライセンス条件は [OSL-LICENSE.txt](OSL-LICENSE.txt) を参照してください。
