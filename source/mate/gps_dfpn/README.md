# GPS将棋の df-pn 移植

このディレクトリには、GPS将棋の OpenShogiLib の df-pn を、やねうら王の局面・指し手・手駒に対応させた実装を置いています。実装は移植・検証中です。

やねうら王詰将棋エンジンの `SolverType` で `GPSHistoryExperimental` を選ぶと、履歴付きの試験ソルバーを使えます。`isready` で `USI_Hash` 分の記録表を確保し、他のソルバーに切り替えると解放します。履歴や探索中の一時領域はこの上限に含まれません。

探索は現在1スレッド、最大19手で、返す詰み手順は最短とは限りません。制限手数内で詰みが見つからない場合や、循環を判断できない場合は `checkmate none` を返します。`position sfen` より前の履歴は分からないため、そのSFENを履歴の始点とみなします。

移植元は [OpenShogiLib](https://github.com/TadaoYamaoka/osl) のコミット `3528a3f32230b4595ce9c383d3e19a8d3c662377` です。`proof_disproof.h` は `core/osl/checkmate/proofDisproof.h`、`proof_pieces.h` は `std/osl/checkmate/proofPieces.h`、`disproofPieces.h`、`proofPiecesUtil.h` と `core/osl/bits/pieceStand.h`、`record.h` は `std/osl/checkmate/dfpnRecord.h` を基にしています。著作権表示とライセンス条件は [OSL-LICENSE.txt](OSL-LICENSE.txt) を参照してください。
