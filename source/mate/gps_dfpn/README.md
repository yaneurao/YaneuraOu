# GPS将棋の df-pn 移植

このディレクトリには、GPS将棋の OpenShogiLib の df-pn を、やねうら王の局面・指し手・手駒に対応させた実装を置いています。実装は移植・検証中です。

移植元は [OpenShogiLib](https://github.com/TadaoYamaoka/osl) のコミット `3528a3f32230b4595ce9c383d3e19a8d3c662377` です。`proof_disproof.h` は `core/osl/checkmate/proofDisproof.h`、`proof_pieces.h` は `std/osl/checkmate/proofPieces.h`、`disproofPieces.h`、`proofPiecesUtil.h` と `core/osl/bits/pieceStand.h`、`record.h` は `std/osl/checkmate/dfpnRecord.h` を基にしています。著作権表示とライセンス条件は [OSL-LICENSE.txt](OSL-LICENSE.txt) を参照してください。
