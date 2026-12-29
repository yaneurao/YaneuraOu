# 詰み探索のテスト

`python3 tools/tests/mate/root_dfpn_smoke.py ENGINE EVAL_DIR` は通常のNNUE・SFNN版で、RootDfpnTimeを100msに設定し、1・4スレッドで通常探索への移行、外部停止後の再探索、即詰み、履歴付きのノード指定探索を検査する。

`python3 tools/tests/mate/certificate/test_gps_alternate_proof_dag.py` は、記録された攻方の手が循環するとき別の手を試し、失敗した探索中の局面だけを戻して完成済み局面を再利用する抽象モデルを検査する。攻方の選択と受方の全応手を含む３・４頂点の全グラフについて、経路ごとに全探索するモデルと詰みの有無を照合し、返った証明の全辺と非循環性も確認する。実装の提案を検討するためのモデルであり、エンジンへの実装や、実局面・置換表の更新・メモリ上限・停止時の正しさを検証したものではない。

`python3 tools/tests/mate/certificate/test_gps_fixed_proof_dag.py` は、攻方の証明手を局面ごとに固定し受方の全応手を含む抽象グラフで、完了済み局面を再利用する深さ優先探索と、再利用しない全分岐探索の結果・最長深さを照合する。３・４頂点の全グラフを対象とするモデル検査であり、エンジンの指し手生成、変化する置換表やオラクル、実局面の証明の正しさを検証するものではない。

実探索から固定証明グラフを出力する診断ツールは、Linux/AVX2 で次のように専用オブジェクトディレクトリへビルドできる。Clang、LLD、python-shogi と、出力先でのハードリンク作成が必要。通常のエンジンや USI オプションには接続しない。

```sh
tools/tests/mate/certificate/build_gps_export_fixed_proof_graph.sh /tmp/gps-graph-export /tmp/gps-graph-export-objects
python3 tools/tests/mate/certificate/gps_export_fixed_proof_graph_smoke.py /tmp/gps-graph-export
/tmp/gps-graph-export ROOT_SFEN_FILE GRAPH_TSV 4096
python3 tools/tests/mate/certificate/gps_verify_fixed_proof_graph.py ROOT_SFEN_FILE GRAPH_TSV
```

出力ツールの第３引数は探索用３領域の合計 MiB（4〜4096）で、プロセス全体のメモリ上限ではない。第４引数に正の探索・復元合計ノード上限を指定でき、省略時は無制限。入力SFEN以前の履歴を考慮せず、部分応手・本家型生成順・２回反復の研究設定を使う。`--threads N`（1〜32）で探索スレッド数を指定できる。２以上では共有局面表と試験用executorを使い、ワーカー群の終了後にグラフを確定する。これはエンジンの待機スレッドプールの速度測定ではない。

`--alternates` を追加すると、記録手が循環・証明不足などで未完成のとき別の合法王手を試す。既定では無効で、一般の正しさや性能は検証中。この探索も同じノード予算を消費し、残り予算がなくなれば従来復元には進まない。`--graph-nodes N` はグラフ部分のみに正の上限を設け、そこに達しても合計予算が残れば従来復元へ移る。省略時は個別上限なし。実行結果の `graph_status` はグラフ自体の完了・循環・ノード上限などを示し、後続の従来復元の結果とは別である。

グラフが完成した場合のみ `GRAPH_TSV` として確定し、循環・領域不足・ノード上限や従来復元への移行時には部分出力を破棄する。従来復元が成功してもグラフ未完成なら出力を確定しない。指定先と `GRAPH_TSV.partial` が既存の場合は上書きしない。外部から強制終了された場合は `.partial` が残りうる。大きな局面ではメモリを監視し、エンジンを複数同時に起動しない。

`python3 tools/tests/mate/certificate/gps_verify_fixed_proof_graph.py ROOT_SFEN_FILE GRAPH_TSV` は、固定証明手の証明グラフをpython-shogiで独立検証する。根ファイルはSFEN１行（任意で先頭に名前とタブ）、グラフは１行につきSFEN・選択したUSI手・深さをタブ区切りとし、詰み上がりの手は `-` とする。攻方の合法な王手、受方の全合法応手、詰み上がり、全辺で深さが減ることと最長応手を検査する。通常ソルバーにはグラフの出力機能はなく、診断用データの検証に使う。全局面をメモリに保持するため、大きい入力の処理には相応の容量と時間が必要。 回帰テストは `python3 tools/tests/mate/certificate/test_gps_verify_fixed_proof_graph.py`。

`python3 tools/tests/mate/certificate/gps_verify_selected_mate.py RESULTS... --depth 7 --node-limit 200000 --output OUTPUT` は、`gps_position_parallel_corpus.py` のJSON Linesに記録された初手を固定し、cshogiの合法手生成を使って全応手に対する詰みを独立に調べる。探索中の同一局面の再出現は詰みとして扱わない。同じ局面・初手・検証手数は複数入力間で再検証せず、結果は各入力に対応して出力する。`--line-depth` を指定すると、各返答手順の長さを検証手数にする。上限に達した場合は `unresolved`、指定手数以内に証明できなかった場合は `not-proven-within-depth` とし、一般の不詰を意味しない。表示された一筋の長さだけでは全応手の手数上限とは限らないため、ソルバーがその上限を保証するときだけ `--assert-line-bound` で違反をエラーにできる。回帰テストは `certificate/test_gps_verify_selected_mate.py`。

検証器はcshogiの１手詰め候補を先に試すが、合法な王手・反復なし・応手なしを自ら確認した場合だけ採用する。候補を見つけられなければ全合法手を調べる。`--no-fast` で候補の先行検査を無効にできる。ノード上限までに調べる順序は設定によって変わる。

`--hint-node-limit 2000000` を指定すると、初手の後でcshogiのdf-pnを別のノード上限で実行し、詰み候補の指し手を攻方の合法手の順序付けにだけ使う。df-pnの判定は証明として採用せず、引き続き同一局面の再出現を避けながら全応手を独立に検証する。候補が不正または見つからない場合は通常順で検証する。出力の `hint.nodes` はdf-pn側、`nodes` は全応手を検証した側のノード数であり、上限も別々である。df-pnの表は検証器の外部領域を使う。

`gps_position_parallel_usi.py MATE_ENGINE` は通常版と研究版の両方で `GPSdfpn` の1・4・16スレッド探索、ノード上限、停止・再開、不詰、手順を反映した現局面からの探索を確認する。`OptimalLine` では各手の最短・最長性と反復を通算したノード上限も検証する。`IntendedLine` では図巧第5番の途中局面で駒余りと同手数の応手選択、ノード制限を調べる。`AnyMate` でノード上限なしの双玉では、近接王手だけでは見逃す局面を含め、短手数探索で得た初手が3手・5手以内の詰みを強制することと、2手短い上限では手順を返さないことも確認する。最後に、従来の手順復元上限を超える `muso016` と、20万ノード上限の `muso099` を１スレッド・Hash 4096 MiBで解き、返答された一筋の合法性と詰み上がりを確認する。この局面の応答待ちには時間上限を設けない。検証にはcshogiとpython-shogiが必要。

`gps_position_parallel_corpus.py ENGINE POSITIONS --output RESULTS` は局面表版の並列ソルバーでSFENを順に解き、返答された1本の手順の合法性・王手・反復・終局をpython-shogiで確認する。片玉SFENも受け付ける。入力は1行1局面で、必要なら `名前<TAB>SFEN` とする。`--threads`、`--hash-mib`、`--nodes`、`--repeat` で条件を指定する。結果はJSON Linesで保存し、未確定や不詰はそのまま記録する。返答手順の検査であり、全応手についての独立証明ではない。エンジンは1プロセスだけ起動し、局面を順次処理する。

`--require-mate` を付けると、未確定・不詰を含め、検証に通る詰み手順が返らなかった場合は終了コード1を返す。JSON Lines の `hash_mib` は指定した USI_Hash、`time_ms` は最後の USI info time（未出力なら null）を表す。

長手数の手動テストには[ミクロコスモスの棋譜](https://github.com/akicho8/bioshogi/blob/master/workbench/microcosmos.kif)の初期局面を使う。Linux で次のように実行する。置換表の 8 GiB に加えてスレッドごとの作業領域が必要なので、他の詰将棋エンジンと同時に走らせない。既定の AnyMate では作意の 1525 手と異なる手順も認める。

```sh
(ulimit -s 65536 && python3 tools/tests/mate/gps_position_parallel_corpus.py ./ENGINE \
  tools/tests/mate/data/gps_microcosmos.sfen --threads 32 --hash-mib 8192 \
  --require-mate --output /tmp/gps-microcosmos.jsonl)
```

同ツールの `--verify-no-mate-reply` は、不詰と返された両玉局面について、攻方の全合法王手それぞれに「応手後に攻方の合法王手がない」玉方の応手が存在する場合、cshogiで不詰を独立に証明する。結果と応手はJSONの `nomate_proof` に記録する。この方法で証明できない場合は `unresolved` とし、詰みを意味しない。`data/gps_position_no_mate_one_reply.sfen` は、王手が存在しこの方法で証明できる100局面。問題集の局面から手番側の持駒を除いて作成したもので、反復を伴う不詰の安全性を検証するものではない。

`certificate/gps_cycle_certificate.py 'SFEN' --max-states 20000 --write-certificate FILE` は、cshogiの合法手で局面グラフを作り、未展開の手と玉方の逆王手を攻方有利としても詰まない場合に限って不詰の証明を保存する。反復後も着手を許すため、循環を含む不詰の検証に使える。上限に達して `unknown` となる場合は不詰を意味しない。`certificate/gps_cycle_verify_certificate.py FILE --require-structural` は保存された局面集合を再検査する。両者とも合法手生成にはcshogiを使い、片玉は対象外。`data/gps_cycle_no_mate.json` は循環を含む両玉の不詰証明で、関連する単体テストは `certificate/test_gps_cycle_certificate.py` にある。

`gps_position_parallel_corpus.py` に `--verify-no-mate-graph FILE` を指定すると、入力が1局面のとき、その局面と一致するグラフ証明を検証してからエンジンを実行する。証明済みの局面で合法な詰み手順が返った場合は矛盾として失敗し、エンジンの未確定はそのまま記録する。入力局面と証明根の不一致や不正な証明は探索前に拒否する。

複数局面では `--verify-no-mate-graphs FILE` にラベル付きJSON Linesの証明を指定する。局面数・ラベル・各証明の根が入力と一致する必要がある。`data/gps_cycle_no_mate_123.sfen` と `data/gps_cycle_no_mate_123.jsonl` は、研究用局面表ソルバーの循環処理を検討するための123局面と不詰証明である。各証明はcshogiの合法手生成で検証するため、合法手生成そのものの独立比較ではない。

`--verify-known-mate-depth N` を指定すると、各入力局面がN手以内に詰むことを、同一局面の反復を許さないcshogi全幅探索で実行前に証明する。証明上限は `--verify-known-mate-nodes` で指定し、証明できない場合はエンジン実行前に中止する。エンジンが不詰と返した場合は矛盾として失敗する。`data/gps_position_known_mate_300.sfen` は3・5・7手詰め各100局面で、N=7で検証できる。`data/gps_position_known_mate7_200.sfen` は別標本の７手詰め200局面で、同じ条件で検証できる。エンジンが返した1本の合法手順は、その初手に対する全応手の詰み証明とは別である。

`gps_public_usi.py MATE_ENGINE` は既定の `GPSdfpn` / `AnyMate` での探索、公開する3種類の `SolverType` の表示と切り替え、SFENと手順付き入力の解答の一致、停止と探索制限を検証する。cshogiと `YANEURAOU_MATE_ENGINE` ビルドが必要。

`gps_history_gps_short_corpus.py` で `GPS_HISTORY_GPS_DAG_BYTES` に正のバイト数を指定すると、履歴付き研究探索の部分応手・全幅化・D2と、有界の訪問記録を有効にして独立検証する。探索中の２回反復判定は `GPS_HISTORY_GPS_TWO_FOLD` で指定する。訪問記録は研究用で、探索記録の容量とは別に確保する。公開ソルバーには接続していない。

訪問記録なしの同条件と比べるには、`GPS_HISTORY_GPS_DAG_BYTES` の代わりに `GPS_HISTORY_GPS_STUDY` を指定する。`GPS_HISTORY_GPS_DIAGNOSTIC` は集計回数、回収・失敗件数、訪問表の使用量を標準エラーに出力する。

`GPS_HISTORY_GPS_DAG_BYTES` と `GPS_HISTORY_GPS_CROSS_FRONTIER` を併用すると、同じ局面・攻方・残り手数の未確定の正の有限値を別履歴の初期値として試す。確定結果や指し手は共有しない。未確定値は履歴を照合しない研究用の推定値であり、公開ソルバーには接続していない。

`gps_dag_presence_twofold.py CORPUS_BINARY` は上記の研究設定で13局面の履歴付き２回反復を調べ、詰みと不詰をcshogiによる独立探索で検証する。訪問表容量は既定64 KiBで、`GPS_HISTORY_GPS_DAG_BYTES` で変更できる。

`gps_worker_lifecycle.py MATE_ENGINE` は複数の公開ソルバーを切り替えながら連続探索、探索中の `stop`、時間切れとその後の再探索を確認する。

`gps_public_one_king_usi.py MATE_ENGINE` は攻方の玉がない1手詰めを先手・後手それぞれ、3手詰めを先手で公開GPSソルバーに解かせる。python-shogi 1.1.1で手順の合法性と終局を検証し、3手詰めは初手に対する玉方の全合法応手も確認する。

`gps_public_corpus.py MATE_ENGINE POSITIONS.sfen --solver GPSdfpn --output /tmp/results.tsv` は、指定した両玉局面をUSI経由で探索し、返された手順の合法性と終局を確認する。さらに履歴付きのcshogi全幅探索で初手に対する玉方の全応手を検証する。独立検証のノード上限を超えた場合は `unresolved` と記録する。探索上限や検証上限は `--depth`、`--nodes`、`--hash-mib`、`--verify-nodes` で指定でき、`--threads` でスレッド数を指定できる。`--nodes 0` はノード数無制限を指定する（時間制限は残る）。各SFEN以前の履歴は不明とし、SFENを履歴の始点とみなす。出力には局面番号・結果・探索ノード数・独立検証の結果・手順・探索中の `info string`・局面のSHA-256・ソルバー・手数を記録する。ソルバーごとにノードの数え方が異なるため、ノード数だけで速度は比較できない。

`--solver TanukiMate` はtanuki詰将棋エンジンを直接起動する。このエンジンは `depth` を探索上限として扱わないため、指定手数を超える詰み手順は `mate-outside-depth` として分けて記録する。独立探索が、表示手順と指定手数の長い方以内で詰みを確認できなかった場合は `not-proven-within-depth` と記録する。より長い詰みを否定するものではない。やねうら王側との同一手数制限の比較ではない。

`gps_reverify_public_corpus.py POSITIONS.sfen RESULTS.tsv --solver TanukiMate --depth 7 --output /tmp/reverified.tsv` は、元と同じ局面リストと比較結果を使い、独立検証が未確定だった詰み初手をエンジン探索をやり直さずに再確認する。`--verify-nodes` で独立検証の上限を変えられる。元の比較時と同じソルバー名・手数を指定する。局面と設定を確認できない旧6列形式は `--allow-legacy` を明示した場合のみ受け付ける。

`gps_select_benchmark.py ARCHIVE OUTPUT_DIR --member mate7.sfen --count 10000 --seed 20261211` は、問題集ZIPの指定ファイルから再現可能な無作為標本を抽出し、元ZIP・標本のSHA-256、抽出元行番号を保存する。出力先は存在しないディレクトリを指定する。

`gps_usi_benchmark.py ENGINE POSITIONS.sfen OUTPUT_DIR --solver GPSdfpn --count 10000 --expected-plies 7` は1スレッドで連続して解き、USI経由の総経過時間と各局面の結果を記録する。`--expected-plies` は問題集の手数ラベルで、探索には影響しない。手数を指定して解く場合は `--solver GPSdfpn --depth 7` のように指定する。手数制限を無視するTanukiMateでは `--depth` を指定できない。既定は `USI_Hash` 4096 MiB、各局面30秒、ノード上限・手数指定なし。20局面のウォームアップ後に `isready` で表を初期化してから計測する。`--cpu` はLinuxでエンジンを指定CPUに固定する。表示手順の合法性と終局は計測後にcshogiで検査するが、全応手を網羅した独立証明ではない。未解決がある場合、経過時間は全問を解く時間ではない。表示手順の長さは玉方最長を保証しないため、問題の最短手数と同一とは限らない。GPSの最大深さはビルド時のMAX_PLYと局面履歴の空き容量に制限される。

`gps_benchmark_failures.py POSITIONS.sfen OUTPUT_DIR failures.jsonl` は上記の計測結果から未確定・異常終了などと検証に失敗した手順を抽出し、元SFEN・行番号・理由・手順をJSON Lines形式で保存する。元ファイルのSHA-256と件数を集計結果と照合し、出力先は上書きしない。

以下の既存の研究用USIソルバーを選択する試験は、`GPS_DFPN_RESEARCH_OPTIONS` を定義したビルドで行う。通常ビルドの `SolverType` には表示しない。

`gps_history_gps_short_corpus.py CORPUS_BINARY POSITIONS.sfen` は履歴付きGPS再帰の研究版を1手以内で実行し、両玉の合法な根局面について、返された詰み初手と指定手数以内の不詰をcshogiで独立確認する。`--depth 3`、`--depth 5`、`--depth 7` で3・5・7手以内も試せる。`--nodes` は各局面の探索ノード上限を指定する。探索プログラム全体のタイムアウトは既定120秒で、`--timeout` で変更できる（cshogi側の検証時間には適用しない）。未確定は未確定として数える。比較用バイナリは `GPS_ENGINE_INTERFACE_CORPUS=1` でビルドする。各SFENを既知の履歴の始点として扱う。

`--full-line` では詰み手順の一例も復元し、各手の合法性、攻方の王手、最後の詰みを確認する。初手が指定手数以内に全応手を詰ますことも別途検証する。復元にも探索のノード上限を使い、復元できなければ未確定とする。手順の最短性は保証しない。

`gps_history_gps_replay.py CORPUS_BINARY` は平手から118手の履歴を再生し、連続王手の千日手候補がある局面で、別の1手詰めをcshogiで検証する。3種類の記録表の結果と不正な手順の拒否も確認する。比較用プログラムの `historygpsstudy` は、SFENの後にタブとUSI指し手列を指定すると、その手順を履歴として再生する。

`gps_history_gps_fourfold.py CORPUS_BINARY` は人工的に作った11手の循環履歴5件について、7手以内の不詰をcshogiによる独立探索で確認し、試験用の千日手判定の有無を比較する。`GPS_HISTORY_GPS_ADJUDICATE=1` は通常の千日手と攻方の連続王手を不詰として扱う試験設定で、判定できない循環は未確定のままである。

`gps_history_gps_cycle_corpus.py CORPUS_BINARY` は、4手の合法な循環を人工的に反復した13局面について、5手以内の不詰と別の詰み手順を履歴付きcshogi探索で検証する。索引あり・線形走査・従来表の結果を照合し、千日手判定の有無も比較する。各SFEN以前の履歴は不明である。

`gps_history_gps_one_king.py CORPUS_BINARY` は攻方の玉がない局面について、人工的な連続王手の履歴を持つ8局面と別の1手詰めを、python-shogi 1.1.1による独立探索と照合する。連続王手を避ける詰み初手の全応手と手順も確認する。SFEN以前の履歴は不明である。

`MATE_ENGINE_INSTANCE_SMOKE=1` ビルドでは、履歴付きGPS共通インターフェースの詰み手順、履歴検証、上限、停止と探索中の進捗参照も検証する。通常の試験に加え `GPS_TEST_HUGE_ALLOCATION=1` を指定すると、意図的に確保できない巨大な表を要求して割り当て失敗を確認する。アロケーターの設定によっては、巨大割り当てを返却せずプロセスを中止するため、その設定では実行しない。
`--table-mib N --compare-unbounded` は記録表にN MiBの上限を指定した結果・ノード数・初手を、従来の記録表と照合する。指定領域は表の保存領域のみで、履歴や一時データは含まない。
`--table-mib N --compare-linear` は同じ上限の索引付きと線形走査を照合する。索引は保存領域の1/8以下で確保できる場合だけ使う。

`gps_mate_engine_smoke.py ENGINE` はGPSExperimentalのUSI応答、制限、停止、ソルバー切り替えを確認する。通常の `YANEURAOU_MATE_ENGINE` ビルドに対して実行する。

`certificate/gps_paired_variable_depth_check.py GPS_CORPUS_BINARY` は11・19手の証明と反証をcshogiで独立検証し、異なる探索上限や不正な手数も確認する。同じ `certificate/` 内の `gps_verify_certificate_cshogi.py`、`gps_verify_refutation_cshogi.py`、`gps_verify_history_mate.py`、`gps_combine_mate_refutation.py`、`gps_shortest_five_verify.py` はその検証用モジュール。比較用バイナリには `GPS_ENGINE_INTERFACE_CORPUS=1`、`GPS_DFPN_REFUTATION_STUDY`、`GPS_DFPN_LONG_DEPTH_STUDY` を指定する。

`certificate/gps_paired_certificate_corpus.py GPS_CORPUS_BINARY POSITIONS.sfen` は1行1局面のSFENについて詰み・反証の全枝をcshogiで独立検証し、直接出力した平坦な証明とも照合する。各行はSFEN単体、またはSFEN・タブ・USI指し手列を指定できる。さらに `GPS_DFPN_FLAT_CERTIFICATE_STUDY` を付けた比較用バイナリを使う。既定は先頭20局面、各10万ノード、深さ11で、未確定は未確定として数える。
`--verbose` は局面ごとの結果、探索と証明木のノード数、手順と証明木のSHA-256も出力し、設定間の比較に使える。長手数の場合、`--depth`、`--nodes`、`--tree-mib`、`--tree-nodes` で各上限を指定する。
`--progress` は証明と反証の検証中、それぞれ1万節ごとに進捗を標準エラーへ出す。
`--one-king-python-shogi` は検証する根局面で攻方が黒玉を持たない場合に、`python-shogi` の合法手生成を使う。`python-shogi==1.1.1` が別途必要。指定されたSFEN以降の指し手を履歴として扱い、SFEN以前の履歴は扱わない。`data/gps_one_king_short.sfen` は1手・3手の確認用。
`data/gps_one_king_history21.tsv` は片玉23手局面から2手進めた履歴付き21手局面で、同じ検証コマンドに `--depth 21` を指定して使える。
`certificate/gps_paired_budget_history_usi.py ENGINE` は同じ局面で平坦領域版のUSI探索を実行し、`PreferShort` の詰み手順と `OptimalLine` の最短手順が得られるノード数の境界、およびノード上限を確認する。上記の3つの研究マクロを指定したエンジンと `python-shogi==1.1.1` が必要。手順の合法性と詰み上がりを独立確認するが、このテスト単体では最短性の全枝検証は行わない。
`certificate/test_one_king_backend.py` はその短手数局面の根で、離れた位置に玉を補ったcshogi局面との王手集合、打歩詰めの拒否と合法な歩打ち、通常の千日手と攻方の連続王手による4回一致、未対応入力の拒否を確認する。
片玉23手局面の検証例（純Pythonによる反証の全枝検証は時間がかかる）:

```sh
python3 tools/tests/mate/certificate/gps_paired_certificate_corpus.py GPS_CORPUS_BINARY \
  tools/tests/mate/data/gps_twenty_three_one_king.sfen --count 1 --depth 23 \
  --nodes 10000000 --tree-mib 512 --tree-nodes 10000000 --one-king-python-shogi --progress
```
`certificate/gps_compare_shogi_backends.py POSITIONS.sfen` は両玉の合法な入力局面で、python-shogiとcshogiの合法手集合を比較する。各入力の根局面だけの確認であり、片玉局面の合法手生成を直接比較するものではない。
`--kingless-shortcut` を加えると、黒番の各局面から黒玉を除き、片玉検証用の王手生成とpython-shogiの通常の合法手生成を比較する。
`certificate/gps_compare_one_king_checks.py GPS_CORPUS_BINARY POSITIONS.sfen` は入力中の黒番・片玉局面で、やねうら王とpython-shogiの王手集合を比較する。
`--defenses N` を指定すると、それらの王手後の局面を最大N個生成し、玉方の合法な応手集合も比較する。
`certificate/gps_compare_one_king_history.py GPS_CORPUS_BINARY` は片玉での通常の千日手と攻方の連続王手について、履歴の4回一致をやねうら王とpython-shogi側で照合する。
簡易千日手を有効にした比較用バイナリには `--quick` を指定する。2回目の一致では簡易判定のみ引き分け、厳密な履歴判定は未成立であることも確認する。
また、次の王手が連続王手の4回目となる履歴付き局面を、履歴付きの独立全幅探索と3手以内で比較する。同じ盤面を履歴なしとして扱えば、その王手は4回目ではないことも確認する。
証明再利用の `GPS_DFPN_CERTIFICATE_STUDY` を有効にすると、比較用バイナリの `historydfpnpairedauto` は初回の詰み探索と最後の短手数探索それぞれの照会・ヒット・適用回数と、照会・保存時の検証ノード数を標準エラーに出力する。短手数探索を複数回行う場合の合計ではない。

`certificate/gps_iterative_history_usi.py ENGINE` と `certificate/gps_iterative_seventeen_usi.py ENGINE` は履歴付き15手・17手局面で探索結果を独立検証し、履歴と探索制限も確認する。`certificate/gps_nineteen_dfpn_usi.py ENGINE --iterative` は19手局面と制限を確認する。いずれもcshogiと詰将棋エンジンのビルドが必要。

`gps_paired_usi_smoke.py` は、明示的に `GPS_DFPN_REFUTATION_STUDY` を有効にした `YANEURAOU_MATE_ENGINE` のUSI接続を検査する。合法手と短手数の最短性の確認には `cshogi` が必要。

```sh
make -C source -j4 normal COMPILER=g++ TARGET_CPU=AVX2 \
  YANEURAOU_EDITION=YANEURAOU_MATE_ENGINE \
  EXTRA_CPPFLAGS='-DGPS_DFPN_REFUTATION_STUDY' \
  OBJDIR=/tmp/gps-paired-obj TARGET=/tmp/gps-paired-engine
python3 tools/tests/mate/gps_paired_usi_smoke.py /tmp/gps-paired-engine
```

23手の両玉・片玉局面と探索中の進捗・停止も試す場合は、さらに `GPS_DFPN_LONG_DEPTH_STUDY` を指定した別のOBJDIRにビルドし、実行時に `--long` を付ける。片玉局面はcshogiの通常の合法局面として扱えないため、同テストではcshogiによる全手の照合を行わない。`USI_Hash` は探索木のみの上限であり、この試験では証明木や一時領域はその外に残る。

`GPS_DFPN_FLAT_CERTIFICATE_STUDY` も指定したエンジンでは、`--flat` で平坦領域版のUSI経路を試す。この経路の `PreferShort` と `OptimalLine` は、`USI_Hash` を探索木と証明・反証の領域に半分ずつ割り当て、候補深さの検査にも後者を使う試験設定である。履歴、局面、手順などはその上限外。`AnyMate` は証明木を使わず従来の探索を行う。

`gps_paired_compare_corpus.py ENGINE POSITIONS.sfen` は1行1局面のSFENを両方式で解き、最終応答とノード数を照合する。条件は1スレッド、`USI_Hash=128` MiB、10万ノード、11手以内。返った手順はcshogiで合法性と詰み上がりを確認するが、最短性を独立に証明する試験ではない。

`gps_certificate_views_test.cpp` はvectorと制限付き平坦領域の証明木ビューで手順復元・候補深さ・異常入力の判定を照合する。Linux/g++での単独実行例:

```sh
g++ -std=c++17 -O2 -DYANEURAOU_MATE_ENGINE -ffunction-sections -fdata-sections \
  -I source tools/tests/mate/gps_certificate_views_test.cpp source/memory.cpp \
  -Wl,--gc-sections -o /tmp/gps-certificate-views-test
/tmp/gps-certificate-views-test
```

`gps_paired_flat_views.py` は、比較用エンジンを `GPS_ENGINE_INTERFACE_CORPUS=1`、`GPS_DFPN_REFUTATION_STUDY`、`GPS_DFPN_LONG_DEPTH_STUDY` でビルドし、その実行ファイルを引数に渡す。1・11・19手の実局面で、詰み証明・反証の検証結果、ノード数、最善手順を両形式で照合し、停止、ノード上限、不正な子番号も確認する。平坦領域への移し替えはテスト用であり、実探索中の証明木のバイト上限を実現するものではない。

さらに `GPS_DFPN_FLAT_CERTIFICATE_STUDY` を付けてビルドし、実行時に `--direct` を指定すると、探索木から制限付き領域へ直接出力した詰み証明・反証を従来のvector形式と照合し、そのまま検証する。メモリ不足・節数上限と、出力の解放も確認する。反証検証で訪問済み記録を外部領域に置く場合について、必要量ちょうど・1バイト不足・不正入力・停止を試す。`--long` を併用すると23手の両玉・片玉局面も対象になる。この直接出力は実験用であり、通常の探索経路にはまだ適用していない。履歴など、訪問済み記録以外の検証作業領域は別管理である。

同じ試験では `HistoryDfpnPairedFlatSearch` で探索から検証まで平坦領域を使った結果も、従来の段階的探索と照合する。探索中の進捗が単調でノード上限を超えず、終了後の値が合計と一致することも別スレッドから確認する。証明木、候補深さ検査、反証の訪問済み記録は共通の領域を使うが、探索木・履歴・手順等はその外にある。1手局面では証明用メモリ不足、探索ノード上限、停止も試す。

```sh
make -C source -j4 normal COMPILER=g++ TARGET_CPU=AVX2 \
  YANEURAOU_EDITION=YANEURAOU_MATE_ENGINE GPS_ENGINE_INTERFACE_CORPUS=1 \
  EXTRA_CPPFLAGS='-DGPS_DFPN_REFUTATION_STUDY -DGPS_DFPN_LONG_DEPTH_STUDY' \
  OBJDIR=/tmp/gps-paired-corpus-obj TARGET=/tmp/gps-paired-corpus
python3 tools/tests/mate/gps_paired_flat_views.py /tmp/gps-paired-corpus
```

`gps_parallel_usi.py MATE_ENGINE` は研究版の履歴付きGPSの1・2・4・8スレッドで詰み手順、総ノード上限、停止・再開を確認する。

### OpenShogiLib 本家の比較

`gps_osl_check_drops.cpp` は外部のOpenShogiLibを直接呼び、１行１局面のSFENを標準入力から受け取って、本家の駒打ち王手を生成順で出力する。本家のcoreライブラリと同じ設定でリンクする。王手回避中または敵玉がない局面は未対応とする。標準出力はゼロ始まりの局面番号・対応可否・USI形式の駒打ち列・打歩詰め候補フラグのTSVである。

やねうら王側の `GPS_ENGINE_INTERFACE_CORPUS=1` ビルドを `direct-check-drops` モードで同じSFENに実行し、それぞれの標準出力をファイルに保存する。`python3 tools/tests/mate/gps_compare_check_drops.py OSL_TSV YANEURAOU_TSV` は、対応可否、指し手列の順序とフラグを比較する。対象外は除外し、不一致または比較対象がない場合は失敗する。本家とやねうら王は順番に起動すること。

`gps_osl_check_moves.cpp` は、本家の `Dfpn::generateCheck` を呼び、区間整列後の全王手を出力する。OpenShogiLibのstd・coreのライブラリと同じ設定でリンクし、同様にSFENを標準入力へ渡す。`gps_compare_check_moves.py OSL_TSV YANEURAOU_TSV` は、本家の出力とやねうら王の `generated-segment` 出力について、対応局面の王手列と局面復元を照合する。この比較では打歩詰め候補フラグは照合しない。王手回避中と敵玉なしは本家側を対象外とする。

`gps_osl_check_drops.cpp` に `--all` を渡すと、区間整列前の盤上駒を含む王手列を出力する。研究用利き表を有効にした局面集ツールの `direct-front-checks` は、玉の直前へ盤上駒を動かす王手の試験的な直接生成結果を出す。`gps_compare_front_checks.py SFENS OSL_TSV YANEURAOU_TSV` は、試験側が対応する局面について本家の該当部分列と比較する。`python-shogi` が必要。開き王手など、試験側の対象外は除外する。

同じ局面集ツールの `direct-adjacent-checks` は、玉の周囲８方向への試験的な盤上王手を方向ごとに出力する。`gps_compare_adjacent_checks.py SFENS OSL_TSV YANEURAOU_TSV` で本家の `--all` 出力と各方向の列を照合する。対応可否は方向ごとに扱う。

`direct-knight-checks` は左右の桂の盤上王手を出力する。`gps_compare_adjacent_checks.py` に同じ３ファイルと `--knight` を渡して本家の部分列と比較する。桂打ちとの合成は含まない。

`direct-complete-checks` は遠方駒・開き王手のない局面を対象に、これらの段階と駒打ちを合成した全王手列を出力する。出力は `gps_osl_check_moves.cpp` と同じ列形式で、`gps_compare_check_drops.py OSL_TSV YANEURAOU_TSV --subset` で列・順序・打歩詰め候補フラグを比較できる。試作側が未対応と返す局面は除外し、本家が未対応なのに試作側が対応と返す場合は失敗とする。試作は既定では探索に未接続。

`direct-canonical-checks` は、同じ試作の王手集合から置換表の子番号に使う通常生成順を復元する。局面集ツールの `checks` 出力と `gps_compare_check_moves.py CHECKS_TSV DIRECT_TSV --canonical` で比較できる。探索接続は `GPS_DIRECT_CHECKS_STUDY` を指定した研究用ビルドのみで、`GPS_DFPN_RESEARCH_OPTIONS` と `GPS_PACKED_EFFECT_STUDY` が必要。さらに `GPS_DIRECT_CHECKS_VERIFY` を指定すると、実探索中に適用した局面で通常生成と本家順の双方を照合するため、性能計測には使わない。

さらに `GPS_DIRECT_BISHOP_STUDY` を付けると、攻方が盤上に角・馬を持つ場合の遠方王手を試す。飛・龍・香と開き王手は引き続き対象外。比較用の局面集ツールにも同じ定義を付ける。

併せて `GPS_DIRECT_BISHOP_RAY_STUDY` を指定すると、角・馬の移動先候補を玉から見た斜めの利きとの共通部分に絞る。移動元を除いた占有盤で玉からの利きを求める。生成列と速度への影響は同じ局面集・探索条件で確認する。

さらに `GPS_DIRECT_BISHOP_NATIVE_ORDER_STUDY` を指定すると、角・馬の遠方王手だけを駒番号・移動先・成不成の順に並べ、全王手の分類と並べ替えを省く。開き王手など未対応の範囲では使用しない。探索時は `GPS_DIRECT_CHECKS_VERIFY` で既存の王手列と照合できる。

`GPS_DIRECT_ROOK_STUDY` は `GPS_DIRECT_BISHOP_STUDY` と `GPS_DIRECT_BISHOP_NATIVE_ORDER_STUDY` を併用し、飛・龍の遠方王手も試す。玉からの縦横の利きで候補を絞り、本家の生成段階に挿入して順序付ける。攻方の香と開き王手は引き続き対象外。

併せて `GPS_DIRECT_ROOK_NATIVE_ORDER_STUDY` を指定すると、飛・龍の直接王手に限定して駒番号と縦横の生成順を比較し、開き王手などを含む汎用の順序キーの再計算を省く。検証用の `GPS_DIRECT_CHECKS_VERIFY` と本家との局面集比較で手順を照合できる。

`GPS_DIRECT_LANCE_OFFFILE_STUDY` は `GPS_DIRECT_ROOK_STUDY` と併用し、攻方の香が敵玉と別の筋にある局面でも直接王手生成を試す。敵玉と同じ筋の香や開き王手がある局面は従来生成に戻す。

`GPS_DIRECT_LONG_FAST_VALIDATE_STUDY` は飛・龍と角・馬の遠方王手について、移動可能升と玉からの利きの共通部分から生成したことを前提に、重複する疑似合法・王手・段階の検査を省く。自玉へのピンの合法性検査は行う。`GPS_DIRECT_ROOK_STUDY` と `GPS_DIRECT_BISHOP_RAY_STUDY` を要し、検証時は `GPS_DIRECT_CHECKS_VERIFY` と局面集で既存生成との一致を確認する。

`GPS_SEGMENT_KEY_CACHE_STUDY` は本家型の区間整列で、各手の比較キーを一度ずつ計算して保持する試作。64手を超える区間は従来の比較を使う。`oslsort` の出力を従来版と比較し、探索中も生成順とノード数を照合する。

`GPS_OSL_256_SHARDS_STUDY` と `GPS_DFPN_RESEARCH_OPTIONS` を併用すると、共有局面表の並列時の区画数を本家の非TBB版と同じ256で試せる。通常は8192区画、単独使用時はどちらも１区画。並列探索ではノード数が変動するため、時間とノード数、返答手順を併せて確認する。

`gps_direct_check_coverage.cpp [hash_mib]` は同じ検証用の定義を付けた詰将棋エンジンのオブジェクトに、mainを置き換えてリンクする。標準入力は `ラベル<TAB>SFEN` の1行1局面で、1スレッド、既定ハッシュ4096 MiB、ノード・時間制限なしで順番に解く。出力は局面ごとの探索ノード、直接生成の試行・適用回数、対象外となった最初の理由、遠方駒の種類、および最初の詰み手である。遠方駒の種類別回数は重複する。`only_*_no_open` はその種類だけを持ち開き王手がない回数で、対応拡張時の対象数の上限であり、実際に対応できることを保証しない。検証と計数の負荷があるため速度測定には使わない。メモリ使用量を監視し、他の詰将棋エンジンと同時に実行しないこと。

`gps_osl_corpus_benchmark.cpp` は、外部の OpenShogiLib を直接呼ぶ比較用プログラムです。第1引数はスレッド数、第2引数は1行1局面のSFENファイル、第3引数は問題数です。1スレッドでは `Dfpn`、複数では本家の `DfpnParallel` を使います。本家ライブラリを `OSL_SMP` 有効でビルドしてから、同じ設定でこのプログラムをリンクしてください。計測には局面の読み込み・表の生成・詰み手順の復元と出力を含み、手順の独立検証は含みません。局面表は問題ごとに破棄し、上限を設定しない動的な表を使用します。これは `USI_Hash` のバイト上限とは異なります。探索ノード上限は各ワーカー1000万、最大深さは128です。本家 `DfpnParallel` は問題ごとに探索スレッドを生成・joinします。

標準出力は問題番号とUSI形式の手順のTSVです。未解決と例外、および集計は標準エラーに出ます。対象外の局面も含むため、得られた手順は別途合法性を検査してください。

`gps_speed_compare.py` は、着手回数を計数した本家OSLドライバーと研究用詰将棋エンジンを、同じ局面で１プロセスずつ交互に実行する。Linuxの `/proc` とpython-shogiが必要。既定では１スレッド・やねうら王のHash 4096 MiB、各エンジンのRSS上限900,000 KiBで、探索時間の上限は設けない。RSSを超えたプロセスは停止・回収し、失敗もJSONLに保存する。各問題でプロセスと置換表を作り直し、局面ごとに実行順を反転する。出力ファイルは既存のものを上書きしない。

```sh
python3 tools/tests/mate/gps_speed_compare.py --yane YANE_ENGINE --osl OSL_DRIVER \
  --cases CASES_TSV --output RESULTS_JSONL --hash-mib 4096 --rss-kib 900000
```

入力は `ラベル<TAB>SFEN` の１行１局面。返答一筋の合法性・王手・反復なし・詰み上がりを確認するが、全応手の詰み証明ではない。やねうら王詰将棋版は `GPS_MOVE_COUNT_STUDY` を指定し、`GPSdfpn` を使う。OSLドライバーは本家 `3528a3f32230b4595ce9c383d3e19a8d3c662377` に `git apply --unidiff-zero` で `gps_osl_movecount.patch` を適用して `OSL_SMP` 付きで再ビルドし、`gps_osl_movecount_driver.cpp` を同じライブラリにリンクする。パッチは本家の２つの着手経路で既存の着手回数計数に相当するカウントを行う。ドライバーの制限・計時範囲は上記の `gps_osl_corpus_benchmark.cpp` と同じで、やねうら王の計時範囲・表上限とは異なる。

`gps_nanoha_benchmark.py ENGINE INPUT_DIR OUTPUT_DIR --hash-mib 4096` は、なのは詰め付属のMAL局面を読み、1・4スレッドの順序を局面ごとに交互に変えて計測する。エンジンは同時に1プロセスだけ実行する。各局面の時間上限は既定60秒で、`--timeout-ms` で変更できる。`--solver` は既定の `GPSdfpn` または研究版の `GPSHistoryExperimental` を指定でき、候補と初期化応答の両方を確認する。両者は探索・手順検証の条件やノード数の意味が異なる。`python-shogi` が必要。出力先は未作成のディレクトリを指定し、入力局面、付属の初手、条件、各応答と経過時間を保存する。表示手順は合法性と終局のみ検査し、全応手の詰み証明ではない。付属資料が不詰とする局面も含む。

`gps_long_depth_usi.py ENGINE [THREADS]` は研究版で履歴付き片玉局面を21手まで探索し、返された手順の合法性と詰み終端を確認する。全応手に対する独立証明ではない。

`gps_nanoha_report.py OUTPUT_DIR [RETRY_DIR ...] --output results.md` は計測結果を問題ごとに作表する。同じ問題・スレッド数の結果が後のディレクトリにあれば再計測を採用し、返答手順を再検査する。

`gps_osl_timed.cpp` は本家 OpenShogiLib の `DfpnParallel` を1局面だけ実行するドライバー。`OSL_SMP` 付きの本家ライブラリと同じ設定でリンクする。`gps_osl_timed_runner.py DRIVER CASES_JSON OUTPUT_DIR --include muso011 zuko017` は各局面を別プロセスで起動し、既定で16スレッド・900秒・プロセスRSS 4096 MiB上限を監視する。深さ上限1600、ノード上限は `size_t` の最大値。本家のメモリ使用率判定にも4096 MiBを指定する。RSS上限は表だけでなくプロセス全体に適用されるため、やねうら王の `USI_Hash` と同一ではない。終了時刻・ノード数・全応答と異常終了の記録を残し、返された手順の合法性と終局をpython-shogiで確認する。

### １手詰めの網羅版と速度比較

`mate_1ply_benchmark.cpp` は既存の高速版と `Mate::mate_1ply_complete` を比較する。入力は１行１局面のSFEN。`fast` / `complete` は各局面の設定時間を除き、同じ局面で指定回数ずつ呼んだ時間を集計する。高速版が呼べない王手中・攻方の玉なしの局面は、両モードとも計測から除外する。`verify` はそれらも含めて網羅版と全合法手による結果を照合し、高速版の対象局面では検出漏れも数える。`dump` は網羅版の返す手を局面ごとに出力する。

例はLinux・GCC・AVX2でのビルド。オブジェクトの混在を避けるため、未使用の `OBJDIR` を指定する。

```bash
make -C source -j4 normal COMPILER=g++ TARGET_CPU=AVX2 \
  YANEURAOU_EDITION=YANEURAOU_MATE_ENGINE \
  OBJDIR=/tmp/mate1-objects TARGET=/tmp/mate1-engine
mapfile -t mate_objects < <(rg --files --no-ignore /tmp/mate1-objects -g '*.o' | rg -v '/main\.o$')
g++ -std=c++17 -O3 -ffast-math -flto -DNDEBUG -D_LINUX -DUNICODE -DNO_EXCEPTIONS \
  -DUSE_AVX2 -DUSE_BMI2 -mbmi -mbmi2 -mavx2 -march=corei7-avx \
  -DYANEURAOU_MATE_ENGINE tools/tests/mate/mate_1ply_benchmark.cpp \
  "${mate_objects[@]}" -pthread -o /tmp/mate1-benchmark
/tmp/mate1-benchmark positions.sfen verify 1
/tmp/mate1-benchmark positions.sfen fast 1000
/tmp/mate1-benchmark positions.sfen complete 1000
python3 tools/tests/mate/mate_1ply_verify.py /tmp/mate1-benchmark positions.sfen
```

最後のPythonスクリプトはcshogiを使い、両玉の入力局面について全合法手を独立生成して網羅版の検出結果を確認する。入力SFENより前の履歴は扱わない。時間を比較する際は準備運転を捨て、順序を入れ替えて複数回測定する。繰り返し同一局面を呼ぶためキャッシュが温まり、実際の探索全体の速度を直接表すものではない。
