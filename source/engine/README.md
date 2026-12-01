# エンジンとスレッドの構成

`IEngine` は USI 側から使うインターフェース、`Engine` は局面・オプションなどの共通実装です。通常探索は `YaneuraOuEngine`、ふかうら王は `dlshogi::FukauraOuEngine` が実装します。従来の `Search::YaneuraOuEngine` も同じ型の別名として使えます。各エンジンが自分の探索に必要な状態とスレッドプールを所有します。

共通 `Engine` の局面・オプション・局面履歴などの状態は派生クラス向けの `protected` です。外部からは `get_position()`、`get_options()`、`position_history_as_usi()` などの公開メソッドを使ってください。独自の派生エンジンは従来どおり内部状態を参照できます。

通常探索の `ThreadPool` と `Search::Worker` は `thread.h` と `search.h` にあり、Stockfish の通常探索に対応します。ふかうら王、詰将棋エンジン、ユーザーエンジンは `extra/generic_thread.h` の `Generic::ThreadPool` と `extra/generic_worker.h` の `Generic::Worker` を使います。両プールは別の型です。

汎用プールの NUMA 配置補助関数を使うコードは `extra/generic_numa.h` を直接 include してください。ふかうら王の公開ヘッダーは、この補助関数を間接的には読み込みません。
ふかうら王の Worker の宣言と実装は `dlshogi-engine/FukauraOuWorker.h` / `.cpp` にあります。Worker を直接扱うコードは同ヘッダーを include してください。Engine 本体だけを使う場合は不要です。独自のビルド設定でふかうら王を組み込む場合は `.cpp` も対象に追加してください。
Worker を直接生成する場合は、探索本体・スレッドプール・更新通知・開始局面・手順への参照を `FukauraWorkerSharedState` にまとめて渡します。構造体自体は生成時だけ使い、参照先は Worker より長く生存させてください。通常のエンジン利用では Engine が生成します。
ふかうら王では GPU ごとの設定から探索・監視スレッド数を決め、Engine が所有する汎用プールに Worker を生成します。探索本体は具体的な Worker の生成処理を持ちません。
ふかうら王のスレッドプールは Engine が管理します。従来 `threads` を直接参照していたコードは `get_generic_threads()` を使ってください。NUMA 配置の内部状態やスレッド再生成は Engine が管理し、設定の変更は `isready()` で反映します。
ふかうら王の汎用プールの `nodes_searched()` は、その探索で完了または継続中のプレイアウトとして数えられた回数を返します。通常探索の `nodes_searched()` とは計数対象が異なります。初回探索前は 0 で、次の `go` の準備中に再び 0 から数え始めます。
旧 `dlshogi_min.h` の探索結果取得関数は実装されていなかったため、ヘッダーと無効化された旧実装を削除しました。プレイアウト数は上記のプールから取得できます。
`DlshogiSearcher` は Engine 本体を参照せず、スレッドプール・オプション・通知先・局面履歴・定跡・探索オプションへの参照を `DlshogiSharedState` にまとめて受け取ります。構造体自体は生成時にだけ使い、参照先は探索本体より長く生存させてください。`DlshogiSearcher` を直接生成する場合は、オプションの登録に `SearchOptions::add_options()` と `TimeManagement::add_options(options, 400)` を使い、`InitGPU()` の前に対応する Worker とスレッドを用意してください。通常の利用では Engine がこの順序を管理します。
ふかうら王の探索条件と進捗を保持する `SearchLimits` は `dlshogi-engine/SearchLimits.h` にあります。探索情報の出力処理は、この型を参照するために探索本体のヘッダーを必要としません。

通常探索の評価関数、置換表、共有履歴、定跡、探索オプション、スレッドプールは `YaneuraOuEngine` 内部で管理します。従来 `threads` を直接参照していたコードは `get_threads()` を使ってください。NNUE/SFNN の NUMA 複製は `get_network_storage()` から参照できます。

`get_network()` は NNUE/SFNN の読み込み前には `nullptr` を返し、読み込み後は現在のネットワークを返します。`EvalDir` を変更した場合、次の `isready` で再読み込みするまでは変更前のネットワークを返します。

`flip` は盤面を反転して履歴を作り直すため、反転後の局面を新しい開始局面として扱います。ふかうら王の探索木と確率的 ponder も反転前の手順を使いません。

ふかうら王の探索木には保留中の挙動があります。初回の `NodeTree::ResetToPosition()` は開始局面を保存しないため、次回も同じ開始局面を渡すと木が作り直され、初回の探索結果が再利用されません。修正するとふかうら王の探索挙動が変わるため、構造整理とは分けて検討します。

通常探索では、`Search::SharedState` が Worker の生成時に必要な共有データへの参照をまとめます。Worker はエンジン全体を保持せず、そのエンジンの定跡、reductions 表などを参照します。これらはエンジンごとに独立しており、参照元より先に Worker を破棄します。`SharedState` 自体は Worker の生成時に使う一時的な受け渡し用で、Worker が参照を保持する対象ではありません。

やねうら王固有の探索オプションはエンジンが所有し、各 Worker が直接参照します。通知先の `Search::UpdateContext` はエンジン共通の型です。通常探索の `SearchManager` は Stockfish と同様にメイン Worker が所有し、スレッド再生成時に作り直します。`ThreadPool::main_manager()` の戻り値を再生成後まで保持してはいけません。

## Stockfish との対応

Stockfish の `Engine` に相当する通常探索の宣言は [yaneuraou-engine/yaneuraou-engine.h](yaneuraou-engine/yaneuraou-engine.h)、`search.cpp` に相当する探索処理は `engine/yaneuraou-engine/yaneuraou-search.cpp` にあります。旧ヘッダー名 `yaneuraou-search.h` でも同じ宣言を使えます。`IEngine` と共通の `Engine` は、通常探索とふかうら王などを同じプロセスで扱うために設けています。

通常探索 Engine の生成・オプション登録・`isready()`・探索開始・ponder・スレッド再生成・置換表操作・評価の実装は `yaneuraou-engine/yaneuraou-engine.cpp` にあります。教師データ処理の `qsearch_psv` は `yaneuraou-engine/qsearch_psv.cpp` に分けています。SPSA が生成する探索パラメーターの宣言・登録と reductions 表の初期化は、調整対象と同じ `yaneuraou-search.cpp` にあります。

`qsearch_psv` は初期化済みの Worker と評価関数を使います。実行前に `isready` が必要で、未初期化の場合は処理せず案内を返します。

通常探索が Worker 間で共有する `SearchOptions` は `../search.h` に定義し、その初期化とオプション登録は `yaneuraou-search.cpp` にあります。Engine が実体を所有し、探索処理は通常探索 Engine のヘッダーに依存せず、Worker に渡された共有状態を使います。

SPSA 生成版の `TUNE` 値と NNUE/SFNN の `FV_SCALE` はプロセス共通です。同一プロセス内の複数エンジンで SPSA は行いません。`TUNE` 値は Engine を作り直しても登録時の値には戻らず、新しいオプションには現在の値が使われます。`FV_SCALE` は新しい Engine のオプション初期値に揃えます。
SPSA の reductions 係数を変更した場合、共有 reductions 表には次の `isready()` または `resize_threads()` で反映されます。`setoption` だけでは表を再構築しません。

Stockfish では `Engine` が局面・オプションと通常探索のリソースをまとめて所有します。やねうら王では、局面・オプション・更新通知・NUMA 設定を共通の `Engine` が所有し、ネットワーク・置換表・通常探索のスレッドプール・共有履歴・定跡を `YaneuraOuEngine` が所有します。これにより、ふかうら王などは共通基盤を使いながら独自の探索リソースを持てます。

通常探索の `set_tt_size()` と `resize_threads()` は、直接呼び出した場合も置換表を初期化します。同じサイズの再指定でも内容は消去されます。`isready()` では従来どおりネットワークの NUMA 複製後に一度だけ置換表を初期化し、派生クラスが `resize_threads()` を override した場合も初期化を行います。
NNUE/SFNN の読み込み前に `resize_threads()` を直接呼ぶと、Worker の生成を保留して通知します。設定は次の `isready()` で反映します。

定跡データは各 `MemoryBook` が所有します。Apery 形式の `book.bin` も別々に読み込むため、一方のエンジンで定跡を切り替えても、もう一方の定跡には影響しません。検索に使う固定ハッシュ表はプロセス内で一度だけ初期化します。

初期化のタイミングにも違いがあります。やねうら王の通常探索では、`isready()` が評価関数の読み込み、スレッドの再生成、置換表の初期化、定跡の読み込みを行います。共通 `Engine` の `search_clear()` は探索終了を待ってから `isready()` を呼びます。Stockfish の `search_clear()` と同じ処理ではないため、上流から移植するときは呼び出し元も含めて確認してください。また、将棋版の `verify_network()` は空実装であり、評価関数の読み込みは通常探索の `isready()` で行います。

通常探索では、SFNN とクラシック評価関数の `isready()` は局面を平手に戻します。USI 側は確率的 ponder の開始時に Engine の開始局面と手順を取得するため、`isready()` やベンチ、埋め込み利用による局面変更も反映されます。局面を保持するエンジンでは、それまでの手順を引き続き使います。`IEngine` を直接実装する場合も `position_history_as_usi()` を実装すれば、同じ仕組みを使えます。

USI の `isready` は、Engine の初期化前に実行ファイルのディレクトリの `engine_options.txt` と `EvalDir` 内の `eval_options.txt` を順に読みます。`read_option_files()` は探索の終了を待ってから設定を反映します。`IEngine::isready()` を直接呼ぶ場合も、必要に応じて先に `read_option_files()` を呼んでください。`test eval_accuracy` と `makebook` も同じ順序で設定を反映します。

`test eval_accuracy` は検証後に実行前の局面と千日手判定に必要な履歴、確率的 ponder が使う開始局面と手順を戻します。初期化前に実行した場合は、初期化時の平手局面に戻します。
詰将棋エンジンの `test matebench2` も、計測前の局面と手順を戻します。

ふかうら王も `NumaPolicy` の変更を次の `isready()` まで保留し、その時点で NUMA 設定と UCT スレッドの配置を一緒に更新します。それまでは従来の設定とスレッド配置が使われます。
`UCT_Threads` が 0、または全 GPU が無効で探索スレッドを用意できない場合は、その状態を通知して `readyok` を返します。この間はモデルを読み込みません。`UCT_Threads` が 0 の場合と、`Disabled_GPU` で `Max_GPU` までの全候補を無効にした場合は GPU の検出もしません。`go` は `bestmove resign` を返します。`infinite` では `stop`、ponder では `stop` または `ponderhit` を待ってから返します。設定を修正して `isready` を再送すれば探索を再開できます。
指定したモデルファイルが見つからない場合も、ふかうら王だけを探索不能にして同様に復旧できます。推論バックエンド内部の読み込み失敗については、バックエンドごとに処理が異なります。

NNUE/SFNN の読み込み済み重みは、`EvalDir` が変わらなければ次の `isready` でも再利用します。同じディレクトリの `nn.bin` や `progress.bin` を書き換えただけでは再読み込みされないため、別ディレクトリを `EvalDir` に指定してから `isready` を送るか、エンジンを再起動してください。Wasm の `EvalFile` 指定は、同名ファイルの差し替えにも対応するため再読み込みを要求します。

通常探索の `eval` コマンドは、`isready` 後の現在局面について、手番側から見た最終評価値を cp と内部値で表示します。評価項目の内訳は表示しません。王手中の局面と片玉局面は評価せず、その理由を表示します。

`e` コマンドと `evaluate()` は内部値を返します。`isready` 前や片玉局面では評価できないため、`e` は `eval = none`、`evaluate()` は `VALUE_NONE` を返します。

通常探索のスレッドは、Stockfish と同様に `Search::Worker` を直接生成します。汎用プールは別のエンジンのための基盤であり、通常探索の Worker の基底クラスや生成用ファクトリーは介しません。Wasm ではブラウザのメインスレッドが待機できないため、Worker の生成に専用の経路があります。

通常探索の `thread.cpp` では、`Thread::idle_loop()` のジョブ待機、`ThreadPool::set()` の NUMA 配置・Worker 生成、補助スレッドの開始・待機は Stockfish に対応します。`start_thinking()` は将棋の合法手生成と `GenerateAllLegalMoves` を使い、各 Worker に千日手の判定に必要な履歴も含めて局面をコピーします。また `get_best_thread()` は、確定スコアの勝敗がスレッド間で食い違った場合、現在の候補を維持します。`clear()` は Stockfish の `originalTimeAdjust` に代えて、確率的 ponder 用の `lastGamePly` を初期化します。これらは将棋版の動作を保つための差分です。

Stockfish は `Worker` のコンストラクターで `clear()` を呼び、`ThreadPool::set()` の末尾でも各 Worker を初期化します。やねうら王ではコンストラクターでの初期化を省き、`ThreadPool::set()` から各スレッド上で `clear()` を実行します。移植時は、この初期化回数の違いにも注意してください。

通常探索の `pre_start_searching()` は、各 Worker のスレッド上でルート局面のコピー後に実行します。メイン Worker は時間管理と入玉宣言の準備もここで行い、全 Worker の準備完了を待ってから探索を開始します。時間管理を先に初期化することで、直後の `ponderhit` 時刻が探索開始時に上書きされないようにしています。

`Search::Worker` のメンバー宣言順は Stockfish と完全には一致していません。順序を揃える試作ではノード数は一致しましたが、測定の変動が大きく、性能差を判断できなかったため採用していません。順序を変える際は、現役の SFNN 構成で性能を確認してください。

## 自作エンジン

動作する雛形は [user-engine/user-search.cpp](user-engine/user-search.cpp) にあります。`Engine` を継承する場合、少なくとも `resize_threads()` と `go()` の実装が必要です。探索を非同期で行う場合は、`stop()` と `wait_for_search_finished()` も実装します。共通 `Engine` の既定実装はどちらも何もしません。

自作エンジンで評価関数の型や定数を直接使う場合は `evaluate.h`、通常探索の履歴テーブルを使う場合は `history.h` を明示的に include してください。共通の `search.h` は、通常探索を含まないビルドではこれらを間接的に include しません。

従来の `Engine::usi_ponder` と `Engine::stochastic_ponder` は廃止しました。自作エンジンで設定値が必要な場合は、それぞれ `get_options()["USI_Ponder"]` と `get_options()["Stochastic_Ponder"]` を参照してください。

汎用プールを使う場合の流れは次のとおりです。

1. エンジン自身が `Generic::ThreadPool` をメンバーに持ち、`resize_threads()` でスレッドを確保して `set_workers()` に Worker の生成関数を渡します。NUMA 配置を利用する場合は `extra/generic_numa.h` の `resize_with_numa()` を使えます。
2. `go()` では前の探索を待ち、各 Worker のスレッド上で局面や探索条件を準備してから `start_thinking()` を呼びます。プールは全 Worker の `pre_start_searching()` の完了を待ち、メイン Worker の `start_searching()` を非同期に開始します。
3. 補助 Worker を使う場合は、メイン Worker が `start_searching()` で補助 Worker を起動し、`wait_for_helpers()` で終了を待ちます。停止可能な探索では各 Worker がプールの `stop` を監視します。
4. `stop()` は停止を通知し、`wait_for_search_finished()` は探索の終了を待ちます。Worker が参照するエンジンのメンバーより先に Worker を破棄してください。デストラクタで `shutdown()` を呼ぶと、停止・待機後に Worker とスレッドを破棄し、停止状態を保てます。

ponder に対応する場合は、`go()` で `limits.ponderMode` を探索前に反映し、`set_ponderhit()` で探索中の状態を更新します。制御側と Worker の両方から参照する状態は同期が必要です。ユーザーエンジンの雛形では `std::atomic_bool` を使っています。

メイン Worker の探索開始時に `updateContext.onStart()` を呼び、探索結果は `updateContext.onBestmove(bestmove, ponder)` に通知します。USI 側が出力を担当し、確率的 ponder の切り替え時には途中の `bestmove` を抑制します。ponder 手がない場合は空文字列を渡します。

`resize()`、`shutdown()`、`set_workers()`、`run_on_thread()`、`wait_on_thread()` は制御側から呼びます。Worker は担当スレッド上で生成され、探索終了後に制御側のスレッドで破棄されます。`shutdown()` 後に再利用する場合は、`resize()` でスレッドを作り、`set_workers()` で Worker を用意してください。`start_thinking()` はスレッドと Worker が１個以上ある状態で呼びます。探索中に `nodes_searched()` を使う Worker は、並行して読み取れるカウンターを返す必要があります。

自作エンジンで `deferResourceOptions` を有効にする場合、`isready()` などの初期化時に探索終了を待ってから `apply_pending_numa_config()` を呼び、スレッドを再生成します。戻り値は保留中の NUMA 設定を反映したかどうかを示します。

エンジンにプールへのアクセスを公開する場合は `get_generic_threads()` を override します。通常探索用の `get_threads()` ともに、使用しないプールの既定値は `nullptr` です。

## 生成と同時利用

通常の起動では、ビルド対象のエンジンが実装する `make_engine()` でインスタンスを生成し、`USIEngine` のコンストラクタに渡します。Engine は USIEngine より長く生存させ、複数のエンジンにはそれぞれ USIEngine を用意します。独自エンジンではユーザーエンジンの例と同様に `make_engine()` を定義します。

`USIEngine` を介さず `Engine` を直接利用する場合は、`add_options()` と `isready()` で初期化します。探索の通知先は既定では何もせず、必要なものだけ `set_on_bestmove()` などで登録できます。通知先の変更は探索が終了してから行ってください。

確率的 ponder の `ponderhit` 処理は、`set_bestmove_suppressed()` で停止する探索の `bestmove` を一時的に抑制します。共通 `Engine` は通知先を書き換えず、エンジンごとの状態で抑制します。`IEngine` を直接実装する場合、互換用の既定処理は通知先を入れ替えるため、非同期探索では同期できる方法で同メソッドを override してください。

従来の `USIEngine usi; usi.set_engine(engine);` は `USIEngine usi(engine);` に変更してください。USIEngine の生成後に接続先の Engine は変更できません。

Linux の `DUAL_ENGINE=1` ビルドでは、固定した SFNN の通常探索と CPU 版ふかうら王を同じプロセスに組み込めます。両方を実際に生成して操作する例は [../testcmd/dual_engine_smoke.cpp](../testcmd/dual_engine_smoke.cpp)、ビルド方法は [../../tools/build/README.md](../../tools/build/README.md#実験用の両エンジン同時ビルド) を参照してください。通常の USI エントリーポイントは一つのエンジンを操作します。

この構成は、通常探索とふかうら王を各一つ動かす場合を対象としています。ふかうら王の入力特徴量の設定はプロセス共通で、`ENABLE_NN_CACHE` 有効時の推論結果キャッシュもプロセス共通です。複数のふかうら王を異なるモデルや設定で同時に動かすことはできません。推論結果キャッシュはふかうら王の `isready` に伴うモデル初期化時に消去されます。

`go rtime` の思考時間を決める乱数は、各エンジンの時間管理が個別に保持します。通常探索とふかうら王が同時に探索を開始しても、互いの乱数状態を更新しません。

同時ビルドでも、`NetworkDelay` と `NetworkDelay2` の既定値は通常探索が 120 / 1120 ms、ふかうら王が 400 / 1400 ms です。各エンジンのオプションで個別に変更できます。

Wasm の汎用プール利用エンジンは、ブラウザのメインスレッドで待機しないよう USI コマンドを専用スレッドで処理します。ふかうら王の Wasm テストはダミー推論を使用しており、実際の Wasm 向け推論バックエンドは含まれていません。
