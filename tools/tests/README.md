# テスト

エンジン外から実行する、継続的に保守するテストを置く。使い捨ての調査スクリプトや、コンパイル結果・モデルなどの生成物はここに置かない。エンジン内の `unittest` コマンドのテストは `source/testcmd/` にある。

リポジトリのルートからPythonの単体テストを実行する。

```sh
python3 -m unittest discover -s tools/tests -p 'test_*.py'
```

| フォルダ・テスト | 対象 |
|---|---|
| `build/test_makefile.py`、`build/test_pgo.py` | ビルド・PGOの補助 |
| `build/test_stockfish_conditionals.py` | Stockfishとの条件分岐 |
| `engine/test_generic_thread.py`、`engine/generic_thread_test.cpp` | 汎用スレッドプール |
| `engine/test_movepick_sort.py`、`engine/movepick_sort_test.cpp` | 指し手の部分ソートと駒情報の保持 |
| `engine/test_mate_hash_lifecycle.py`、`engine/mate_hash_lifecycle_test.cpp` | 詰将棋ハッシュのライフサイクル |
| `engine/test_tt_ownership.py`、`engine/tt_ownership_test.cpp` | 置換表の所有関係とビルド |
| `mate/` | 詰将棋探索・証明の検証。詳細は `mate/README.md` |
| `nnue/test_cyf_arch.py` | CYFアーキテクチャ名の解析 |
| `nnue/test_sfnn2.py`、`nnue/sfnn2_forward_test.cpp` | SFNN2の形式、整数推論、SIMDとスカラーの一致 |
| `wasm/test_wasm_build.py` | WebAssemblyのビルド補助 |

`nnue/sfnnv20_threat_smoke.py` は `SFNNv20_halfkahm2_ThreatFull_1536_16_64_k4k4` と `ThreatFullSD` 版の実行ファイルをこの順に取り、相互の利き、片方向の利き、遮蔽、差分更新と異種ヘッダーの拒否を全幅と部分幅512で検証する。

`nnue/sfnnv20_partial_threat_smoke.py` は `SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4` の実行ファイルを引数に取り、玉の段と手番の全162通り、Threat部分幅と全幅の評価値一致、不正な幅の拒否を検証する。

`nnue/sfnn2_k5k5_smoke.py` は `SFNNv20_halfkahm2_1024_16_32_k5k5_progress8` のビルド済みエンジンを引数に取り、全ての玉の段の組み合わせと両手番についてLayerStackの選択を検証する。

`nnue/sfnnv20_k8k8_smoke.py` は小型の `k8k8_progress8` エンジンを使い、玉同士が接触しない全配置と両手番についてLayerStackの選択を検証する。

`nnue/sfnnv20_compat_smoke.py` は小型CYF構成でビルドしたエンジンを使い、新旧のネットワークヘッダーと不一致の拒否を確認する。対象のarch名と実行方法はスクリプトに記載する。

`engine/usi_stop_smoke.py` はビルド済み通常探索エンジンを引数に取り、即時停止と合法手のない局面での停止・ponderhitを確認する。

`mate/certificate/verify_gps_threshold_proof.py` は保存済みの詰み証明木を引数に取り、cshogiで玉方の全応手と詰みを検証する。同一局面の反復は攻方に不利として扱う。

`nnue/sfnn_progress_smoke.py` はビルド済みエンジンを引数に取り、進行度ネットワークの読み込みと評価を確認する。`wasm/` の `wasm_*_smoke.js` は各ビルドの動作確認、`build_wasm_deep_mock.py` と `wasm_deep_mock_nn.cpp` はその模擬Deepエンジンのビルドに使う。`deep/dual_engine_mock_smoke.py` はONNX Runtimeを用いたデュアルエンジンの確認に使う。これらの実行方法は `.github/workflows/` の対応ジョブを参照する。
