# 詰み探索のテスト

`gps_paired_usi_smoke.py` は、明示的に `GPS_DFPN_REFUTATION_STUDY` を有効にした `YANEURAOU_MATE_ENGINE` のUSI接続を検査する。合法手と短手数の最短性の確認には `cshogi` が必要。

```sh
make -C source -j4 normal COMPILER=g++ TARGET_CPU=AVX2 \
  YANEURAOU_EDITION=YANEURAOU_MATE_ENGINE \
  EXTRA_CPPFLAGS='-DGPS_DFPN_REFUTATION_STUDY' \
  OBJDIR=/tmp/gps-paired-obj TARGET=/tmp/gps-paired-engine
python3 tools/tests/mate/gps_paired_usi_smoke.py /tmp/gps-paired-engine
```

23手の両玉・片玉局面と探索中の進捗・停止も試す場合は、さらに `GPS_DFPN_LONG_DEPTH_STUDY` を指定した別のOBJDIRにビルドし、実行時に `--long` を付ける。片玉局面はcshogiの通常の合法局面として扱えないため、同テストではcshogiによる全手の照合を行わない。`USI_Hash` は探索木のみの上限であり、この試験では証明木や一時領域はその外に残る。
