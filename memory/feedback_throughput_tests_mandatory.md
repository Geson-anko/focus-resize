---
name: throughput-tests-mandatory
description: Throughput benchmarks are MANDATORY (Rust criterion in benches/ + Python pytest-benchmark) because the whole point of the Rust port is to beat the NumPy POC; correctness-only tests do not catch a perf regression
metadata:
  type: feedback
---

このプロジェクトは NumPy POC を **Rust で高速化** することが存在意義。よって
**スループットテストは必須** であり、パリティ (正しさ) テストだけでは目的を満たさない。

**2 層で計測する (両方とも必須):**

1. **Rust criterion** (`benches/throughput.rs`、`cargo bench` / `just bench`):
   純カーネル (foveation / grid / sampling / resize パイプライン) のスループット。
   pyo3 境界・GIL を挟まない pure layer の素の速度を見る。
2. **Python pytest-benchmark** (`tests/` 内、`benchmark` マーカー、`uv run pytest`):
   pyo3 binding を通した **end-to-end** スループット (numpy round-trip 込み)。
   実利用に最も近い数字。

**ドキュメント化された期待値:** デモケース **1920x1080 → 512x512** で
**Rust 経路が NumPy POC を上回る** こと。この比較を回せる形でベンチを書く
(POC を参照実装としてベンチ内に置くか、既知の baseline 数値と突き合わせる)。

**Why mandatory:**
- パリティテストは「値が合っているか」しか見ない。`py.allow_threads` を付け忘れる、
  rayon 並列化が効いていない、非連続配列で暗黙コピーが走る、dtype dispatch が遅い経路に
  落ちる — こうした **性能退行は正しさテストを全部 green のまま通過する**。
- 高速化が目的なので「速いはず」を毎回 **数値で裏取り** しないと、移植が POC に負けても
  気付けない。benches/ と pytest-benchmark がその回帰ゲート。

**運用メモ:**
- `[[bench]]` ハーネス entry と `[dev-dependencies]` (criterion) は build config = 
  spec-driven-implementer 所有。ベンチ **本体** (`benches/*.rs` の中身) は spec-test-author 所有。
- `benches/throughput.rs` が存在しない scaffolding 段階で Cargo.toml に `[[bench]]` を
  足すと `cargo build` が壊れる。bench ファイル実体ができる impl phase で追加する。
- GIL を握る重ループは `py.allow_threads` で外し、その中で rayon 並列化する。
  これを忘れると Python ベンチが伸びないので、ベンチで検出する。
