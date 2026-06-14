# Memory Index

focus_resize プロジェクトの規約・知見・ユーザーの好みを記録するインデックス。詳細は各ファイルを参照。
一行 = 一エントリの索引であり、本文は各リンク先に置く。

タスク発火型の手順 (テスト方針 / 並列化判断 / Rust-Python 拡張の開発ループ) は
[`.claude/skills/`](../.claude/skills/) 配下に置き、trigger に応じて読み込む。

## Skills

- [`testing-strategy`](../.claude/skills/testing-strategy/SKILL.md) — real resource 優先のテスト方針、4 区分 (unit / integration / parity / benchmark)、NumPy POC を parity oracle に、numpy と `_core` は mock 禁止、throughput 必須
- [`maximize-parallels`](../.claude/skills/maximize-parallels/SKILL.md) — 独立な tool 呼び出し (cargo / uv / ruff / pytest) を 1 メッセージで並列発火する判定基準
- [`rust-python-extension`](../.claude/skills/rust-python-extension/SKILL.md) — pyo3 0.22 + rust-numpy 0.22 + maturin + uv 開発ループ、cdylib+rlib、dtype dispatch、`py.allow_threads`+rayon、`_core.pyi` 同期、numpy 2.x ABI / abi3 の落とし穴

## Reference

- [POC を parity oracle にする](reference_poc_parity_oracle.md) — `focus_resize_poc/focus_resize.py` を正とし、foveation/grid/bilinear の正確な式 (G/f, 二分法の初期値・反復回数, kept のスラック, expm1) を Rust 移植で再現すること
- [規約の出所は /tmp/ResoniteIO_ref](reference_conventions_source.md) — CLAUDE.md / agents / skills / memory 様式の翻案元リポジトリ。Resonite/C#/proto を Rust/pyo3/numpy/maturin に置換するルール表と、翻案後の本リポジトリ規約が優先である旨

## Feedback (project-wide convention / 落とし穴)

- [throughput テストは必須](feedback_throughput_tests_mandatory.md) — Rust criterion (`benches/`) + Python pytest-benchmark の 2 層で計測必須。デモケース 1920x1080→512x512 で Rust が NumPy POC を上回る期待値。正しさテストだけでは性能退行を検出できない理由

## サブエージェント由来のメモ

`memory/agents/<agent-type>/` に各サブエージェントが auto memory 機能で書き出した
作業メモが格納される (各 agent 定義の memory パスもこの `agents/` を指す)。harness が自動ロード
する領域だが、本リポジトリでは git 管理する方針。project-wide に共有価値のあるものは上記
Reference / Feedback に昇格し、各 agent 配下には当該 agent 固有の作業ノウハウのみが残る。
各 agent ディレクトリの `MEMORY.md` がその agent のインデックス (現状は scaffolding 段階の
プレースホルダ)。

対象 agent: `spec-planner` / `spec-driven-implementer` / `spec-test-author` /
`code-quality-reviewer` / `docstring-author`。
