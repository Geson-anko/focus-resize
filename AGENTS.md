# AGENTS.md

このファイルは Codex がこのリポジトリを扱う際のガイダンスを提供する。内容は [CLAUDE.md](CLAUDE.md) のミラーで、参照する設定・エージェント・スキルは同じ `.claude/` ツリーを指す。

## プロジェクト概要

`focus_resize` は **既存の NumPy POC を Rust で高速化した Python ライブラリ**。フォーカス点を中心窩 (fovea) として等倍保持し、周辺を指数的に滑らかに圧縮しながらターゲットサイズへ切り取る **foveated resize** を提供する。POC (`focus_resize_poc/focus_resize.py` / `README.md` / `samples.py`) が正規のアルゴリズム定義であり、実装前に必ず読むこと。Rust 実装はこの POC と **数値的に等価** でなければならない (parity はテスト要件)。

設計思想は **pyo3 binding を薄く、純ロジックを厚く**。重い放射状ワープ / バイリニア補間 / 二分法は pyo3 に一切依存しない pure Rust に置き、binding 層は dtype dispatch と GIL 解放だけを担う。Python wrapper (`focus_resize`) も Rust 拡張 (`focus_resize._core`) に薄く乗る。

### アルゴリズム (1 段落)

ソース画像のフォーカス点 P を中心に、半径 `r` (`retention_radius`) のディスクを 1:1 等倍で保持し、周辺をカットオフ半径 `R` (`cutoff_radius`) まで指数減衰率 β で滑らかに圧縮、`R` より外は棄却 (0 埋め) し、逆マッピング + バイリニアで `out_size` へリサンプルする。出力中心からの距離 ρ と元画像でのフォーカス点からの距離 d を対応づける:

```text
順写像  G(d) = r + (1 - exp(-β (d - r))) / β        (d ≥ r)
逆写像  f(ρ) = r - ln(1 - β (ρ - r)) / β            (ρ ≥ r)
```

局所解像度 dρ/dd は `d ≤ r` で 1、それ以降 `exp(-β(d-r))` 減衰し、`d = r` で値が 1 に一致するため **C1 連続** (継ぎ目に折れが出ない)。リサンプリングは逆写像 f を用いた逆マッピングで行う。

### 2 つのモード

| モード | 指定 | 挙動 | 制約 |
|---|---|---|---|
| 充填 (filling) | `decay_rate=None` | β を二分法で自動解。`R` が出力の半対角線に対応し、出力を隙間なく充填する | r < ρ_out < R |
| スポットライト (spotlight) | `decay_rate=β` | β を明示。`R < 半対角線` なら `R` より外を黒として棄却 | r < R |

充填モードの β は `G(R) = 出力半対角線` という条件から求める。φ(β) = (1 - exp(-β·span)) / β は β について単調なので二分法で一意に解ける。指定するのは `r`, `R`, 出力サイズだけでよい。

### 公開 Python API (実装は後フェーズ — docs / エージェントが説明する対象)

- `focus_resize(image, focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None) -> ndarray`
- `build_sampling_grid(focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None) -> SamplingGrid`
- `ExponentialFoveation(retention_radius, cutoff_radius, decay_rate)` + `.filling(...)` / `.to_source_distance(arr)` / `.to_out_radius(arr)`
- `SamplingGrid` (`sample_x`, `sample_y`, `kept`, `foveation`)。型エイリアス `Point = (float, float)` / `Size = (int, int)`

入力 dtype は維持して返す (整数なら丸め + 飽和)。`build_sampling_grid` の返す座標を `[-1, 1]` に正規化すれば PyTorch の `grid_sample` 等にそのまま渡せる微分可能なグリッドになる。

**現状**: `src/lib.rs` の `hello_from_bin` スタブが残るスケルトン段階。アルゴリズム本体は spec-planner が仕様を出した後の実装フェーズで書く。PyPI へは **未公開**。

## メモリ・スキル参照

セッション開始時、または規約が関係しそうなタスクに着手する前に [memory/MEMORY.md](memory/MEMORY.md) のインデックスを確認すること。タスク発火型の手順 (テスト方針 / 並列化判断 / Rust-Python 拡張の開発ループ) は [.claude/skills/](.claude/skills/) 配下に置き、Claude harness が trigger に応じて自動で読み込む。

新しい規約・フィードバックが判明したら `memory/feedback_*.md` を追加し `MEMORY.md` に 1 行リンクを張る。プロジェクト固有の規約は repo root の `memory/` に集約し、harness が自動ロードする `~/.claude/projects/.../memory/` パスは使わない (git 管理を優先する方針)。memory ディレクトリを repo root に置いているのは、Claude Code の安全機能で `.claude/` 配下への write permission が通らないため。各エージェント固有のメモリは `memory/agents/<agent-type>/` に置く。

## 開発原則

LLM コーディングで陥りがちなミスを減らすための行動指針。**慎重さを速度に優先する** バイアスを置いている。trivial なタスクでは判断で柔軟に運用してよい。

### 1. 実装前に考える

**仮定を勝手に置かない。混乱を隠さない。トレードオフを表に出す。**

実装に着手する前に:

- 仮定は明示的に述べる。不確かなら質問する
- 複数の解釈が成り立つなら全部提示する。黙って 1 つに決めない
- もっと単純な方法があるなら言う。正当な理由があれば押し返す
- 何かが不明瞭なら止まる。何が混乱の原因か名指しして質問する

### 2. シンプルさを優先

**問題を解く最小限のコード。投機的な実装はしない。**

- 頼まれていない機能は足さない
- 単発の用途しかないコードに抽象化は入れない
- 要求されていない「柔軟性」「設定可能性」は持ち込まない
- 起こり得ないシナリオに対するエラーハンドリングは書かない
- 200 行書いて 50 行で済むなら書き直す

自問する: 「これをシニアエンジニアが見たら過剰だと言うか?」Yes なら単純化する。

### 3. 外科的な変更

**触る必要があるものだけ触る。自分が散らかしたものだけ片付ける。**

既存コードを編集するとき:

- 周辺コード・コメント・整形を「ついでに改善」しない
- 壊れていないものをリファクタしない
- 自分なら違う書き方をするとしても既存スタイルに合わせる
- 無関係な dead code に気付いたら指摘する。勝手に消さない

自分の変更が orphan を生んだ場合:

- 自分の変更が原因で未使用になった import / use / 変数 / 関数は消す
- 元から dead だったコードは、頼まれない限り消さない

判定基準: diff の全行が、ユーザーの要求から直接トレースできるか?

### 4. ゴール駆動の実行

**成功条件を定義する。検証できるまでループする。**

タスクを検証可能なゴールに変換する:

- 「バリデーションを足す」→「不正な入力に対するテストを書いて通す」
- 「バグを直す」→「再現するテストを書いて通す」
- 「X をリファクタする」→「変更前後でテストが通ることを確認する」
- 「Rust kernel を足す」→「`tests/*.rs` で純ロジックを直接叩き、POC と parity を取り、`cargo bench` / `pytest-benchmark` でスループットを測って通す」

複数ステップのタスクでは短い計画を先に提示する:

```text
1. [手順] → 検証: [チェック]
2. [手順] → 検証: [チェック]
3. [手順] → 検証: [チェック]
```

強い成功条件があれば独立してループできる。弱い条件 (「動くようにする」) は確認を繰り返す羽目になる。

**この原則が効いている指標**: diff から不要な変更が減る、過剰実装による書き直しが減る、ミスの後ではなく着手前に確認質問が出る。

## プロジェクト構成 (single maturin package, src-layout — 再構成しない)

```text
focus-resize/
├── Cargo.toml / pyproject.toml / justfile / .pre-commit-config.yaml
├── README.md / CLAUDE.md / AGENTS.md
├── focus_resize_poc/           # 正規アルゴリズム (NumPy POC、parity oracle)
│   ├── focus_resize.py / README.md / samples.py
├── src/
│   ├── lib.rs + *.rs           # Rust。lib 名は `_core` (Python 拡張 `focus_resize._core`)
│   └── focus_resize/           # Python パッケージ (wrapper): __init__.py / _core.pyi / py.typed
├── tests/                      # Rust 統合テスト (*.rs) と Python テスト (test_*.py、パッケージ dir tests/focus_resize/)
├── benches/                    # Rust criterion スループットベンチ (実装フェーズで追加)
├── examples/                   # 実行可能サンプル + 対話 UI (後で追加)
├── memory/                     # git 管理の project memory (MEMORY.md index + files + agents/<name>/)
└── .claude/                    # agents/ + skills/ + settings.json
    └── .github/workflows/      # CI (rust / test / type-check / pre-commit)
```

Rust と Python のテストは `tests/` を共有するが、ファイル種別が異なる (`*.rs` vs `test_*.py`) ので衝突しない。

### Rust アーキテクチャ決定 (pure Core ← thin binding)

- **PURE LOGIC 層**: pyo3 を **シグネチャに一切持たない** 素の Rust モジュール (ndarray / slice / f64 を扱う)。想定モジュール:
  - `foveation.rs` (`ExponentialFoveation` + `solve_decay_rate` 二分法)
  - `grid.rs` (`build_sampling_grid` → `sample_x` / `sample_y` / `kept`)
  - `sampling.rs` (バイリニア、範囲外 = 0)
  - `resize.rs` (focus_resize パイプライン + dtype 復元)

  これらは `pub` にして `tests/*.rs` がライブラリとして叩けるようにする (lib の crate-type が `["cdylib", "rlib"]` なのはこのため)。

- **BINDING 層**: `lib.rs` (または `bindings.rs`) が `#[pyfunction]` / `#[pymodule]` / `#[pyclass]` を `numpy::PyArray` / `PyReadonlyArray` で持ち、dtype (最低 uint8 / float32 / float64) を dispatch し、重いループの周りで GIL を解放する (`py.allow_threads`)。binding は pure 層を呼ぶだけ。

詳細な実装仕様は後で spec-planner が出す。**今フェーズではアルゴリズムを実装しない** (`hello_from_bin` スタブを実装フェーズまで残す)。

## ツーリング

- タスクランナー: **`just`**
- Rust: `cargo fmt` / `cargo clippy --all-targets -- -D warnings` / `cargo test` / `cargo bench` (criterion)。release profile は `lto = true` / `codegen-units = 1`
- Python: **`uv`** + Python `>=3.12`。`ruff` (line-length 88、ダブルクォート、isort + combine-as-imports)、`pyright` strict (`src/focus_resize`)、`pytest` + `pytest-benchmark`
- ビルド: **`maturin`** を uv 経由で (`uv run maturin develop`)。pyo3 0.22 + rust-numpy 0.22、abi3-py39 stable ABI
- 依存: pyo3 / numpy / ndarray / rayon (Rust)、numpy>=2.0 (Python runtime)、matplotlib / pillow (`ui` extra)
- CI: `.claude/.github/workflows/` に Rust / test / type-check / pre-commit の品質ゲート

## コマンド

`just` レシピが Rust / Python をまたぐ作業をラップする。レシピ名は **契約** (justfile / CI / agents / skills はこの名前を verbatim で使う)。

| レシピ | 役割 |
|---|---|
| `just run` | `format` → `lint` → `build` → `test` → `type` を直列実行 (コミット前の必須ゲート) |
| `just setup` | `uv sync` + 拡張を venv にビルド |
| `just build` | `uv run maturin develop` (拡張を venv にビルド) |
| `just format` | `rust-fmt` + `py-fmt` |
| `just lint` | `rust-lint` + `py-lint` |
| `just test` | `rust-test` + `py-test` |
| `just type` | `py-type` (= `uv run pyright`) |
| `just bench` | `cargo bench` (criterion スループット) |
| `just rust-fmt` | `cargo fmt` |
| `just rust-lint` | `cargo clippy --all-targets -- -D warnings` |
| `just rust-test` | `cargo test` |
| `just py-fmt` | `ruff format` + `ruff check --fix` |
| `just py-lint` | `ruff check` |
| `just py-test` | `uv run pytest` |
| `just py-type` | `uv run pyright` |
| `just ui` | 対話的サンプルを実行 (現状はプレースホルダの echo でも可) |

全レシピは `just --list` で取得可能。サブコマンド分離 (`just py-test` / `just rust-test` 等) は troubleshooting 時のフォールバック。**コミット前に必ず `just run` を実行する** (全パス green)。

uv + maturin の正確な incantation は環境依存。Verify ステップで動く形を確定するが、recipe は上記の意図で著述する。

## コーディング規約とテスト方針

純ロジックは pyo3 / numpy 表面を持たず (ndarray / slice / f64)、binding 層だけが `PyArray` を触る。公開 Python API は **pyright strict をクリアする型付け** を保つ。詳細な規約 (pure / binding 責務、dtype dispatch、GIL + rayon、`_core.pyi` 同期、numpy 2.x ABI / abi3 の gotcha 等) は [rust-python-extension skill](.claude/skills/rust-python-extension/SKILL.md) に集約。**テスト方針** (real resource 優先、numpy / `_core` 拡張の mock 禁止、4 区分、POC parity oracle、スループットテスト必須等) は [testing-strategy skill](.claude/skills/testing-strategy/SKILL.md) を必ず参照する。

### カプセル化

- クラス / 構造体の内部実装の詳細や属性は、基本的にすべて private (Python `_` prefix、Rust 非 `pub` / `pub(crate)`) にする
- 外部から参照する必要があるものだけ public にする
- Python: `__init__` で設定される属性は原則として private とする
- Rust: pure ロジックでも、`tests/*.rs` から叩く必要があるものだけ `pub`、それ以外は `pub(crate)` / module-private とする

例 (Python):

```python
class Example:
    def __init__(self, dim: int):
        self._dim = dim  # private
        self._grid = build_grid(dim)  # private
```

例 (Rust):

```rust
pub struct ExponentialFoveation {
    retention_radius: f64,  // module-private
    cutoff_radius: f64,
    decay_rate: f64,
}
```

### Python の private モジュール規約

`src/focus_resize/` 配下のモジュールは **テストの有無** で `_` prefix の有無を決める:

- テストを書かない (真に private な実装) → ファイル名に `_` prefix を付ける (例: `_core.pyi` の stub に対応する private util)
- テストを書く / 書かれている → `_` prefix を **付けない**
- 外部公開は親 `__init__.py` の `__all__` で別軸として集約管理する。モジュール名から `_` を外すことと「外部公開」は独立した判断

### テスト方針 (要点 — 詳細は testing-strategy skill)

- **real resource 優先** ("don't mock what you don't own"): 本物の numpy 配列・本物の画像 (tmp ファイル / POC 風の合成放射シーン)・POC を **parity oracle** として使う。numpy も `_core` 拡張も mock しない
- 4 区分:
  - **unit**: pure Rust ロジック (`tests/*.rs`) / pure Python
  - **integration**: pyo3 binding 越し、本物の numpy ラウンドトリップ
  - **parity**: Rust 出力 vs POC 参照を tolerance 内で照合 (グリッド座標 ~1e-9、バイリニアは丸め誤差内。marker `parity`)
  - **benchmark**: スループット (marker `benchmark`)
- **スループットテストは必須**: Rust criterion (`benches/`) で純カーネルのスループット、Python `pytest-benchmark` で binding 越しの end-to-end スループットを測る。デモケース (1920x1080 → 512x512) で **Rust 経路が NumPy POC を上回る** ことを期待値として明文化する
- 書いてはいけないテスト: issubclass / import / 定数リテラル / getter-setter の tautology。`api_contract` pin (`focus_resize.__all__` と公開シグネチャ) はこの除外の例外

## Git 運用

### ブランチ

- `main`: 開発の主軸
- 作業用ブランチの命名規則: `<種別>/<日付>/<内容>` (例: `feature/20260614/foveation-kernel`、`fix/20260614/bilinear-oob`)
  - 種別: `feature`, `fix`, `refactor`, `docs`, `chore`
- 必ずブランチ上で commit する (`main` に直接 commit しない)。作業ブランチは `main` から分岐
- `main` へのマージはユーザーが判断・実行する

### コミットメッセージ

`<種別>(<スコープ>): <内容>` の形式に従う。

- 種別: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`
- スコープ: `rust`, `python`, `bindings`, `ci`, `docs`, `examples` などの top-level、またはモジュール単位 (`foveation`, `grid`, `sampling`, `resize`)
- 例: `feat(foveation): exp 減衰写像と二分法 solver を実装` / `feat(bindings): uint8/float32/float64 を dispatch する pyfunction を追加`

### 言語

オーナーへの応答は **日本語**。成果物 (コード / コメント / docstring / コミットメッセージ) は **英語**。

## エージェントチーム戦略

「エージェントチームで行う」という指示があり、具体的な手順が示されていない場合、以下のサイクルに従う。利用可能なエージェントは [.claude/agents/](.claude/agents/) のもの。各エージェントの責務は **厳密に分離** されており (担当領域は disjoint)、互いの担当領域に踏み込まない:

| エージェント | 書く対象 | 触ってはいけない対象 |
|---|---|---|
| `spec-planner` | 仕様書のみ (markdown、コードなし) | コード全般 |
| `spec-driven-implementer` | `src/*.rs` (pure + binding) / `src/focus_resize/*.py` (非テスト) / `_core.pyi` / `Cargo.toml` / `pyproject.toml` のビルド設定 / `examples/` | `tests/` / `benches/` のテスト・ベンチ **本体** |
| `spec-test-author` | `tests/*.rs` / `tests/test_*.py` (+ `tests/focus_resize/`) / `benches/*.rs` の本体 | `src/` のプロダクションコード |
| `code-quality-reviewer` | `src/` の内部リファクタ (公開 Python API + Rust pub ABI + CLI 不変) | `tests/` / public API / シグネチャ |
| `docstring-author` | Rust `///` doc コメント + Python Google-style docstring + コメント | ロジック |

**Rust 固有の分割**: Rust unit テストは `tests/*.rs` に置く (crate は rlib)。`spec-test-author` の所有。**disjoint ownership を保つため `src/` 内に inline `#[cfg(test)]` を書かない**。`Cargo.toml` の `[dev-dependencies]` と `[[bench]]` / `[[test]]` harness エントリはビルド設定なので `spec-driven-implementer` の所有、ベンチ・テストの **本体コード** は `spec-test-author` の所有。

### 実装サイクル

1. **spec-planner**: 要件を分析し、pure Rust モジュール → pyo3 binding → Python wrapper の層を含む実装計画と仕様書を策定する (コードは書かない)
2. **spec-driven-implementer + spec-test-author**: 仕様を共通の入力として **並列起動**。実装エンジニアは仕様に従って `src/` を書き、テストエンジニアは仕様に従って `tests/` / `benches/` を書く。テストは仕様書として機能する (実装に引きずられない)
3. **実装修正ループ**: テストが揃ったら、`spec-driven-implementer` がテストを通すように `src/` だけを修正する。**テストコードは絶対に触らない**。テストが間違っていると思われる場合は、orchestrator 経由で `spec-test-author` に質問を回す (テストの修正可否を判定するのは spec-test-author の責務)
4. **テストクリア**: すべてのテストが green になり、`just run` がパスしたら次へ
5. **code-quality-reviewer**: 公開 Python API / Rust pub ABI / pure ← binding 境界を一切変えずにリファクタリングする (重複排除・簡素化・命名・型精緻化)。`tests/` は触らない。各ステップで `just test` を回し green を保つ
6. **docstring-author**: 最後にコメントやドキュメントの追加・更新が必要か確認する

### 並列化 (論理的に可能な最大数で並列実行する)

並列性の最大化はマルチエージェント運用の中心戦略。Codex subagent workflow 呼び出しを **1 メッセージに複数並べて発射する** ことで並列実行される。逐次にしてよいのは依存関係がある場合のみ。tool 呼び出しレベルの並列化指針は [maximize-parallels skill](.claude/skills/maximize-parallels/SKILL.md) を参照。

- **フェーズ 2 (実装 + テスト)**:
  - 1 つの仕様に対して `spec-driven-implementer` と `spec-test-author` は常に並列で 2 つ走らせる
  - 仕様が独立した N 個のモジュールに分割可能なら、各モジュール毎に `spec-driven-implementer × N` と `spec-test-author × N` の合計 **2N エージェント** を並列起動する (`foveation` / `grid` / `sampling` / `resize` は互いに独立した純ロジックなので別 implementer に投げられる。pure Rust と binding と Python wrapper を別 implementer に投げる、なども可能)
- **フェーズ 3 (実装修正ループ)**: 独立モジュールごとに `spec-driven-implementer` を並列。テストへの質問が必要なモジュールだけ `spec-test-author` を再起動する
- **フェーズ 5 (リファクタリング)**: 独立モジュールごとに `code-quality-reviewer` を並列起動

並列化の前提:

- 担当領域が disjoint (同じファイルを 2 つのエージェントが同時に編集しない)
- 並列起動した結果は orchestrator が統合する。コンフリクトが起きたら逐次に切り替える
- `Cargo.toml` / `pyproject.toml` のビルド設定を変更するエージェントは 1 つに絞る (`_core.pyi` と Rust 公開シグネチャの drift を 1 commit にまとめるため)

### エージェント間通信のルール

エージェント同士は直接通信できない。すべての通信は orchestrator (親 Codex session) が中継する:

- 実装エンジニアからテストエンジニアへの質問 → orchestrator が `spec-test-author` を起動して回答を取り、実装エンジニアに渡す
- 仕様の解釈が分かれる場合 → orchestrator がユーザーに明確化を依頼するか、`spec-planner` を再起動して仕様を更新する
- リファクタリングで公開 Python API / Rust pub ABI / pure ← binding 境界を変えたくなった場合 → `code-quality-reviewer` は実施せず、改善案として報告。実施判断は orchestrator / ユーザーに委ねる
