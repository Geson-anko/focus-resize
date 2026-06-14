---
name: testing-strategy
description: focus_resize のテスト戦略。real resource を最優先する（real numpy array・real image fixture = tmp file / POC の radial_scene 風合成画像・PARITY ORACLE としての NumPy POC）。自前抽象のみ fake 可、3rd-party / 拡張表面（numpy・`focus_resize._core` pyo3 拡張・PyArray/ndarray 境界・rayon/GIL）のモックは禁止。4 区分（unit = pure Rust logic を `tests/*.rs` 経由 + pure Python / integration = pyo3 binding 越しの real numpy round-trip / parity = Rust 出力 vs POC reference を tolerance 内で照合・marker `parity` / benchmark = throughput・marker `benchmark`）。THROUGHPUT テストは必須（criterion `benches/` の pure-kernel + pytest-benchmark の end-to-end、1920x1080→512x512 で NumPy POC を上回る期待を明文化）。書いてはいけないテスト（issubclass / import / 定数 literal / getter-setter の同語反復）、`api_contract` 公開 API 契約ピン例外。テストコードを書く／parity 不一致を調査する／pytest / cargo test / criterion / pytest-benchmark 周りを設定する前に読む
---

# focus_resize テスト方針リファレンス

本 skill は手元で書き始める前にざっと読む「実行可能なまとめ」として位置づける。
背景となる学びの蓄積は repo-root の [memory/](../../../memory/) 配下のファイル群に集約されている。

## 哲学

focus_resize は **NumPy POC（`focus_resize_poc/`）を Rust で再実装してアクセラレートする** ライブラリ。
「動くテスト」ではなく「**実環境の振る舞いを保証するテスト**」を優先する。具体的には、Rust 実装の
出力が numerically に POC と一致し（parity）、かつ実 numpy array / 実画像を pyo3 binding 越しに
往復させて壊れない（integration）ことを担保する。

3rd-party（numpy）や拡張表面（`focus_resize._core`）をミラーした fake は、その挙動に対する
**自分の仮定** をテストするだけで、上流変更を検出できない（GOOS / Freeman & Pryce:
"Don't mock what you don't own"）。fake が drift して CI 緑でも実 numpy で死ぬ事故を防ぐため、
**実 resource を最優先** とする。とりわけ本プロジェクトでは **NumPy POC が parity oracle（真値）** であり、
これをモックで置き換えることは parity 検証そのものを無意味にする。

### 検証対象の優先順位

1. **実 resource** — 実 numpy array（`np.uint8` / `np.float32` / `np.float64`、`(H,W)` と `(H,W,C)`）、
   POC の `radial_scene` 風に生成した実合成画像、`tmp_path` に書いた実画像ファイル（PNG 等を Pillow で
   round-trip）、そして **NumPy POC（`focus_resize_poc/focus_resize.py`）を直接 import した実 reference 出力**。
   Rust 側は `tests/*.rs` から pure module（`foveation` / `grid` / `sampling` / `resize`）を素の f64 /
   ndarray で直に叩く。
2. **自前抽象の fake** — focus_resize が自分で定義した抽象だけ差し替えてよい。**所有しているもの** は OK。
   現状この層の抽象は薄いので、ほとんどのケースで fake は不要（実 numpy / 実 POC で足りる）。
3. **3rd-party / 拡張表面のモック → 禁止**:
   - Python 側: `numpy`（`np.ndarray` / ufunc / `np.mgrid` / `np.hypot` 等）、
     `focus_resize._core`（pyo3 拡張モジュール本体）、Pillow（`PIL.Image`）の I/O 関数の差し替え
   - Rust 側: `numpy::PyArray` / `PyReadonlyArray`、`ndarray::ArrayView` / `Array`、`rayon` の並列
     プリミティブ、pyo3 の `Python` / `Bound` / GIL 周り
   - **特に NumPy POC（parity oracle）をモックしてはならない** — それは真値であって fake する対象ではない
   - 必要なら parity / integration に分類する
4. **自分のコードの内部関数モック → 禁止**: `solve_decay_rate` の bisection 途中段階や
   `build_sampling_grid` 内部の `radial_scale` 計算など、private な内部関数を直接
   `mocker.patch` で置き換える行為。リファクタで壊れるだけで何も保証しない

## 基本原則

- 必要十分なテストのみを記述する。過剰なテストは避ける
- 内部実装の詳細はテストしない。公開インターフェースと振る舞いをテストする
- Python のテスト関数に戻り値の型アノテーションは不要
- Rust のテスト関数は `tests/*.rs`（crate は `rlib`）に `#[test]` で書く。pure module を
  ライブラリとして import して叩く（`use _core::foveation::...`）。`src/` 内インライン
  `#[cfg(test)]` は使わない（テストの所有権境界を保つため）
- 浮動小数の比較は厳密一致を避ける。Python は `np.allclose` / `pytest.approx`、Rust は
  `approx`（`assert_relative_eq!` / `assert_abs_diff_eq!`）を使う
- **コードカバレッジは診断であり目標ではない**。Fowler: *"high coverage numbers are too easy to reach
  with low quality testing"*。100% は赤信号

## テストレイアウト

Rust と Python は同じ `tests/` を共有するが、ファイル種別が異なる（`*.rs` vs `test_*.py`）ため衝突しない。

### Rust — `tests/*.rs`（integration test crate として pure module を叩く）

- `src/foveation.rs` ↔ `tests/foveation.rs`（`solve_decay_rate` bisection / 順写像 G / 逆写像 f）
- `src/grid.rs` ↔ `tests/grid.rs`（`build_sampling_grid` → sample_x / sample_y / kept）
- `src/sampling.rs` ↔ `tests/sampling.rs`（bilinear、範囲外 = 0）
- `src/resize.rs` ↔ `tests/resize.rs`（pipeline + dtype 復元）
- 共通 helper（合成 ndarray 生成等）は `tests/common/mod.rs` に集約する
- これらは pure module を `_core::<module>::...` として import する純 Rust unit / parity（POC 値の
  ハードコード比較も可）。pyo3 を経由しない
- 注意: `Cargo.toml` の `[[test]]` harness エントリ追加は **build config** であり
  spec-driven-implementer の所有。テスト body（`tests/*.rs` の中身）は spec-test-author の所有

### Python — `tests/test_*.py`（+ パッケージ dir `tests/focus_resize/`）

- `tests/test_focus_resize.py`（公開 `focus_resize` の integration / parity）
- `tests/test_sampling_grid.py`（`build_sampling_grid` / `SamplingGrid` の integration / parity）
- `tests/test_foveation.py`（`ExponentialFoveation` の `.filling` / `.to_source_distance` /
  `.to_out_radius`）
- `tests/test_parity.py`（NumPy POC を import して reference と照合する parity スイートの集約、marker
  `parity`）
- `tests/test_benchmark.py`（pytest-benchmark による end-to-end throughput、marker `benchmark`）
- `tests/test_api_contract.py`（公開 API 契約ピン、marker `api_contract`）
- `tests/focus_resize/` はパッケージ形式のテスト dir として使ってよい（`conftest.py` / helper 配置）
- 1 ファイル 1 モジュールミラーを原則とする
- `tests/conftest.py` に共通 fixture（合成 numpy array / 実画像 tmp file / POC reference のロード）を集約

### NumPy POC（parity oracle）の参照

- parity テストは POC を **実 import** して真値を得る。POC は `focus_resize_poc/focus_resize.py` にあり、
  `conftest.py` で `sys.path` 追加するか、`importlib` でロードしてフィクスチャ化する
  （`poc_focus_resize` / `poc_build_sampling_grid` のような名前で expose）
- POC は本番依存ではなくテスト専用 reference。production code（`src/`）が POC を import してはならない

## テスト 4 区分

| 区分 | 配置 | 検証対象 | モック許容 |
| --- | --- | --- | --- |
| **unit** | Rust: `tests/foveation.rs` 等（pure module を直接）／Python: pure な部分（あれば） | 純粋ロジック（`solve_decay_rate` の bisection 収束 / 単調性、順写像 G・逆写像 f のラウンドトリップ ~1e-13、bilinear のタップ計算、範囲外 0、dtype 復元の丸め＋飽和） | なし |
| **integration** | Python: `tests/test_*.py` | pyo3 binding 越しの real numpy round-trip（`focus_resize` / `build_sampling_grid` を実 numpy array で呼び、dtype 維持・shape・`(H,W)` / `(H,W,C)` 両対応・`kept` マスク・spotlight 0 埋めを実観測） | なし（real numpy / real `_core`） |
| **parity** | Rust: `tests/*.rs` に POC 値をハードコード比較／Python: `tests/test_parity.py`（marker `parity`） | Rust 出力 vs NumPy POC reference を tolerance 内で照合（**grid 座標 sample_x / sample_y ~1e-9**、**bilinear 結果は丸め誤差内** = float は `atol≈1e-6` / 整数 dtype は ±1 LSB、`kept` は完全一致） | なし（POC = 真値、モック禁止） |
| **benchmark** | Rust: `benches/throughput.rs`（criterion）／Python: `tests/test_benchmark.py`（pytest-benchmark、marker `benchmark`） | throughput（pure-kernel と end-to-end-through-the-binding）。**Rust path が demo case 1920x1080→512x512 で NumPy POC を上回ることを明文化** | なし（real numpy / real `_core`） |

新規テストを書く前に区分を決める。numpy / `_core` のモックが必要に見えたら integration か parity に
分類できないか先に検討する。

### 各区分の典型パターン

| 区分 | real resource / 着眼点 |
| --- | --- |
| unit (Rust) | `tests/*.rs` から `_core::foveation::solve_decay_rate` を直接呼び、`approx::assert_relative_eq!` で `phi(beta)` 単調性と target 一致を検証。順写像 G ∘ 逆写像 f のラウンドトリップ誤差が ~1e-13 内であることを実観測。bilinear は既知座標の手計算タップと突き合わせ |
| integration (Python) | `np.zeros`/`radial_scene` 風の実 array を `focus_resize(...)` に渡し、戻り dtype が入力と一致（uint8 → uint8 等）、shape が `out_size`、`(H,W)` と `(H,W,C)` 双方、spotlight モードで R 外が 0 になること、focus が端で範囲外 0 埋めが出ることを実観測 |
| parity (Python) | POC を import して `focus_resize`（POC）と `focus_resize`（`_core`）の出力を `np.allclose` で照合。`build_sampling_grid` は `sample_x`/`sample_y` を `atol=1e-9`、`kept` を `array_equal`。filling / spotlight 両モード、複数 dtype、focus 位置を変えて |
| parity (Rust) | `tests/*.rs` で pure module の数値出力を POC から計算した既知 reference 値（コメントに算出元を明記）と `approx` で照合 |
| benchmark (Rust) | criterion で pure kernel（grid 構築 + bilinear）の throughput を計測。`benches/throughput.rs` に demo size でケースを置く |
| benchmark (Python) | pytest-benchmark で `_core` 経由の end-to-end を計測し、同条件の POC と比較して Rust が速いことを assert（後述） |

実装インフラ（Rust 拡張のビルド = `uv run maturin develop`）が未整備でテストが走らせられない場合、
推測でテストを書かず orchestrator に「ビルド未整備で integration / parity / benchmark を走らせられない」と
報告する。

## THROUGHPUT テストは必須（MANDATORY）

focus_resize の存在意義は **NumPy POC より速いこと** なので、throughput テストは optional ではなく
**必須** とする。2 系統を両方用意する。

### 1. Rust criterion（pure-kernel throughput）— `benches/throughput.rs`

- pure module（grid 構築 + bilinear sampling のカーネル）を pyo3 を介さず直接ベンチする
- demo case **1920x1080 → 512x512** を含むケースを置く（filling モード、uint8 と f32 の代表 dtype）
- criterion の `Throughput::Elements`（出力画素数）で px/s が読めるようにする
- `cargo bench`（= `just bench`）で走る。`Cargo.toml` の `[[bench]]` harness エントリ追加は
  spec-driven-implementer の所有（`benches/throughput.rs` が存在してから追加）、bench body は
  spec-test-author の所有

### 2. Python pytest-benchmark（end-to-end-through-the-binding throughput）

- `tests/test_benchmark.py` に `@pytest.mark.benchmark` を付け、`benchmark` fixture で
  `focus_resize`（`_core` 経由）の end-to-end を計測する
- 同じ入力で POC（`focus_resize_poc`）も計測し、**Rust path が POC を上回る期待を明文化・assert** する。
  例:

  ```python
  @pytest.mark.benchmark
  @pytest.mark.parity  # POC を真値兼比較対象に使う
  def test_throughput_beats_poc(benchmark, demo_image, poc_focus_resize):
      # demo case: 1920x1080 -> 512x512, filling mode.
      args = dict(focus=(1300, 400), retention_radius=80,
                  cutoff_radius=820, out_size=(512, 512))
      # measure the Rust path through the _core binding.
      rust_stats = benchmark(lambda: focus_resize(demo_image, **args))
      # POC reference timing (median over a few runs, no benchmark fixture).
      poc_median = _median_time(lambda: poc_focus_resize(demo_image, **args))
      # documented expectation: the Rust binding must beat the NumPy POC
      # end-to-end on the demo case. Keep a margin so CI noise does not flake.
      assert benchmark.stats.stats.median < poc_median
  ```

- demo case は README / POC と同じ **1920x1080 → 512x512**, filling モード, `focus=(1300, 400)`,
  `r=80`, `R=820`。CI ノイズで flaky にならないよう十分なマージン（POC 比で明確に速い側）を置く。
  環境差で絶対閾値が不安定なら「POC との相対比較」を主、絶対 px/s 閾値は参考に留める

## 何をテストするか / しないか

### 書く

- 正常系: 期待通りの入力に対する出力（filling モードで出力が隙間なく充填される＝`kept` 全 True、
  spotlight で R 外が 0、focus 中心が等倍で保持される、dtype が維持される）
- 異常系: エラー発生時の例外やメッセージ（**substring** 検証、完全一致は不可）。例えば filling モードで
  `r < ρ_out < R` を満たさない時に `ValueError`、spotlight で `r < R` 違反時のエラー
- エッジケース: 境界値・空に近い入力・巨大入力（`r == R` 付近で中心クロップに漸近、focus が画像端・画像外、
  1px 画像、`out_size` が極端、`R` が画像内に完全に収まり非ゼロ率 100% のケース）
- 数値不変条件: 順写像 G ∘ 逆写像 f のラウンドトリップ ~1e-13、bisection の単調収束、parity tolerance
- 公開 API 不変条件: 関数シグネチャ / `__all__` / 型エイリアス（`api_contract` マーカー）

### 書かない（marginal value ゼロ — 削除対象）

- **継承の追試**: `assert issubclass(MyError, ValueError)` を `class MyError(ValueError):` のために書く。
  pyright / Rust コンパイラと言語仕様が既に保証している
- **import 可能性の追試**: `import focus_resize` 直後に `assert focus_resize is not None`
- **定数 literal の追試**: `assert DEFAULT_ITERATIONS == 100`。意味的不変条件（例:
  `assert tol_bilinear >= tol_grid`）なら OK
- **getter/setter / frozen dataclass フィールドのラウンドトリップ**:
  `g.sample_x is grid.sample_x` のような構築直後の代入確認だけ
- **コンストラクタでフィールド設定されたことだけの確認**（`ExponentialFoveation(r, R, β).decay_rate == β`）
- **framework / stdlib / numpy 自体の動作追試**: `assert np.hypot(3, 4) == 5` /
  `assert np.float64(1).dtype == np.float64`
- **例外メッセージの完全一致**: `assert str(err) == "exact text"`。`"必要" in str(err)` /
  キーワード substring の意味性検証に留める
- **モックの戻り値をそのまま検証するだけ**: モックの動作確認になっている（そもそも numpy / `_core` /
  POC をモックしない）

### 例外: 公開 API 契約ピン

外部利用者が依存する公開 API 名・シグネチャ・型エイリアスは契約として固定する価値あり（Hyrum's law
mitigation）。**唯一の例外** として:

- 集約場所: `tests/test_api_contract.py`
- マーカー: `@pytest.mark.api_contract`（`pyproject.toml` の `[tool.pytest.ini_options] markers` に
  登録済み = `api_contract` (public surface pin)）
- 意図を明示: コメントで「これは契約ピンであり振る舞いテストではない」と書く
- 対象例:
  - `focus_resize.__all__` の整合性（`focus_resize`, `build_sampling_grid`, `ExponentialFoveation`,
    `SamplingGrid`, `Point`, `Size`）
  - 公開関数のシグネチャ（`focus_resize(image, focus, retention_radius, cutoff_radius, out_size, *,
    decay_rate=None)` など、`inspect.signature` でピン）
  - `SamplingGrid` の属性（`sample_x`, `sample_y`, `kept`, `foveation`）と
    `ExponentialFoveation` の公開メソッド（`.filling`, `.to_source_distance`, `.to_out_radius`）
  - 型エイリアス `Point = (float, float)` / `Size = (int, int)`

## モック（使用する場合）

- Python は `pytest_mock` を使用する（`unittest.mock` は使わない。`mocker.Mock` を使う）
- ただし本プロジェクトでは **モック対象がほぼ無い**: numpy / `focus_resize._core` / NumPy POC /
  Pillow / rayon / ndarray は前述の通りすべてモック禁止。自前抽象が薄いため、実 resource で書けば
  まず fake は不要
- 複数テストで共有する fixture（合成 array / 実画像 tmp file / POC reference）は `tests/conftest.py` に
  フィクスチャとして定義し、`tmp_path` / `tmp_path_factory`（pytest 組込）で実 file I/O を使う

## real image fixture の典型形（Python）

POC の `radial_scene`（同心円 + 放射スポーク + グリッド線）は歪みが視認しやすく、parity / integration の
入力に適する。実画像ファイルを使うケースは tmp file 経由で round-trip する。

```text
1. Arrange:
   - 合成 numpy array を作る（radial_scene 風 (H,W,3) uint8、または乱数 float32）
   - 必要なら tmp_path に PNG を書いて Pillow で読み戻し、実画像 dtype/shape を得る
2. Act:
   - focus_resize(img, ...) を _core 経由で呼ぶ。parity なら POC でも同条件で呼ぶ
3. Assert:
   - integration: 戻り dtype/shape/kept/0 埋めを実観測
   - parity: POC reference と np.allclose（grid は atol=1e-9、bilinear は丸め tolerance）
4. Cleanup:
   - tmp_path は pytest が自動掃除する
```

`tests/conftest.py` に `demo_image` / `radial_image` / `poc_focus_resize` フィクスチャとして共通化する。

## pytest / cargo 設定の含意

### Python

- `--strict-markers` のため、`@pytest.mark.<name>` は事前に `pyproject.toml` の
  `[tool.pytest.ini_options] markers` に登録する必要がある。未登録だとテストはエラーになる
- 利用マーカー: `benchmark`、`parity`（matches the NumPy POC reference）、
  `api_contract`（public surface pin）。`integration` のような横断マーカーは付けない
  （レイアウト / 公開 API か内部かの区別で十分）
- `addopts` は `--color=yes --strict-markers --durations=10`、`testpaths = "tests"`
- pytest-benchmark を使うため benchmark テストは `benchmark` fixture を取り、`@pytest.mark.benchmark`
  を付ける

### Rust

- unit / parity テストは `tests/*.rs` に置く（crate type は `["cdylib", "rlib"]` なので
  integration test crate から pure module を `_core::...` で import できる）
- 浮動小数比較は `approx`（dev-dependency）。整数化結果は厳密一致、f64 中間値は相対誤差で
- `cargo clippy --all-targets -- -D warnings`（= `just rust-lint`）はテストにも効く。`unwrap` の
  乱用や未使用 import を残さない
- `benches/throughput.rs`（criterion）は `cargo bench`（= `just bench`）で走る。`Cargo.toml` の
  `[[bench]]` / `[[test]]` harness エントリはファイルが存在してから追加する（無いと `cargo build` が壊れる）

## 推奨ツール: mutation testing

「テストが弱い箇所」を **経験的に** 炙り出す手段として、Python は `mutmut`、Rust は `cargo-mutants`
（[github.com/sourcefrog/cargo-mutants](https://github.com/sourcefrog/cargo-mutants)）が有効。

- 仕組み: source を機械的に corrupt し（`+` → `-`, `>` → `>=`, `r` → `0.0` 等）、テストが mutant を
  検出するか測る。**survive した mutant** は、その箇所のテストが弱い合図
- CI 必須ではない。リリース前 / 四半期程度の頻度で十分
- 100% mutation score を狙わない。コストが super-linear
- 適用優先: 純粋ロジック（`solve_decay_rate` の bisection、順写像 G / 逆写像 f、bilinear タップ、
  dtype 復元）→ binding 層（dtype dispatch）

## 実行環境の注意点

- **拡張のビルドが前提**: integration / parity / benchmark は `focus_resize._core` がビルド済みであることが
  必要。`just build`（= `uv run maturin develop`）で venv にビルドしてから `just py-test`（= `uv run pytest`）。
  ビルド未済だと import で落ちる
- **dtype dispatch を実 array で網羅**: binding は少なくとも uint8 / float32 / float64 を扱う。
  integration / parity はこの 3 dtype を実 array で回す（dtype ごとに parity tolerance が違う点に注意 =
  整数は ±1 LSB、float は atol）
- **contiguous / 非 contiguous**: numpy のスライス等で非 C-contiguous な view を渡したときの挙動も
  integration で一度確認する（binding が contiguous 化するか、view を正しく扱うか）
- **GIL + rayon**: binding は `py.allow_threads` 内で rayon 並列を回す。並列化しても出力が決定的で
  POC と parity を保つことを parity テストで担保する（並列順序に依存した非決定が出ないこと）
- Rust テスト（`cargo test` = `just rust-test`）と Python テスト（`uv run pytest` = `just py-test`）は
  `just test` でまとめて走る。pre-commit gate は `just run`（format → lint → build → test → type）

## 参考文献

本方針の根拠となった主要文献:

- [Martin Fowler: On the Diverse And Fantastical Shapes of Testing (2021)](https://martinfowler.com/articles/2021-test-shapes.html) — pyramid / honeycomb / trophy、sociable vs solitary
- [Kent C. Dodds: Write tests. Not too many. Mostly integration.](https://kentcdodds.com/blog/write-tests) — testing trophy
- [Sebastian Bergmann: Do not mock what you do not own](https://thephp.cc/articles/do-not-mock-what-you-do-not-own) — GOOS 原則（numpy / POC をモックしない根拠）
- [James Shore: Testing Without Mocks: A Pattern Language](https://www.jamesshore.com/v2/projects/nullables/testing-without-mocks) — Narrow Integration Test
- [Kent Beck: Test Desiderata](https://testdesiderata.com/) — Predictive vs Fast の trade-off
- [Hillel Wayne: Some tests are stronger than others](https://buttondown.com/hillelwayne/archive/some-tests-are-stronger-than-others/) — marginal value の見方
- [Mark Seemann: Test trivial code](https://blog.ploeh.dk/2013/03/08/test-trivial-code/) — 公開 API 契約ピンの根拠
- [Martin Fowler: Test Coverage](https://martinfowler.com/bliki/TestCoverage.html) — 100% は赤信号
- [criterion.rs User Guide](https://bheisler.github.io/criterion.rs/book/) — Rust の statistical benchmark
- [pytest-benchmark docs](https://pytest-benchmark.readthedocs.io/) — Python の end-to-end throughput 計測
- [cargo-mutants](https://github.com/sourcefrog/cargo-mutants) — Rust 向け mutation testing
