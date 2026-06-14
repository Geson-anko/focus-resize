---
name: rust-python-extension
description: focus_resize の Rust 拡張 (pyo3 0.22 + rust-numpy 0.22 + ndarray 0.16 + maturin + uv) を作る・回す・速くするための実践リファレンス。crate-type ["cdylib","rlib"] の理由、`uv run maturin develop` の開発ループ、binding 境界での uint8/float32/float64 dtype dispatch、`py.allow_threads` + rayon による GIL 解放、pure logic 層と binding 層の分離、`cargo bench` (criterion) と pytest-benchmark の回し方、`src/focus_resize/_core.pyi` を Rust surface と同期させる手順、よくある落とし穴 (numpy 2.x ABI / abi3-py39 / ndarray↔PyArray / C-order contiguous / GIL+rayon safety) を扱う。Rust 拡張を編集する・ビルドが通らない・拡張が遅い・型スタブを直す・dtype 分岐を足す前に読む
---

# focus_resize Rust 拡張リファレンス

本 skill は `focus_resize._core` (pyo3 拡張モジュール) を **書き始める / ビルドが通らない / 速くする / 型スタブを直す前に** ざっと読む「実行可能なまとめ」。スタック構成は **pyo3 0.22 + rust-numpy 0.22 + ndarray 0.16 + rayon + maturin (uv 経由)**。背景の学びは [memory/](../../../memory/) に蓄積する。

開発原則をこの skill にも貫く: **1. 実装前に考える / 2. シンプルさを優先 / 3. 外科的な変更 / 4. ゴール駆動の実行**。binding を 1 行足す前に「pure 層に置けないか」を必ず先に問う。

______________________________________________________________________

## 0. 全体像 — 「薄い binding ← 純粋 Core」

ResoniteIO の「pure Core ← thin binding」を踏襲する。pyo3/numpy の型はファイルの **縁にしか出さない**。

```text
Python caller
   │  np.ndarray (uint8 / float32 / float64, C-order)
   ▼
src/lib.rs (= binding 層, #[pymodule] _core)
   │  PyReadonlyArray / PyArray を ndarray::ArrayView に変換し dtype 分岐
   │  py.allow_threads でこのブロックだけ GIL を解放
   ▼
src/foveation.rs / grid.rs / sampling.rs / resize.rs (= pure 層)
   │  pyo3 を一切 import しない。ndarray / slice / f64 だけで動く
   ▼  ArrayD<f64> 等を返す
binding 層が PyArray に戻して Python へ
```

- **pure 層** (`foveation.rs`, `grid.rs`, `sampling.rs`, `resize.rs`): シグネチャに pyo3 を出さない。`ndarray::ArrayView` / `&[f64]` / `f64` だけで動く。`pub` にして `tests/*.rs` がライブラリとして直接叩けるようにする (= これが `rlib` を crate-type に入れる理由)。
- **binding 層** (`lib.rs` または `bindings.rs`): `#[pyfunction]` / `#[pymodule]` / `#[pyclass]` を置き、`numpy::PyReadonlyArray` / `PyArray` を受け取り、dtype を分岐し、`py.allow_threads` で重いループの GIL を解放して pure 層を呼ぶ。**計算ロジックは書かない** — pure 層へ委譲するだけ。

所有権の境界 (AGENTS.md の disjoint ownership):

- `src/*.rs` (pure + binding) と `Cargo.toml` / `pyproject.toml` の build config、`_core.pyi`、`examples/` → **spec-driven-implementer**。
- `tests/*.rs` / `tests/test_*.py` / `benches/*.rs` の **本体** → **spec-test-author**。
- `Cargo.toml` の `[dev-dependencies]` と `[[bench]]` / `[[test]]` harness エントリは **build config** なので implementer 所有。bench/test の **コード本体** は test-author 所有。

Rust の unit test は `src` 内の inline `#[cfg(test)]` を **使わず** `tests/*.rs` に置く (crate が rlib なのでライブラリとして import できる)。これで所有権が混ざらない。

______________________________________________________________________

## 1. なぜ crate-type = ["cdylib", "rlib"]

```toml
[lib]
name = "_core"
crate-type = ["cdylib", "rlib"]
```

- **`cdylib`**: Python が `import focus_resize._core` で読む共有ライブラリ (`.so` / `.pyd` / `.dylib`)。pyo3 の `extension-module` feature が必要なのはこちら。これ単体だと Rust 側から `extern crate` できず、`tests/*.rs` が pure 層を呼べない。
- **`rlib`**: Rust ネイティブのライブラリ形式。これがあると `tests/*.rs` / `benches/*.rs` が `use _core::foveation::...;` で **pure 層をライブラリとして直接 import** できる。unit test と criterion bench はこの経路で pure カーネルを叩く。
- 両方を並べることで「Python から見える拡張」と「Rust から見えるライブラリ」を 1 つの crate で兼ねる。片方だけだと、cdylib のみ→Rust テスト不可、rlib のみ→Python から import 不可。

`lib.name = "_core"` は `[tool.maturin] module-name = "focus_resize._core"` と **一致必須**。`#[pymodule] fn _core(...)` の関数名もこの名前と一致しないと Python が import に失敗する。

______________________________________________________________________

## 2. 開発ループ — `uv run maturin develop`

拡張を編集したら、Python から見える `.so` を venv に再ビルドして入れ替える。

```bash
# 初回: venv 作成 + 依存解決 + 拡張ビルド
just setup            # = uv sync && uv run maturin develop

# Rust を編集するたび: 拡張だけ再ビルドして venv に入れ直す
just build            # = uv run maturin develop

# リリース最適化込みで速度を見たいとき (lto/codegen-units=1 が効く)
uv run maturin develop --release
```

- `maturin develop` は **editable install ではない**。Rust を変えたら毎回 `just build` し直す (Python 純コードの `src/focus_resize/*.py` は editable なので再ビルド不要)。
- pytest / pyright を回す前に拡張が古いと、`hello_from_bin` しか無い古い `.so` を見て「関数が無い」と誤解する。**Rust を触ったら必ず `just build` → その後 `just py-test` / `just py-type`**。
- `just run` (= format → lint → build → test → type) を pre-commit gate として通す。`build` が `test`/`type` の前に入っているのは、Python テスト/型チェックが最新の `.so` を見るため。
- CI でも `uv run maturin develop` を `uv sync` の後・`pytest` / `pyright` の前に必ず挟む (test.yml / type-check.yml)。

うまくいかない時の切り分け:

- `ModuleNotFoundError: focus_resize._core` → `just build` を忘れている / venv が違う。`uv run python -c "import focus_resize._core"` で確認。
- 変更が反映されない → `.so` が古い。`uv run maturin develop` を再実行。`target/` の差分ビルドが壊れていそうなら `cargo clean` してやり直す。

______________________________________________________________________

## 3. binding 境界の dtype dispatch (uint8 / float32 / float64)

pure 層は **f64 で計算する** (POC と数値的に等価にするため; parity 要件)。binding 層が入力 dtype を見分けて、最後に入力 dtype へ戻す。最低 **uint8 / float32 / float64** の 3 つを通す (POC の `_restore_dtype` と同じ意味論: 整数は丸め + 飽和、浮動小数はそのまま)。

dispatch の定石: `downcast` を試して当たった型でハンドラを呼ぶ。

```rust
use numpy::{PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::exceptions::PyTypeError;

#[pyfunction]
#[pyo3(signature = (image, focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None))]
fn focus_resize<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    focus: (f64, f64),
    retention_radius: f64,
    cutoff_radius: f64,
    out_size: (usize, usize),
    decay_rate: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    // dtype ごとに downcast を試す。当たった型で同じ pure パイプラインを回す。
    if let Ok(arr) = image.downcast::<PyArrayDyn<u8>>() {
        return run_dtype::<u8>(py, arr.readonly(), focus, retention_radius,
                               cutoff_radius, out_size, decay_rate);
    }
    if let Ok(arr) = image.downcast::<PyArrayDyn<f32>>() {
        return run_dtype::<f32>(py, arr.readonly(), /* ... */);
    }
    if let Ok(arr) = image.downcast::<PyArrayDyn<f64>>() {
        return run_dtype::<f64>(py, arr.readonly(), /* ... */);
    }
    Err(PyTypeError::new_err(
        "image dtype must be uint8, float32, or float64",
    ))
}
```

- ジェネリックな `run_dtype::<T>` は `T: numpy::Element + 数値変換` で 1 本化し、入口で `as_array().mapv(|v| v.to_f64())`、出口で `mapv(restore::<T>)` する。`restore` の整数飽和は POC の `_restore_dtype` (clip + rint) と一致させる。
- dispatch は `match dtype string` ではなく **downcast で型を確定** する (rust-numpy の型安全な経路)。当たらなかったら明示的な `PyTypeError` を返す — silent cast しない。
- non-contiguous な入力は §6 の通り `as_array` 前に C-order を保証する。

______________________________________________________________________

## 4. GIL を解放してスループットを出す (`py.allow_threads` + rayon)

重い per-pixel ループ (bilinear sampling, grid 構築) は **GIL を握ったまま回さない**。`py.allow_threads` で囲い、その中で rayon の data parallelism を効かせる。

```rust
fn run_dtype<'py, T: numpy::Element + /* ... */>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, T>,
    /* params ... */
) -> PyResult<Bound<'py, PyAny>> {
    let view = image.as_array();               // ndarray::ArrayViewD<T> (GIL 必要)
    let src = view.mapv(|v| v.to_f64());        // 所有 ndarray にコピー (GIL 下)

    // ここから GIL を手放す。中では Python オブジェクトに一切触らない。
    let out: ndarray::ArrayD<f64> = py.allow_threads(|| {
        crate::resize::focus_resize_pipeline(&src, focus, /* ... */)  // 内部で rayon
    });

    // GIL を取り戻してから PyArray に戻す。
    let restored = out.mapv(restore::<T>);
    Ok(numpy::PyArray::from_owned_array(py, restored).into_any())
}
```

pure 層 (例: `sampling.rs`) では rayon を使う:

```rust
use ndarray::parallel::prelude::*;     // ndarray + rayon ブリッジ
// 出力の各行を並列に埋める。読むのは &src (immutable) のみ。
out.outer_iter_mut()
    .into_par_iter()
    .for_each(|mut row| { /* row を bilinear で埋める。src は共有参照で読むだけ */ });
```

GIL + rayon の安全規約 (§7 にも再掲):

- `py.allow_threads` の **クロージャ内で Python オブジェクト (`Bound`, `Py<...>`, `PyArray`) に触らない**。触りたいデータは事前に `mapv`/`to_owned` で **所有 ndarray にコピー** してから渡す。`PyReadonlyArray` の借用を allow_threads 内へ持ち込まない。
- rayon の並列は **「読むのは共有 immutable / 書くのは disjoint」** を守る。出力 ndarray を `outer_iter_mut().into_par_iter()` で行ごとに分割すれば書き込み先は重ならない。同じ要素へ複数スレッドから書かない。
- pure カーネルが `&ArrayView` を取り `ArrayD` を返す純関数なら、rayon の `Send + Sync` 要件は自然に満たせる。共有 mutable state を持ち込まないこと。

______________________________________________________________________

## 5. ベンチマーク — criterion と pytest-benchmark の両輪

スループット計測は **必須** (testing-strategy の benchmark 区分)。2 系統を回す。

### Rust 純カーネル — criterion (`benches/`)

```bash
just bench            # = cargo bench
```

- `benches/throughput.rs` (impl フェーズで test-author が本体を書く) が pure 層 (`resize::focus_resize_pipeline` 等) を **binding を介さず** 直接叩いてカーネル単体のスループットを測る。
- **重要**: `benches/throughput.rs` が**存在するまで** `Cargo.toml` に `[[bench]]` harness エントリを足さない。空の harness 宣言は `cargo build` を壊す。bench ファイルが出来た impl フェーズで implementer が `[[bench]] name = "throughput" harness = false` を追加する。
- criterion は dev-dependency (`criterion = "0.5"`)。`--release` 相当で走り、`[profile.release]` の `lto = true` / `codegen-units = 1` が効く。

### end-to-end (binding 経由) — pytest-benchmark

```bash
just py-test          # = uv run pytest (benchmark マーカー込みで収集)
```

- Python テストが `focus_resize._core` を **実 numpy 配列で round-trip** させ、`benchmark` フィクスチャで binding 込みのスループットを測る。マーカーは `@pytest.mark.benchmark` (`pyproject.toml` の `markers` に登録済み)。
- **期待値**: demo ケース (1920x1080 → 512x512) で **Rust 経路が NumPy POC を上回る** ことをドキュメント化する (testing-strategy 参照)。POC を parity oracle 兼 baseline として同じケースで両方計測する。
- `--durations=10` (addopts) で遅いテストが見えるので、benchmark が紛れていないか確認できる。

cargo bench (純カーネル) と pytest-benchmark (binding 込み) の **両方** を回すのは、binding 境界 (dtype 変換 / PyArray↔ndarray コピー / GIL 解放) のオーバーヘッドを切り分けるため。純カーネルだけ速くても binding が重ければ end-to-end は速くならない。

______________________________________________________________________

## 6. `_core.pyi` を Rust surface と同期させる

`src/focus_resize/_core.pyi` は `_core` 拡張の型スタブ。Rust の `#[pymodule]` に公開した surface と **1 対 1 で手書き同期** する (pyo3 はスタブを自動生成しない)。`py.typed` があるので pyright (strict) はこのスタブを信じる。ズレると型チェックが嘘をつく。

同期の規約:

- `#[pyfunction]` を追加/改名/シグネチャ変更したら **同じ commit で** `.pyi` を更新する。`#[pyclass]` (`SamplingGrid` / `ExponentialFoveation`) を足したら対応する `class ...:` スタブを書く。
- pyo3 の型 ↔ Python スタブの対応 (target surface):
  - `PyReadonlyArray` / `PyArray` (uint8/f32/f64) → `numpy.typing.NDArray[Any]` (dtype は実行時に保持)。
  - `(f64, f64)` → `Point = tuple[float, float]`、`(usize, usize)` → `Size = tuple[int, int]` (POC の型エイリアスに合わせる)。
  - `Option<f64>` キーワード引数 → `decay_rate: float | None = None`、keyword-only は `*,` で表現。
- スタブはあくまで **拡張 `_core` の surface**。利用者向け公開 API (`focus_resize.__all__`) は `src/focus_resize/__init__.py` 側で再エクスポートして固定する。`api_contract` マーカーのテストがこの surface をピンする (testing-strategy)。
- 現状は stub の実体が `hello_from_bin` のみ。`focus_resize` / `build_sampling_grid` / `ExponentialFoveation` / `SamplingGrid` は impl フェーズで Rust surface と一緒に書き起こす。**stub だけ先に増やして Rust 実体が無い状態を作らない** (pyright は通っても import で死ぬ)。

検証: `just py-type` (= `uv run pyright`) が strict で `src/focus_resize` を見る。スタブと実体がズレると import 解決や属性アクセスで型エラーになるので、ここが同期の番人。

______________________________________________________________________

## 7. よくある落とし穴

### numpy 2.x ABI

- 本プロジェクトは `dependencies = ["numpy>=2.0"]`。rust-numpy 0.22 は numpy 2.x ABI に対応する世代なので **バージョンを下げない**。numpy 1.x の C-API を前提にしたコードを混ぜると ABI 不整合で import 時にクラッシュする。
- 配布 wheel が numpy 2.x でビルドされていれば実行時 numpy 1.x でも動く後方互換はあるが、本プロジェクトは 2.x 前提で揃える。`uv.lock` の numpy 世代を勝手に跨がない。

### abi3-py39 (stable ABI)

- `pyo3 = { ..., features = ["extension-module", "abi3-py39"] }`。`abi3-py39` で **CPython 3.9+ の stable ABI** に対して 1 つの wheel を作る (Python マイナーごとの再ビルド不要)。
- ただし `requires-python = ">=3.12"`、pyright `pythonVersion = "3.12"`、CI matrix は 3.12/3.13。**abi3 の下限 (3.9) と実サポート下限 (3.12) は別物** — abi3 は「これ以降の ABI で動く」、requires-python は「対応を約束する範囲」。混同して 3.9 向けの古い API に逃げない。
- abi3 では一部 Python C-API が使えない (limited API の制約)。pyo3 0.22 + rust-numpy 0.22 の通常経路 (`PyArray` / `#[pyfunction]` / `#[pyclass]`) はこの制約内に収まる設計なので、限定外の生 C-API を呼ばない限り問題ない。

### ndarray ↔ PyArray の変換

- 受け取り: `PyReadonlyArray::as_array()` → `ndarray::ArrayView`。**読み取り専用**。`as_array_mut` は `PyArray` (可変) からのみ。
- 返し: `numpy::PyArray::from_owned_array(py, owned)` で所有 ndarray を Python に移譲、または `to_pyarray(py)` でコピー。`from_owned_array` はゼロコピーで移譲できるので大きい出力に使う。
- ndarray 0.16 / rust-numpy 0.22 の世代を合わせる (`ndarray = "0.16"`, `numpy = "0.22"`)。**rust-numpy が内部で依存する ndarray と、自前 `ndarray` のメジャーが食い違うと型が別物になり変換できない**。Cargo がエラーにする前に世代を揃える。

### contiguous / C-order 配列

- `as_array()` で得た view は入力の memory layout をそのまま映す。Python 側は転置やスライスで **non-contiguous / F-order** を渡してくることがある。per-pixel ループや rayon の行分割は **C-order contiguous 前提** で書きがちなので、入口で contiguity を保証する。
- 定石: binding 層で `array.as_array().as_standard_layout().to_owned()` あるいは入力受領時に C-order を要求して保証する。`as_standard_layout()` は既に C-order ならコピーを避ける。pure 層は「C-order contiguous な所有 ndarray を受け取る」前提で書き、その契約を binding 層が満たす。
- POC は `image.shape[:2]` で (H, W)、`(H, W, C)` も扱う。Rust 側も 2D/3D を受け、3D のチャネル軸が最内 (C-order で連続) であることを前提にする。

### GIL + rayon safety (再掲・最重要)

- `py.allow_threads` の **クロージャ内で Python オブジェクトに触らない**。`Bound` / `Py<T>` / `PyArray` をクロージャに captured させない。必要なデータは事前に所有 ndarray (`to_owned` / `mapv`) へコピーして渡す。
- rayon 並列は **共有 immutable を読む / disjoint な領域へ書く** だけ。出力を `outer_iter_mut().into_par_iter()` で行に割れば書き込み先は重ならない。同一要素への並列書き込み・共有 mutable state は禁止。
- pure カーネルを「`&ArrayView` を取り `ArrayD` を返す純関数」に保てば `Send + Sync` は自然に満たされ、GIL も握らないので allow_threads の中で安全に rayon が回る。binding に計算を書かないルール (§0) は、この安全性を構造的に担保するためでもある。

______________________________________________________________________

## 8. チェックリスト (拡張を触り終える前に)

1. pure 層のシグネチャに pyo3 が出ていないか (出ていたら binding 層へ寄せる)。
2. dtype dispatch が uint8 / float32 / float64 を通し、未対応 dtype に `PyTypeError` を返すか。
3. 重いループが `py.allow_threads` で囲まれ、その中に Python オブジェクトが居ないか。
4. `_core.pyi` が Rust surface と一致しているか (関数名・引数・keyword-only・型エイリアス)。
5. `just build` してから `just py-test` / `just py-type` を回したか (古い `.so` を見ていないか)。
6. `Cargo.toml` に存在しない bench/test ファイルの `[[bench]]`/`[[test]]` を足していないか。
7. `just run` (format → lint → build → test → type) が緑か。
