"""Foveated focus resize.

フォーカス点 P の近傍を等倍で保持し、周辺へ向かって解像度を指数的に滑らかに
落としながら（カットオフ半径より外は棄却）、ターゲットサイズへ切り取る。

放射プロファイル（`ExponentialFoveation`）と画像リサンプリング（`focus_resize` /
`build_sampling_grid`）を分離してあるため、後者を使えば PyTorch の
``grid_sample`` 等にそのまま渡せる微分可能なグリッドも取り出せる。

数式
----
出力中心からの距離 ρ と、元画像のフォーカス点からの距離 d を対応づける。
局所解像度 dρ/dd を ρ≤r で 1（等倍）、それ以降 exp 減衰させると（d=r で連続＝C1接続）::

    順写像  G(d) = r + (1 - exp(-β (d - r))) / β        (d ≥ r)
    逆写像  f(ρ) = r - ln(1 - β (ρ - r)) / β            (ρ ≥ r)

リサンプリングは逆写像 f を用いた逆マッピングで行う。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

type Point = tuple[float, float]  # (x, y) ピクセル座標（x=列, y=行）
type Size = tuple[int, int]  # (width, height)
type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]


def _solve_decay_rate(
    retention_radius: float,
    cutoff_radius: float,
    target_out_radius: float,
    *,
    iterations: int = 100,
) -> float:
    """G(cutoff_radius) = target_out_radius を満たす β > 0 を二分法で求める。

    φ(β) = (1 - exp(-β·span)) / β は β について単調減少（span → 0）なので一意。
    """
    span = cutoff_radius - retention_radius
    target = target_out_radius - retention_radius
    if not 0.0 < target < span:
        raise ValueError(
            "retention_radius < target_out_radius < cutoff_radius が必要: "
            f"r={retention_radius}, target={target_out_radius}, R={cutoff_radius}"
        )

    def phi(beta: float) -> float:
        return -math.expm1(-beta * span) / beta  # (1 - exp(-β·span)) / β

    low, high = 1e-8, 1.0
    while phi(high) > target:  # φ(high) < target になるまで拡大
        high *= 2.0
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if phi(mid) > target else (low, mid)
    return 0.5 * (low + high)


@dataclass(frozen=True, slots=True)
class ExponentialFoveation:
    """指数減衰に基づく放射状フォービエーション写像（純粋な 1 次元の半径写像）。

    Attributes:
        retention_radius: 等倍を保つ半径 r [元画像px]。
        cutoff_radius:    これより外を棄却する半径 R [元画像px]。
        decay_rate:       周辺解像度の減衰率 β（大きいほど急峻に圧縮）。
    """

    retention_radius: float
    cutoff_radius: float
    decay_rate: float

    @classmethod
    def filling(
        cls,
        retention_radius: float,
        cutoff_radius: float,
        out_half_diagonal: float,
    ) -> ExponentialFoveation:
        """充填モード: R が出力の半対角線に対応する β を解いて構築する。

        出力の隅までが元画像距離 R に一致するため、出力に余白（棄却）が生じない。
        """
        decay_rate = _solve_decay_rate(
            retention_radius, cutoff_radius, out_half_diagonal
        )
        return cls(retention_radius, cutoff_radius, decay_rate)

    def to_source_distance(self, out_radius: FloatArray) -> FloatArray:
        """逆写像 f: 出力半径 ρ → 元画像でのフォーカス点からの距離 d。"""
        r, beta = self.retention_radius, self.decay_rate
        inner = np.clip(1.0 - beta * (out_radius - r), 1e-12, None)
        return np.where(out_radius <= r, out_radius, r - np.log(inner) / beta)

    def to_out_radius(self, source_distance: FloatArray) -> FloatArray:
        """順写像 G: 元画像距離 d → 出力半径 ρ（検出座標の逆変換などに使用）。"""
        r, beta = self.retention_radius, self.decay_rate
        compressed = r - np.expm1(-beta * (source_distance - r)) / beta
        return np.where(source_distance <= r, source_distance, compressed)


@dataclass(frozen=True, slots=True)
class SamplingGrid:
    """逆マッピングで得たサンプリング座標と棄却マスク。

    ``sample_x`` / ``sample_y`` は元画像のピクセル座標。``kept`` が False の画素は
    カットオフ半径より外（棄却対象）。PyTorch で使う場合は座標を [-1, 1] へ正規化し、
    ``kept`` をマスクとして掛ければよい。
    """

    sample_x: FloatArray
    sample_y: FloatArray
    kept: BoolArray
    foveation: ExponentialFoveation


def build_sampling_grid(
    focus: Point,
    retention_radius: float,
    cutoff_radius: float,
    out_size: Size,
    *,
    decay_rate: float | None = None,
) -> SamplingGrid:
    """出力グリッド各点に対応する元画像のサンプリング座標を構築する。

    Args:
        focus: フォーカス点 P=(x, y)（x=列, y=行）。
        retention_radius: 等倍保持半径 r [元画像px]。
        cutoff_radius:    棄却半径 R [元画像px]。
        out_size:         出力サイズ (width, height)。
        decay_rate:       減衰率 β。None なら充填モード（R が出力隅に対応）。
                          明示するとスポットライト的に使え、R より外は棄却される。
    """
    out_width, out_height = out_size
    center_x = (out_width - 1) / 2.0
    center_y = (out_height - 1) / 2.0
    out_half_diagonal = math.hypot(center_x, center_y)

    if decay_rate is None:
        foveation = ExponentialFoveation.filling(
            retention_radius, cutoff_radius, out_half_diagonal
        )
    else:
        if not retention_radius < cutoff_radius:
            raise ValueError(f"r < R が必要: r={retention_radius}, R={cutoff_radius}")
        foveation = ExponentialFoveation(retention_radius, cutoff_radius, decay_rate)

    rows, cols = np.mgrid[0:out_height, 0:out_width]
    offset_x = cols - center_x
    offset_y = rows - center_y
    out_radius = np.hypot(offset_x, offset_y)

    source_distance = foveation.to_source_distance(out_radius)
    kept = source_distance <= cutoff_radius + 1e-6

    # 出力オフセット → 元画像オフセットの放射スケール（中心は 0 除算回避）
    radial_scale = np.divide(
        source_distance,
        out_radius,
        out=np.zeros_like(out_radius),
        where=out_radius > 1e-12,
    )
    focus_x, focus_y = focus
    return SamplingGrid(
        sample_x=focus_x + offset_x * radial_scale,
        sample_y=focus_y + offset_y * radial_scale,
        kept=kept,
        foveation=foveation,
    )


def _bilinear_sample[Scalar: np.generic](
    image: NDArray[Scalar], sample_x: FloatArray, sample_y: FloatArray
) -> FloatArray:
    """範囲外を 0 とみなすバイリニア補間。戻り値は float64。"""
    height, width = image.shape[:2]
    has_channels = image.ndim == 3

    x0 = np.floor(sample_x).astype(np.intp)
    y0 = np.floor(sample_y).astype(np.intp)
    frac_x = sample_x - x0
    frac_y = sample_y - y0
    if has_channels:
        frac_x = frac_x[..., None]
        frac_y = frac_y[..., None]

    def tap(ix: NDArray[np.intp], iy: NDArray[np.intp]) -> FloatArray:
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        pixels = image[np.clip(iy, 0, height - 1), np.clip(ix, 0, width - 1)].astype(
            np.float64
        )
        return pixels * (inside[..., None] if has_channels else inside)

    top = tap(x0, y0) * (1.0 - frac_x) + tap(x0 + 1, y0) * frac_x
    bottom = tap(x0, y0 + 1) * (1.0 - frac_x) + tap(x0 + 1, y0 + 1) * frac_x
    return top * (1.0 - frac_y) + bottom * frac_y


def _restore_dtype[Scalar: np.generic](
    values: FloatArray, like: NDArray[Scalar]
) -> NDArray[Scalar]:
    """補間結果を入力 dtype に戻す（整数なら丸め＋飽和）。"""
    dtype = like.dtype
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(cast("Any", dtype))
        values = np.clip(np.rint(values), info.min, info.max)
    return cast("NDArray[Scalar]", values.astype(dtype))


def focus_resize[Scalar: np.generic](
    image: NDArray[Scalar],
    focus: Point,
    retention_radius: float,
    cutoff_radius: float,
    out_size: Size,
    *,
    decay_rate: float | None = None,
) -> NDArray[Scalar]:
    """P を中心に等倍保持＋周辺を滑らかに圧縮して ``out_size`` へ切り取る。

    入力 dtype を維持して返す。引数の詳細は :func:`build_sampling_grid` を参照。

    Example:
        >>> out = focus_resize(img, focus=(1300, 400), retention_radius=80,
        ...                    cutoff_radius=820, out_size=(512, 512))
    """
    grid = build_sampling_grid(
        focus, retention_radius, cutoff_radius, out_size, decay_rate=decay_rate
    )
    sampled = _bilinear_sample(image, grid.sample_x, grid.sample_y)
    sampled *= grid.kept[..., None] if sampled.ndim == 3 else grid.kept
    return _restore_dtype(sampled, image)
