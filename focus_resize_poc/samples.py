"""focus_resize のサンプル画像生成。

実行すると README が参照する図を ``out_dir`` に書き出す::

    python samples.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from numpy.typing import NDArray

from focus_resize import ExponentialFoveation, Point, Size, focus_resize

type RgbImage = NDArray[np.uint8]

_JP_FONT = "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"
if Path(_JP_FONT).exists():
    font_manager.fontManager.addfont(_JP_FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=_JP_FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- 合成画像
def radial_scene(size: Size, center: Point, *, with_grid: bool = True) -> RgbImage:
    """同心円(明度)＋放射スポーク(色相)。歪みが視認しやすいテスト画像。"""
    width, height = size
    cx, cy = center
    ys, xs = np.mgrid[0:height, 0:width]
    radius = np.hypot(xs - cx, ys - cy)
    angle = np.arctan2(ys - cy, xs - cx)
    rings = 0.5 + 0.5 * np.cos(radius / 18.0)
    spokes = 0.5 + 0.5 * np.cos(angle * 12.0)
    image = np.stack(
        [(rings * 255), (spokes * 255), ((1 - rings) * 200)], axis=-1
    ).astype(np.uint8)
    if with_grid:
        grid = (xs % 50 == 0) | (ys % 50 == 0)
        image[grid] = (255, 255, 255)
    return image


# ---------------------------------------------------------------- 描画補助
def show_source(
    ax: Axes, image: RgbImage, focus: Point, r: float, R: float, title: str
) -> None:
    ax.imshow(image)
    ax.add_patch(Circle(focus, r, fill=False, ec="lime", lw=1.6))
    ax.add_patch(Circle(focus, R, fill=False, ec="red", lw=1.6, ls="--"))
    ax.plot(*focus, "y+", ms=12, mew=2)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def show_panel(ax: Axes, image: RgbImage, title: str) -> None:
    ax.imshow(image)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def plot_resolution(
    ax: Axes, r: float, R: float, half_diagonal: float, label: str
) -> None:
    fov = ExponentialFoveation.filling(r, R, half_diagonal)
    out_radius = np.linspace(0, half_diagonal, 400)
    distance = fov.to_source_distance(out_radius)
    resolution = 1.0 / np.gradient(distance, out_radius)
    ax.plot(out_radius, resolution, label=label)


# ---------------------------------------------------------------- 図
def figure_mapping(out_dir: Path) -> None:
    r, R, half_diagonal = 60.0, 700.0, 362.04
    fov = ExponentialFoveation.filling(r, R, half_diagonal)
    out_radius = np.linspace(0, half_diagonal, 500)
    distance = fov.to_source_distance(out_radius)

    fig, (ax_map, ax_res) = plt.subplots(1, 2, figsize=(11, 4))
    ax_map.plot(out_radius, distance)
    ax_map.axvline(r, color="lime", ls=":")
    ax_map.axhline(R, color="red", ls=":")
    ax_map.set(
        xlabel="出力半径 ρ",
        ylabel="元画像距離 d = f(ρ)",
        title=f"逆写像 f  (β={fov.decay_rate:.4f})",
    )
    ax_map.grid(alpha=0.3)

    ax_res.plot(out_radius, 1.0 / np.gradient(distance, out_radius))
    ax_res.axvline(r, color="lime", ls=":")
    ax_res.set(
        xlabel="出力半径 ρ",
        ylabel="解像度 dρ/dd (1=等倍)",
        title="解像度プロファイル（指数減衰）",
    )
    ax_res.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "mapping.png", dpi=110)
    plt.close(fig)


def figure_demo(out_dir: Path) -> None:
    """1920x1080 → 512x512。単純縮小との比較。"""
    from PIL import Image

    size: Size = (1920, 1080)
    focus: Point = (1300, 400)
    r, R = 80.0, 820.0
    scene = radial_scene(size, (960, 540), with_grid=False)
    scene[360:420, 1260:1340] = (255, 255, 0)  # P 付近の小マーカー

    focused = focus_resize(scene, focus, r, R, (512, 512))
    naive = np.asarray(Image.fromarray(scene).resize((512, 512), Image.BILINEAR))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    show_source(axes[0], scene, focus, r, R, "元 1920x1080")
    show_panel(axes[1], naive, "単純縮小 512x512（参考）")
    show_panel(axes[2], focused, "focus_resize 512x512（P中心に拡大）")
    fig.tight_layout()
    fig.savefig(out_dir / "demo.png", dpi=110)
    plt.close(fig)


def figure_near(out_dir: Path) -> None:
    """保持半径 r と棄却半径 R が近い場合（充填モード）。"""
    size: Size = (1500, 1500)
    focus: Point = (750, 750)
    out: Size = (512, 512)
    half_diagonal = float(np.hypot((out[0] - 1) / 2, (out[1] - 1) / 2))
    scene = radial_scene(size, focus)

    configs = [
        (120.0, 900.0, "広い帯 Δ=780"),
        (300.0, 470.0, "中間 Δ=170"),
        (350.0, 378.0, "近接 Δ=28"),
        (359.0, 365.0, "極近接 Δ=6 (≒クロップ)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    flat = axes.ravel()
    show_source(
        flat[0], scene, focus, 120, 900, f"元 1500x1500, ρ_out={half_diagonal:.0f}"
    )
    for ax, (r, R, label) in zip(flat[1:5], configs):
        show_panel(
            ax,
            focus_resize(scene, focus, r, R, out),
            f"{label}\n(r={r:.0f}, R={R:.0f})",
        )
    for r, R, label in configs:
        plot_resolution(flat[5], r, R, half_diagonal, label)
    flat[5].axhline(1, color="gray", ls=":", lw=0.8)
    flat[5].set(
        xlabel="出力半径 ρ",
        ylabel="解像度 (1=等倍)",
        title="帯が狭いほど遷移が急→クロップに漸近",
    )
    flat[5].legend(fontsize=8)
    flat[5].grid(alpha=0.3)
    fig.suptitle(
        "保持半径 r と棄却半径 R が近い場合（充填モード, R>ρ_out 必須）", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(out_dir / "near.png", dpi=110)
    plt.close(fig)


def figure_inside(out_dir: Path) -> None:
    """棄却半径 R が画像内に収まる場合（範囲外0埋めなし）。"""
    size: Size = (1400, 1400)
    focus: Point = (700, 700)
    out: Size = (512, 512)
    nearest_edge = min(
        focus[0], size[0] - 1 - focus[0], focus[1], size[1] - 1 - focus[1]
    )
    scene = radial_scene(size, focus)

    configs = [
        (80.0, 520.0, "R=520（画像内, 余裕）"),
        (80.0, 690.0, "R=690（ほぼ最大≒エッジ）"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    show_source(
        axes[0],
        scene,
        focus,
        *configs[0][:2],
        f"元 1400x1400\n最近接エッジ={nearest_edge}px",
    )
    for ax, (r, R, label) in zip(axes[1:], configs):
        out_image = focus_resize(scene, focus, r, R, out)
        filled = (out_image.sum(-1) > 0).mean()
        show_panel(ax, out_image, f"{label}\n非ゼロ率={filled * 100:.1f}%（黒なし）")
    fig.suptitle(
        "棄却半径 R が画像内に収まる場合（範囲外0埋めが発生しない）", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(out_dir / "inside.png", dpi=110)
    plt.close(fig)


def figure_spotlight(out_dir: Path) -> None:
    """スポットライト: β明示・R<ρ_out → R より外を棄却。"""
    size: Size = (1000, 1000)
    focus: Point = (500, 500)
    out: Size = (512, 512)
    scene = radial_scene(size, focus)

    configs = [
        (60.0, 110.0, 0.06, "近接 r=60, R=110"),
        (60.0, 240.0, 0.02, "やや広 r=60, R=240"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    show_source(axes[0], scene, focus, *configs[0][:2], "元 1000x1000")
    for ax, (r, R, beta, label) in zip(axes[1:], configs):
        out_image = focus_resize(scene, focus, r, R, out, decay_rate=beta)
        show_panel(ax, out_image, f"{label}, β={beta}\nR より外は棄却（黒）")
    fig.suptitle("スポットライト（β明示, R<ρ_out → 周辺を棄却）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "spotlight.png", dpi=110)
    plt.close(fig)


def main(out_dir: Path = Path(".")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_mapping(out_dir)
    figure_demo(out_dir)
    figure_near(out_dir)
    figure_inside(out_dir)
    figure_spotlight(out_dir)
    print(f"saved figures to {out_dir}/")


if __name__ == "__main__":
    main()
