"""Interactive matplotlib explorer for :func:`focus_resize`.

Move the focus point and tweak the retention radius ``r``, the cutoff radius
``R`` and (in spotlight mode) the decay rate ``beta`` to watch the foveated
resize update live. The left panel shows the source image with the focus marker
and the ``r`` / ``R`` circles, the right panel shows the live output, and a
bottom-left panel shows the resolution profile ``drho/dd`` so you can see how the
parameters shape the falloff.

The app always exercises the real :mod:`focus_resize` library; it never
reimplements the foveation math.

Run it through ``just ui`` (which forwards extra arguments), or directly::

    uv run python examples/interactive_focus_resize.py
    uv run python examples/interactive_focus_resize.py --image photo.jpg
    uv run python examples/interactive_focus_resize.py --size 1200 1200

For a headless single-frame render (CI / smoke test, no GUI), pass ``--smoke``::

    MPLBACKEND=Agg uv run python examples/interactive_focus_resize.py \\
        --smoke /tmp/fr_ui_smoke.png
"""

from __future__ import annotations

import argparse
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.widgets import RadioButtons, Slider
from numpy.typing import NDArray

from focus_resize import ExponentialFoveation, Point, Size, focus_resize

RgbImage = NDArray[np.uint8]

# The output size is fixed by design (a size slider is out of scope); the
# half-diagonal it implies is the filling-mode target the cutoff radius must
# exceed (r < out_half_diagonal < R).
OUT_SIZE: Size = (512, 512)
OUT_HALF_DIAGONAL: float = math.hypot((OUT_SIZE[0] - 1) / 2.0, (OUT_SIZE[1] - 1) / 2.0)

# Slider ranges chosen so that valid filling configs (r < OUT_HALF_DIAGONAL < R)
# and spotlight configs (r < R) are both easy to reach with the defaults below.
R_MIN, R_MAX = 1.0, 500.0
CUTOFF_MIN, CUTOFF_MAX = 5.0, 1500.0
BETA_MIN, BETA_MAX = 1e-3, 0.2

DEFAULT_RETENTION = 80.0
DEFAULT_CUTOFF = 820.0
DEFAULT_BETA = 0.02

_DISABLED_COLOR = "0.6"
_ENABLED_COLOR = "0.2"


def radial_scene(size: Size, *, with_grid: bool = True) -> RgbImage:
    """Build a synthetic radial test scene (ported from the POC ``radial_scene``).

    Concentric brightness rings plus colored angular spokes (and optional grid
    lines) make the foveation warp easy to see. The scene is centered.

    Args:
        size: Image size ``(width, height)``.
        with_grid: Whether to overlay white grid lines every 50 px.

    Returns:
        An ``(height, width, 3)`` ``uint8`` RGB image.
    """
    width, height = size
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    ys, xs = np.mgrid[0:height, 0:width]
    radius = np.hypot(xs - cx, ys - cy)
    angle = np.arctan2(ys - cy, xs - cx)
    rings = 0.5 + 0.5 * np.cos(radius / 18.0)
    spokes = 0.5 + 0.5 * np.cos(angle * 12.0)
    image = np.stack([rings * 255, spokes * 255, (1 - rings) * 200], axis=-1).astype(
        np.uint8
    )
    if with_grid:
        grid = (xs % 50 == 0) | (ys % 50 == 0)
        image[grid] = (255, 255, 255)
    return image


def load_image(path: str) -> NDArray[np.generic]:
    """Load a real image as a numpy array, keeping its ``uint8`` dtype.

    Args:
        path: Filesystem path to an image readable by Pillow.

    Returns:
        An ``(H, W)`` or ``(H, W, C)`` ``uint8`` array.
    """
    from PIL import Image

    return np.asarray(Image.open(path))


class FoveationApp:
    """Stateful matplotlib app exploring the foveated resize parameters.

    The current parameters (focus point, retention radius, cutoff radius, decay
    rate and mode) live on the instance. :meth:`render` recomputes the resize
    and redraws every panel from that state; both the interactive widget
    callbacks and the ``--smoke`` path call it, so the compute-and-draw logic is
    independent of the GUI event loop.
    """

    def __init__(self, image: NDArray[np.generic]) -> None:
        """Initialize the app state and build the figure and widgets.

        Args:
            image: Source image ``(H, W)`` or ``(H, W, C)``, ``uint8`` dtype.
        """
        self._image = image
        height, width = image.shape[:2]
        self._focus: Point = (width / 2.0, height / 2.0)
        self._mode = "filling"

        self._fig: Figure = plt.figure(figsize=(13, 7))
        self._fig.subplots_adjust(
            left=0.05, right=0.97, top=0.93, bottom=0.30, wspace=0.18, hspace=0.35
        )
        self._ax_source = self._fig.add_subplot(2, 2, 1)
        self._ax_output = self._fig.add_subplot(2, 2, 2)
        self._ax_profile = self._fig.add_subplot(2, 2, 3)

        self._build_widgets()

    # ----------------------------------------------------------------- widgets
    def _build_widgets(self) -> None:
        """Create the sliders and the mode radio buttons."""
        ax_r = self._fig.add_axes((0.10, 0.18, 0.55, 0.03))
        ax_cutoff = self._fig.add_axes((0.10, 0.12, 0.55, 0.03))
        ax_beta = self._fig.add_axes((0.10, 0.06, 0.55, 0.03))
        ax_mode = self._fig.add_axes((0.75, 0.06, 0.18, 0.15))

        self._slider_r = Slider(
            ax_r, "retention r", R_MIN, R_MAX, valinit=DEFAULT_RETENTION
        )
        self._slider_cutoff = Slider(
            ax_cutoff, "cutoff R", CUTOFF_MIN, CUTOFF_MAX, valinit=DEFAULT_CUTOFF
        )
        self._slider_beta = Slider(
            ax_beta, "decay beta", BETA_MIN, BETA_MAX, valinit=DEFAULT_BETA
        )
        self._radio_mode = RadioButtons(ax_mode, ("filling", "spotlight"), active=0)

        self._slider_r.on_changed(self._on_param_change)
        self._slider_cutoff.on_changed(self._on_param_change)
        self._slider_beta.on_changed(self._on_param_change)
        self._radio_mode.on_clicked(self._on_mode_change)
        self._fig.canvas.mpl_connect("button_press_event", self._on_click)

        self._sync_beta_enabled()

    def _sync_beta_enabled(self) -> None:
        """Grey out and disable the beta slider while in filling mode."""
        active = self._mode == "spotlight"
        self._slider_beta.set_active(active)
        color = _ENABLED_COLOR if active else _DISABLED_COLOR
        self._slider_beta.poly.set_color(color)
        self._slider_beta.label.set_color(color)
        self._slider_beta.valtext.set_color(color)

    # --------------------------------------------------------------- callbacks
    def _on_param_change(self, _value: float) -> None:
        """Slider callback: re-render from the new slider state."""
        self.render()

    def _on_mode_change(self, label: str | None) -> None:
        """Radio callback: switch mode, toggle the beta slider, re-render."""
        if label is None:
            return
        self._mode = label
        self._sync_beta_enabled()
        self.render()

    def _on_click(self, event: MouseEvent) -> None:
        """Source-axes click: set the focus point ``P`` and re-render."""
        if event.inaxes is not self._ax_source or event.button is not MouseButton.LEFT:
            return
        if event.xdata is None or event.ydata is None:
            return
        self._focus = (float(event.xdata), float(event.ydata))
        self.render()

    # ------------------------------------------------------------------ params
    @property
    def _decay_rate(self) -> float | None:
        """The decay rate passed to the library (``None`` selects filling)."""
        if self._mode == "spotlight":
            return float(self._slider_beta.val)
        return None

    # ------------------------------------------------------------------ render
    def render(self) -> None:
        """Recompute the resize and redraw every panel from the current state.

        Invalid parameter combinations (the library's filling / spotlight
        preconditions) raise ``ValueError``; the message is shown as the output
        title and the output / profile panels are left unchanged instead of
        crashing. The source overlay is always refreshed so the circles and
        marker track the sliders even for a rejected config.
        """
        r = float(self._slider_r.val)
        cutoff = float(self._slider_cutoff.val)
        decay_rate = self._decay_rate

        self._draw_source(r, cutoff)
        try:
            output = focus_resize(
                self._image, self._focus, r, cutoff, OUT_SIZE, decay_rate=decay_rate
            )
            if decay_rate is not None:
                foveation = ExponentialFoveation(r, cutoff, decay_rate)
            else:
                foveation = ExponentialFoveation.filling(r, cutoff, OUT_HALF_DIAGONAL)
        except ValueError as error:
            self._ax_output.set_title(
                f"invalid config:\n{error}", color="firebrick", fontsize=9
            )
            self._fig.canvas.draw_idle()
            return

        self._draw_output(output)
        self._draw_profile(foveation)
        self._fig.canvas.draw_idle()

    def _draw_source(self, r: float, cutoff: float) -> None:
        """Redraw the source image with the focus marker and the r / R circles."""
        ax = self._ax_source
        ax.clear()
        ax.imshow(self._image)
        ax.add_patch(Circle(self._focus, r, fill=False, ec="lime", lw=1.6))
        ax.add_patch(Circle(self._focus, cutoff, fill=False, ec="red", lw=1.6, ls="--"))
        ax.plot(*self._focus, "y+", ms=14, mew=2)
        height, width = self._image.shape[:2]
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_title(f"source {width}x{height}  (click to set focus P)", fontsize=10)
        ax.axis("off")

    def _draw_output(self, output: NDArray[np.generic]) -> None:
        """Redraw the live focus_resize output panel."""
        ax = self._ax_output
        ax.clear()
        ax.imshow(output)
        ax.set_title(
            f"focus_resize {OUT_SIZE[0]}x{OUT_SIZE[1]}  [{self._mode}]", fontsize=10
        )
        ax.axis("off")

    def _draw_profile(self, foveation: ExponentialFoveation) -> None:
        """Redraw the resolution profile drho/dd vs output radius rho.

        The curve is the local resolution implied by the current foveation,
        computed from ``to_source_distance`` and ``numpy.gradient`` (mirroring the
        POC ``plot_resolution``). The solved/used beta is shown in the title.
        """
        ax = self._ax_profile
        ax.clear()
        out_radius = np.linspace(0.0, OUT_HALF_DIAGONAL, 400)
        distance = foveation.to_source_distance(out_radius)
        # The gradient can hit 0 where the inverse map saturates at the cutoff
        # (resolution -> inf); let those points become inf and plot as gaps.
        with np.errstate(divide="ignore"):
            resolution = 1.0 / np.gradient(distance, out_radius)
        ax.plot(out_radius, resolution, color="tab:blue")
        ax.axhline(1.0, color="gray", ls=":", lw=0.8)
        ax.axvline(foveation.retention_radius, color="lime", ls=":", lw=1.0)
        ax.set_xlabel("output radius rho")
        ax.set_ylabel("resolution drho/dd (1 = 1:1)")
        ax.set_title(
            f"resolution profile  (beta={foveation.decay_rate:.4f})", fontsize=10
        )
        ax.grid(alpha=0.3)

    # -------------------------------------------------------------------- entry
    def show(self) -> None:
        """Render the first frame and enter the interactive event loop."""
        self.render()
        plt.show()

    def save(self, path: str) -> None:
        """Render exactly one frame and write it to ``path`` (no event loop).

        Args:
            path: Output PNG path.
        """
        self.render()
        self._fig.savefig(path, dpi=110)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (excluding the program name).

    Returns:
        The parsed namespace with ``image``, ``size`` and ``smoke`` attributes.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="path to a real image (PIL-readable); default is a synthetic scene",
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        default=(1000, 1000),
        help="synthetic scene size (used only when --image is not given)",
    )
    parser.add_argument(
        "--smoke",
        type=str,
        default=None,
        metavar="PATH",
        help="render one frame to PATH (PNG) and exit, without showing the GUI",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the app and either render a smoke frame or show the GUI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success).
    """
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    if args.image is not None:
        image = load_image(args.image)
    else:
        image = radial_scene((args.size[0], args.size[1]))

    app = FoveationApp(image)
    if args.smoke is not None:
        app.save(args.smoke)
        return 0
    app.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
