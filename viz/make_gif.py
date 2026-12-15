"""Animated engine start (GIF) from a quasi-1-D run, in journal figure style.

(a) Temperature in the nozzle, drawn as a body of revolution (r = +-R(x)).
(b) Axial pressure, with the exact-chemistry run for comparison if given.

    python viz/make_gif.py results/overnight/q1d_hybrid.npz --ref results/overnight/q1d_exact.npz
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import journal_style as js  # noqa: E402

THROAT = 0.38


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ref", default=None, help="exact-chemistry run to overlay in (b)")
    ap.add_argument("--out", default="figures/engine_start.gif")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--every", type=int, default=3, help="use every n-th saved frame")
    a = ap.parse_args()

    js.apply()
    plt.rcParams.update({"savefig.bbox": None, "font.size": 10, "axes.labelsize": 10})
    d = np.load(a.run)
    x, R = d["x"], d["R"]
    t, F = d["t"][::a.every], d["frames"][::a.every]
    T, p = F[:, 3], F[:, 2] / 1e5
    ref = np.load(a.ref)["frames"][::a.every, 2] / 1e5 if a.ref else None

    ny = 200
    rmax = 0.18
    r = np.linspace(-rmax, rmax, ny)
    outside = np.abs(r)[:, None] > R[None, :]

    fig = plt.figure(figsize=(7.2, 4.6), dpi=84)
    ax1 = fig.add_axes([0.10, 0.50, 0.76, 0.40])
    cax = fig.add_axes([0.875, 0.50, 0.018, 0.40])
    ax2 = fig.add_axes([0.10, 0.11, 0.76, 0.30], sharex=ax1)

    field = lambda k: np.ma.masked_where(outside, np.repeat(T[k][None], ny, 0))  # noqa: E731
    im = ax1.imshow(field(0), extent=[x[0], x[-1], -rmax, rmax], origin="lower", aspect="auto",
                    cmap="inferno", vmin=300, vmax=4500, interpolation="nearest")
    ax1.plot(x, R, "k", lw=1.0)
    ax1.plot(x, -R, "k", lw=1.0)
    ax1.set_ylim(-rmax, rmax)
    ax1.set_ylabel(r"$r$ (m)")
    ax1.tick_params(labelbottom=False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$T$ (K)")
    cb.outline.set_linewidth(0.7)
    cb.ax.tick_params(direction="in", which="both")
    js.panel(ax1, "(a)", -0.115, 1.06)
    stamp = ax1.text(1.0, 1.035, "", transform=ax1.transAxes, ha="right", va="bottom")

    if ref is not None:
        (lref,) = ax2.plot(x, ref[0], label="exact chemistry", **js.EXACT)
    (line,) = ax2.plot(x, p[0], label="hybrid NN + exact", **js.OURS)
    ax2.set_ylim(0, 420)
    ax2.set_xlim(0, 0.8)
    ax2.set_ylabel(r"$p$ (bar)")
    ax2.set_xlabel(r"axial distance from injector, $x$ (m)")
    for ax in (ax1, ax2):
        ax.axvline(THROAT, color="#9e9e9e", lw=0.6, ls=":")
    ax2.text(THROAT + 0.008, 380, "throat", fontsize=8, color="#555555", va="top")
    ax2.legend(loc="upper right")
    js.panel(ax2, "(b)", -0.115, 1.12)

    def frame(k):
        im.set_data(field(k))
        line.set_ydata(p[k])
        if ref is not None:
            lref.set_ydata(ref[min(k, len(ref) - 1)])
        stamp.set_text(rf"$t = {t[k]*1e6:.0f}\ \mu$s")
        return im, line

    FuncAnimation(fig, frame, frames=len(t), blit=False).save(a.out, writer=PillowWriter(fps=a.fps))
    compact(a.out, a.fps)
    print("wrote", a.out)


def compact(path, fps):
    """Re-save with one shared palette and no dithering: much smaller, cleaner GIF."""
    from PIL import Image, ImageSequence
    frames = [f.convert("RGB") for f in ImageSequence.Iterator(Image.open(path))]
    pal = frames[len(frames) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True)


if __name__ == "__main__":
    main()
