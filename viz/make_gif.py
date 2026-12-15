"""Animated engine start (GIF) from a quasi-1-D run.

Top: the nozzle, filled with gas temperature. Bottom: pressure along the axis.

    python viz/make_gif.py results/overnight/q1d_hybrid.npz --out figures/engine_start.gif
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

BG, INK, MUTED = "#101418", "#e8eaed", "#9aa0a6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="figures/engine_start.gif")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--every", type=int, default=2, help="use every n-th saved frame")
    a = ap.parse_args()

    d = np.load(a.run)
    x, R = d["x"], d["R"]
    t, F = d["t"][::a.every], d["frames"][::a.every]
    T, p = F[:, 3], F[:, 2] / 1e5
    ny = 120
    r = np.linspace(-R.max() * 1.05, R.max() * 1.05, ny)
    inside = np.abs(r)[:, None] <= R[None, :]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4.6), dpi=90, sharex=True,
                                   gridspec_kw=dict(height_ratios=[1.25, 1]), facecolor=BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(BG)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    img = np.ma.masked_where(~inside, np.repeat(T[0][None], ny, 0))
    im = ax1.imshow(img, extent=[x[0], x[-1], r[0], r[-1]], origin="lower", aspect="auto",
                    cmap="inferno", vmin=300, vmax=4500, interpolation="bilinear")
    ax1.plot(x, R, color=INK, lw=1.5)
    ax1.plot(x, -R, color=INK, lw=1.5)
    ax1.set_yticks([])
    ax1.spines["left"].set_visible(False)
    cb = fig.colorbar(im, ax=ax1, pad=0.01, fraction=0.03)
    cb.set_label("T [K]", color=INK)
    cb.ax.tick_params(colors=MUTED)
    title = fig.suptitle("", x=0.02, ha="left", color=INK)

    (line,) = ax2.plot(x, p[0], color="#4ea1ff", lw=2)
    ax2.set_ylim(0, max(1.05 * p.max(), 10))
    ax2.set_xlim(x[0], x[-1])
    ax2.set_ylabel("pressure [bar]")
    ax2.set_xlabel("x [m]")
    ax2.grid(color="#2a3036", lw=0.6)
    ax2.axvline(0.38, color=MUTED, ls=":", lw=1)
    ax2.text(0.385, ax2.get_ylim()[1] * 0.88, "throat", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def frame(k):
        im.set_data(np.ma.masked_where(~inside, np.repeat(T[k][None], ny, 0)))
        line.set_ydata(p[k])
        title.set_text(f"CH$_4$/O$_2$ engine start (hybrid neural chemistry)   t = {t[k]*1e6:5.0f} µs")
        return im, line, title

    FuncAnimation(fig, frame, frames=len(t), blit=False).save(a.out, writer=PillowWriter(fps=a.fps))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
