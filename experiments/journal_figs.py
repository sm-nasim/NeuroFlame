"""Journal-style versions of the two README figures.

    python experiments/journal_figs.py --res results/overnight
writes figures/conservation.png and figures/solver_profiles.png
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import journal_style as js  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
THROAT = 0.38


def conservation(res, out):
    e = json.load(open(os.path.join(res, "eval.json")))
    r = np.load(os.path.join(res, "rollouts.npz"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.32))

    # (a) element error, plain vs constrained
    keys = [("element_mass_error_max", "one step"), ("rollout_drift_element_max", "60-step rollout")]
    xs = np.arange(2)
    for name, off, fc, lab in [("plain", -0.19, "#bdbdbd", "plain MLP"),
                               ("constrained", 0.19, "#c0282d", "constrained (this work)")]:
        v = [max(e[name][k], 1e-17) for k, _ in keys]
        a.bar(xs + off, v, 0.36, color=fc, edgecolor="black", lw=0.6, label=lab)
    a.axhline(2.2e-16, color="black", lw=0.7, ls=":", label=r"machine precision ($2.2\times10^{-16}$)")
    a.set_yscale("log")
    a.set_ylim(1e-17, 1e5)
    a.set_xlim(-0.6, 1.6)
    a.set_xticks(xs, [l for _, l in keys])
    a.minorticks_off()
    a.tick_params(axis="x", top=False, length=0)
    a.set_ylabel(r"max. element mass error, $|\Delta z_e|$")
    a.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
    a.legend(loc="upper right", fontsize=7.5, handlelength=1.8, borderaxespad=0.3)
    js.panel(a, "(a)", -0.2, 1.1)

    # (b) a representative ignition rollout: plain drifts to the wrong flame temperature
    ex, co, pl = r["exact"], r["constrained"], r["plain"]
    j = int(np.argmax(np.abs(pl[-1] - ex[-1]) - np.abs(co[-1] - ex[-1])))
    t = np.arange(ex.shape[0])
    b.plot(t, ex[:, j], label="exact chemistry", **js.EXACT)
    b.plot(t, co[:, j], label="constrained (this work)", **js.OURS)
    b.plot(t, pl[:, j], label="plain MLP", **js.OTHER)
    b.set_xlabel(r"time step ($\Delta t = 1\ \mu$s)")
    b.set_ylabel(r"temperature, $T$ (K)")
    b.set_xlim(0, t[-1])
    b.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    js.panel(b, "(b)", -0.16, 1.1)
    fig.savefig(out)
    plt.close(fig)


def solver(res, out):
    runs = {m: np.load(os.path.join(res, f"q1d_{m}.npz")) for m in ("exact", "hybrid", "neural")}
    style = {"exact": (js.EXACT, "exact chemistry"),
             "hybrid": (js.OURS, "hybrid NN + exact (this work)"),
             "neural": (js.OTHER, "NN only")}
    times = [60e-6, 150e-6, 300e-6]
    fig, axs = plt.subplots(3, 2, figsize=(6.8, 5.6), sharex=True,
                            gridspec_kw=dict(hspace=0.08, wspace=0.26))
    letters = iter("abcdef")
    for row, ts in enumerate(times):
        for m in ("neural", "exact", "hybrid"):
            d = runs[m]
            i = int(np.argmin(np.abs(d["t"] - ts)))
            kw, lab = style[m]
            axs[row, 0].plot(d["x"], d["frames"][i, 3] / 1e3, label=lab, **kw)
            axs[row, 1].plot(d["x"], d["frames"][i, 2] / 1e5, **kw)
        axs[row, 0].set_ylim(0, 5)
        axs[row, 1].set_ylim(0, 420)
        for c in (0, 1):
            ax = axs[row, c]
            ax.axvline(THROAT, color="#9e9e9e", lw=0.6, ls=":")
            js.panel(ax, f"({next(letters)})", 0.025, 0.93)
        axs[row, 1].text(0.97, 0.93, rf"$t = {ts*1e6:.0f}\ \mu$s", transform=axs[row, 1].transAxes,
                         ha="right", va="top", fontsize=9)
        axs[row, 0].set_ylabel(r"$T$ (10$^3$ K)")
        axs[row, 1].set_ylabel(r"$p$ (bar)")
    axs[0, 1].text(THROAT + 0.01, 300, "throat", fontsize=7.5, color="#555555")
    for c in (0, 1):
        axs[2, c].set_xlabel(r"axial distance from injector, $x$ (m)")
        axs[2, c].set_xlim(0, 0.8)
    h, l = axs[0, 0].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([h[k] for k in order], [l[k] for k in order], loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 0.955))
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/overnight")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    js.apply()
    res, out = os.path.join(ROOT, a.res), os.path.join(ROOT, a.out)
    conservation(res, os.path.join(out, "conservation.png"))
    solver(res, os.path.join(out, "solver_profiles.png"))
    print("wrote", out)


if __name__ == "__main__":
    main()
