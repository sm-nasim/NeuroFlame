"""README figures.   python experiments/figures.py [--res results/overnight]

Each figure is skipped if its inputs are missing, so this can run at any stage.
Colours: exact/reference = dark grey (dashed), constrained/ours = blue,
plain MLP = orange; direct labels where there are <= 4 series.
"""
import argparse
import glob
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
C = {"exact": "#3b3b3b", "constrained": "#257de0", "plain": "#f47230", "hybrid": "#257de0", "neural": "#00b894"}
SEQ = ["#9ec5f0", "#5a9ee8", "#257de0", "#164f91"]   # one hue, light -> dark (for ordered sweeps)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#999999", "lines.linewidth": 2, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("  ", name)


def label_end(ax, x, y, text):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color="#191919",
                fontsize=9, va="center")


def fig_training(res):
    pairs = [("constrained", ["surrogate_big.pkl", "surrogate.pkl"]), ("plain", ["surrogate_plain_big.pkl", "surrogate_plain.pkl"])]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    drawn = False
    for name, cands in pairs:
        f = next((os.path.join(res, c) for c in cands if os.path.exists(os.path.join(res, c))), None)
        if not f:
            continue
        h = np.array(pickle.load(open(f, "rb"))["hist"])
        ax.semilogy(h[:, 0] / 1e3, h[:, 2], color=C[name])
        label_end(ax, h[:, 0] / 1e3, h[:, 2], "constrained (ours)" if name == "constrained" else "plain MLP")
        drawn = True
    if not drawn:
        plt.close(fig); return
    ax.set_xlabel("training step [thousands]"); ax.set_ylabel("validation loss")
    ax.set_title("One-step training, same budget", loc="left", fontsize=11)
    save(fig, "training.png")


def fig_rollouts(res):
    f = os.path.join(res, "rollouts.npz")
    if not os.path.exists(f):
        return
    d = np.load(f)
    t = np.arange(d["exact"].shape[0])
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for ax, j in zip(axs, [3, 17, 40]):
        for name in ["exact", "plain", "constrained"]:
            if name in d:
                ax.plot(t, d[name][:, j], color=C[name], lw=2.5 if name == "exact" else 2,
                        ls="--" if name == "exact" else "-")
        ax.set_title(f"T0 = {d['T0'][j]:.0f} K", loc="left", fontsize=10)
        ax.set_xlabel("time [us]")
    axs[0].set_ylabel("temperature [K]")
    for name, lab in [("exact", "exact chemistry"), ("plain", "plain MLP"), ("constrained", "constrained (ours)")]:
        axs[-1].plot([], [], color=C[name], ls="--" if name == "exact" else "-", label=lab)
    axs[-1].legend(frameon=False, loc="lower right")
    fig.suptitle("Autoregressive 0-D ignition, unseen initial conditions (1 us steps)", x=0.01, ha="left", fontsize=11)
    save(fig, "rollouts.png")


def fig_conservation(res):
    f = os.path.join(res, "eval.json")
    if not os.path.exists(f):
        return
    e = json.load(open(f))
    keys = [("element_mass_error_max", "element mass\n(1 step)"), ("rollout_drift_element_max", "element drift\n(60 steps)")]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    xs = np.arange(len(keys))
    for name, off in [("plain", -0.18), ("constrained", 0.18)]:
        v = [max(e[name][k], 1e-17) for k, _ in keys]
        ax.bar(xs + off, v, 0.34, color=C[name], label="plain MLP" if name == "plain" else "constrained (ours)")
        for x_, v_ in zip(xs + off, v):
            ax.annotate(f"{v_:.0e}", (x_, v_), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
    ax.set_yscale("log"); ax.set_xticks(xs, [l for _, l in keys]); ax.set_ylabel("max abs error")
    ax.set_title("Element conservation error (lower is better)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper right"); ax.grid(axis="x", visible=False)
    save(fig, "conservation.png")


def fig_solver(res):
    runs = {m: np.load(os.path.join(res, f"q1d_{m}.npz"), allow_pickle=True) for m in ["exact", "neural", "hybrid"]
            if os.path.exists(os.path.join(res, f"q1d_{m}.npz"))}
    if not runs:
        return
    times = [60e-6, 150e-6, 300e-6]
    fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for m, d in runs.items():
        for tsel in times:
            i = np.argmin(np.abs(d["t"] - tsel))
            if abs(d["t"][i] - tsel) > 6e-6:
                continue
            kw = dict(color=C[m], ls="--" if m == "exact" else "-", lw=2.5 if m == "exact" else 1.6)
            axs[0].plot(d["x"], d["frames"][i, 3], **kw)
            axs[1].plot(d["x"], d["frames"][i, 2] / 1e5, **kw)
    for m in runs:
        axs[0].plot([], [], color=C[m], ls="--" if m == "exact" else "-", label=f"{m} chemistry")
    axs[0].legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    axs[0].set_ylabel("temperature [K]"); axs[1].set_ylabel("pressure [bar]"); axs[1].set_xlabel("x [m]")
    for ax in axs:
        ax.axvline(0.38, color="#bbbbbb", lw=1, ls=":")
    axs[1].annotate("throat", (0.38, axs[1].get_ylim()[1] * 0.9), xytext=(3, 0), textcoords="offset points", fontsize=8, color="#666666")
    axs[0].set_title("Engine start: profiles at 60, 150 and 300 us", loc="left", fontsize=11)
    save(fig, "solver_profiles.png")
    # wall-clock comparison
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    names = list(runs)
    walls = [float(runs[m]["wall"]) / max(1, len(runs[m]["exact_cells"])) * 1e3 for m in names]
    ax.barh(names, walls, color=[C[m] for m in names], height=0.5)
    for i, w in enumerate(walls):
        ax.annotate(f"{w:.0f} ms", (w, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("GPU wall time per 1 us step [ms] (log)")
    ax.set_title("Cost of a reacting-flow step, 800 cells", loc="left", fontsize=11); ax.grid(axis="y", visible=False)
    save(fig, "solver_cost.png")


def fig_active_learning(res):
    f = os.path.join(res, "al", "al_metrics.json")
    if not os.path.exists(f):
        return
    m = json.load(open(f))
    r = [x["round"] for x in m]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
    axs[0].plot(r, [x["uncertain_cells_per_step"] for x in m], "o-", color=C["constrained"], ms=6)
    axs[0].set_ylabel("uncertain cells / step"); axs[0].set_title("Exact-chemistry demand", loc="left", fontsize=10)
    axs[1].plot(r, [x["flagged_T_err_mean_K"] for x in m], "o-", color=C["constrained"], ms=6)
    axs[1].set_ylabel("mean |T_nn - T_exact| [K]"); axs[1].set_title("Surrogate error on flagged cells", loc="left", fontsize=10)
    for ax in axs:
        ax.set_xlabel("active-learning round"); ax.set_xticks(r); ax.set_ylim(bottom=0)
    fig.suptitle("Active learning inside the CFD loop (held-out engine start)", x=0.01, ha="left", fontsize=11)
    save(fig, "active_learning.png")


def fig_optimize(res):
    f = os.path.join(res, "optimize", "optimize.json")
    if not os.path.exists(f):
        return
    d = json.load(open(f))
    g = d["grid"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    phi = np.array([x["phi"] for x in g]); P = np.array([x["P_bar"] for x in g]); J = np.array([x["J"] for x in g])
    sc = axs[0].tricontourf(phi, P, J, levels=14, cmap="Blues_r")
    fig.colorbar(sc, ax=axs[0], label="objective J (lower is better)")
    path = d["path"]
    axs[0].plot([p["phi"] for p in path], [p["P_bar"] for p in path], "-", color="#191919", lw=1.2)
    axs[0].plot(path[0]["phi"], path[0]["P_bar"], "o", color="#191919", ms=6)
    axs[0].plot(path[-1]["phi"], path[-1]["P_bar"], "*", color="#f47230", ms=14, mec="#191919")
    axs[0].annotate("start", (path[0]["phi"], path[0]["P_bar"]), xytext=(5, 5), textcoords="offset points", fontsize=9)
    axs[0].annotate("gradient optimum", (path[-1]["phi"], path[-1]["P_bar"]), xytext=(6, -12), textcoords="offset points", fontsize=9)
    axs[0].set_xlabel("fill equivalence ratio phi"); axs[0].set_ylabel("fill pressure [bar]")
    axs[0].set_title("Design landscape + autodiff path", loc="left", fontsize=10); axs[0].grid(False)
    t = np.array(d["t_us"])
    for name, col, ls in [("baseline", C["exact"], "--"), ("optimum", C["constrained"], "-")]:
        tr = d["traces"][name]
        axs[1].plot(t, tr["p_chamber_bar"], color=col, ls=ls)
        label_end(axs[1], t, tr["p_chamber_bar"], f"{name} (phi={tr['phi']:.2f}, {tr['P_bar']:.0f} bar)")
    axs[1].axhline(d["p_lim_bar"], color="#ec4647", lw=1, ls=":")
    axs[1].annotate("structural limit", (t[0], d["p_lim_bar"]), xytext=(2, 3), textcoords="offset points", fontsize=8, color="#191919")
    axs[1].set_xlabel("time [us]"); axs[1].set_ylabel("peak chamber pressure [bar]")
    axs[1].set_title("Start-up pressure: baseline vs optimised", loc="left", fontsize=10)
    axs[1].set_xlim(right=t[-1] * 1.45)
    save(fig, "optimize.png")


def fig_sweep(res):
    files = sorted(glob.glob(os.path.join(res, "sweep", "q1d_P*_phi*.npz")))
    if not files:
        return
    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        p = d["frames"][:, 2]
        rows.append((float(d["P_ch"]) / 1e5, float(d["phi"]), p.max() / 1e5))
    Ps = sorted({r[0] for r in rows})
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    for k, P in enumerate(Ps):
        pts = sorted((r[1], r[2]) for r in rows if r[0] == P)
        ax.plot([a for a, _ in pts], [b for _, b in pts], "o-", color=SEQ[min(k + 1, 3)], ms=6)
        label_end(ax, [a for a, _ in pts], [b for _, b in pts], f"{P:.0f} bar fill")
    ax.set_xlabel("fill equivalence ratio phi"); ax.set_ylabel("peak pressure [bar]")
    ax.set_title("Hard-start severity vs fill conditions (hybrid CFD)", loc="left", fontsize=11)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.25)
    save(fig, "sweep.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    res = os.path.join(ROOT, ap.parse_args().res)
    os.makedirs(FIG, exist_ok=True)
    print("figures from", res)
    for f in [fig_training, fig_rollouts, fig_conservation, fig_solver, fig_active_learning, fig_optimize, fig_sweep]:
        try:
            f(res)
        except Exception as ex:  # one broken figure must not stop the others
            print("  !", f.__name__, "failed:", ex)
