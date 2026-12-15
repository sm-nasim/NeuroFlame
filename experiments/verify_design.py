"""Check the differentiable-design optimum with the trusted solver.

Re-runs the baseline and the optimised fill (phi, P) from optimize.json with the
uncertainty-gated hybrid solver at N=800 and reports start-up impulse and peak
chamber pressure, computed from the saved frames the same way as the objective.

    python experiments/verify_design.py --opt results/overnight/optimize/optimize.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def metrics(path):
    d = np.load(path)
    F, x, R, t = d["frames"], d["x"], d["R"], d["t"]
    rho, u, p = F[:, 0, -1], F[:, 1, -1], F[:, 2, -1]
    thr = (rho * u * np.abs(u) + (p - 1e5)) * np.pi * R[-1] ** 2
    return dict(impulse_Ns=float(np.trapezoid(thr, t)),
                p_peak_bar=float(F[:, 2, x < 0.38].max() / 1e5), wall_s=float(d["wall"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default="results/overnight/optimize/optimize.json")
    ap.add_argument("--model", default="results/overnight/surrogate_final.pkl")
    ap.add_argument("--t-end", type=float, default=6e-4)
    a = ap.parse_args()
    opt = json.load(open(os.path.join(ROOT, a.opt)))
    out = {}
    for name in ("baseline", "optimum"):
        tr = opt["traces"][name]
        f = os.path.join(ROOT, os.path.dirname(a.opt), f"verify_{name}.npz")
        subprocess.run([sys.executable, os.path.join(ROOT, "solver", "quasi1d.py"), "--mode", "hybrid",
                        "--N", "800", "--t-end", str(a.t_end), "--model", a.model,
                        "--p-ch", str(tr["P_bar"]), "--phi", str(tr["phi"]), "--out", f], check=True)
        out[name] = dict(phi=tr["phi"], P_bar=tr["P_bar"], **metrics(f))
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(os.path.join(ROOT, os.path.dirname(a.opt), "verify.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
