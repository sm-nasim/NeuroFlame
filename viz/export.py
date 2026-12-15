"""Export quasi-1-D solver output to viz/data.js for the animation page.

    python viz/export.py results/q1d_hybrid.npz [results/q1d_exact.npz]
"""
import json
import os
import sys

import numpy as np

P_AMB = 1e5


def pack(path, max_cells=400, max_frames=240):
    d = np.load(path, allow_pickle=True)
    x, R, t, F = d["x"], d["R"], d["t"], d["frames"]   # F: (nt, fields, N)
    fields = list(d["fields"])
    i = {f: k for k, f in enumerate(fields)}
    cs = max(1, len(x) // max_cells)
    fs = max(1, len(t) // max_frames)
    A_e = np.pi * R[-1] ** 2
    rho_e, u_e, p_e = F[:, i["rho"], -1], F[:, i["u"], -1], F[:, i["p"], -1]
    thrust = rho_e * u_e * np.abs(u_e) * A_e + (p_e - P_AMB) * A_e
    ic = np.argmin(np.abs(x - 0.15))
    sel = slice(None, None, fs)
    q = lambda a, s=1.0, nd=1: np.round(a / s, nd).tolist()  # noqa: E731
    return {
        "mode": str(d["mode"]), "wall_s": float(d["wall"]), "N": int(d["N"]),
        "x": q(x[::cs], 1, 4), "R": q(R[::cs], 1, 4), "t_us": q(t[sel], 1e-6, 2),
        "T": [q(f[i["T"], ::cs], 1, 0) for f in F[sel]],
        "p": [q(f[i["p"], ::cs], 1e5, 2) for f in F[sel]],
        "Mach": [q(f[i["Mach"], ::cs], 1, 2) for f in F[sel]],
        "OH": [q(f[i["Y_OH"], ::cs], 1, 4) for f in F[sel]],
        "CH4": [q(f[i["Y_CH4"], ::cs], 1, 4) for f in F[sel]],
        "thrust_kN": q(thrust[sel], 1e3, 2), "exitMach": q(F[sel, i["Mach"], -1], 1, 2),
        "pc_bar": q(F[sel, i["p"], ic], 1e5, 1),
        "exact_cells": q(d["exact_cells"][::fs].astype(float), 1, 0),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--eval", default=os.path.join(os.path.dirname(__file__), "..", "results", "eval.json"))
    a = ap.parse_args()
    out = {"runs": [pack(p) for p in a.runs]}
    if os.path.exists(a.eval):
        out["eval"] = json.load(open(a.eval))
    dst = os.path.join(os.path.dirname(__file__), "data.js")
    with open(dst, "w") as f:
        f.write("window.SIM = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print("wrote", dst, os.path.getsize(dst) // 1024, "KB")
