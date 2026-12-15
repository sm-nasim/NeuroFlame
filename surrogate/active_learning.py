"""Active learning inside the CFD loop.

In hybrid mode every exact-chemistry call is a free, exactly-labelled training
pair taken from where the surrogate is least sure. Each round:
  1. run hybrid engine starts at a few training conditions, harvest those pairs
  2. warm-start retrain on base data + harvested pairs (oversampled), then a
     short multi-step fine-tune
  3. measure on a HELD-OUT condition: uncertain-cell count per step and the
     surrogate's error on the cells it flags

    python surrogate/active_learning.py --init results/overnight/surrogate_big_ro.pkl --rounds 3
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solver"))
import numpy as np  # noqa: E402

import quasi1d  # noqa: E402

PY = sys.executable
TRAIN_CONDS = [(15.0, 0.8), (30.0, 1.0), (20.0, 2.0)]   # (fill pressure bar, phi)
HELDOUT = (25.0, 1.3)


def hybrid(model, P, phi, N, t_end):
    r = quasi1d.run("hybrid", N=N, t_end=t_end, model=os.path.relpath(model, ROOT), P_ch=P * 1e5, phi=phi,
                    out=None, save_every=50)
    use = r["al_use"]                       # (steps, K)
    err = np.abs(r["al_T_nn"] - r["al_y"][..., 0])   # neural vs exact T on flagged cells
    return r, {
        "uncertain_cells_per_step": float(r["al_n_unc"].mean()),
        "exact_calls_per_step": float(use.sum(1).mean()),
        "flagged_T_err_mean_K": float(err[use].mean()) if use.any() else 0.0,
        "flagged_T_err_p95_K": float(np.percentile(err[use], 95)) if use.any() else 0.0,
        "wall_s": float(r["wall"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--N", type=int, default=400)
    ap.add_argument("--t-end", type=float, default=2e-4)
    ap.add_argument("--base-data", nargs="+", default=["data/pairs.npz", "data/pairs_hp.npz"])
    ap.add_argument("--traj", default="data/traj_big.npz")
    ap.add_argument("--outdir", default="results/overnight/al")
    ap.add_argument("--oversample", type=int, default=20)
    ap.add_argument("--train-steps", type=int, default=15000)
    ap.add_argument("--ro-steps", type=int, default=4000)
    ap.add_argument("--final", default="results/overnight/surrogate_final.pkl")
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(a.outdir, exist_ok=True)
    os.makedirs("data/al", exist_ok=True)

    model, al_files, metrics = a.init, [], []
    for r in range(a.rounds + 1):
        _, m = hybrid(model, *HELDOUT, a.N, a.t_end)
        m.update(round=r, model=model, harvested_pairs=int(sum(np.load(f)["x"].shape[0] for f in al_files)))
        metrics.append(m)
        print("HELD-OUT", json.dumps(m), flush=True)
        json.dump(metrics, open(os.path.join(a.outdir, "al_metrics.json"), "w"), indent=2)
        if r == a.rounds:
            break
        xs, ys = [], []
        for P, phi in TRAIN_CONDS:
            res, mm = hybrid(model, P, phi, a.N, a.t_end)
            use = res["al_use"].astype(bool)
            xs.append(res["al_x"][use]); ys.append(res["al_y"][use])
            print(f"  round {r} harvest P={P} phi={phi}: {use.sum()} pairs", flush=True)
        f = f"data/al/al_r{r}.npz"
        np.savez_compressed(f, x=np.concatenate(xs), y=np.concatenate(ys))
        al_files.append(f)
        new = os.path.join(a.outdir, f"model_r{r + 1}.pkl")
        subprocess.run([PY, "surrogate/train.py", "--init", model, "--steps", str(a.train_steps), "--lr", "2e-4",
                        "--warmup", "200", "--out", new + ".1step", "--data", *a.base_data,
                        *[f"{p}*{a.oversample}" for p in al_files]], check=True)
        subprocess.run([PY, "surrogate/finetune_rollout.py", "--init", new + ".1step", "--traj", a.traj,
                        "--steps", str(a.ro_steps), "--batch", "256", "--lr", "1e-4", "--curriculum", "4", "8",
                        "--out", new], check=True)
        model = new
    shutil.copy(model, a.final)
    print("final model ->", model)


if __name__ == "__main__":
    main()
