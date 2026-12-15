"""Evaluate constrained vs plain surrogate: one-step error, conservation,
autoregressive ignition rollouts against exact GPU kinetics, and throughput.

    python experiments/eval_surrogate.py
"""
import json
import os
import pickle
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
import neuroflame  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import cantera as ct  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import mechanism  # noqa: E402
from neuroflame.kinetics import Kinetics  # noqa: E402
from neuroflame.model import Norm, ensemble_step, make_step  # noqa: E402
from neuroflame.thermo import Thermo  # noqa: E402

gas = mechanism.load()
thermo = Thermo.from_cantera(gas)
kin = Kinetics.from_cantera(gas)
DT = 1e-6


def load(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        m = pickle.load(f)
    norm = Norm(m["norm"])
    f = ensemble_step(make_step(norm, thermo), thermo)
    params = jax.tree_util.tree_map(jnp.asarray, m["params"])
    return lambda T, P, Y: f(params, T, P, Y, project=m["project"]), m


import argparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["constrained=results/surrogate.pkl", "plain=results/surrogate_plain.pkl"],
                help="name=path pairs; the first is used for the speed test")
ap.add_argument("--out", default="results")
args = ap.parse_args()
models = {kv.split("=")[0]: load(kv.split("=")[1]) for kv in args.models}
first = next(iter(models))
# held-out pairs from exactly the files the first model was trained on
files = models[first][1].get("data", ["data/pairs.npz"])
Xs, Ys = [], []
for spec in files:   # same "file*k" convention as train.py, so val indices line up
    path, _, k = spec.partition("*")
    d = np.load(os.path.join(ROOT, path))
    Xs += [d["x"]] * int(k or 1); Ys += [d["y"]] * int(k or 1)
X_all = np.concatenate(Xs); Y_all = np.concatenate(Ys)
va = models[first][1]["val_idx"][:20000]
x, y = jnp.asarray(X_all[va]), jnp.asarray(Y_all[va])
T, P, Y = x[:, 0], x[:, 1], x[:, 2:]
z0 = Y @ thermo.A.T
h0 = thermo.h_mix(T, Y)

report = {}
for name, (f, _) in models.items():
    T1, Y1, sdT = f(T, P, Y)
    r = {
        "one_step_T_MAE_K": float(jnp.abs(T1 - y[:, 0]).mean()),
        "one_step_Y_MAE_major": float(jnp.abs(Y1 - y[:, 2:])[:, [gas.species_index(s) for s in
                                      ("CH4", "O2", "H2O", "CO2", "CO", "H2", "OH")]].mean()),
        "element_mass_error_max": float(jnp.abs(Y1 @ thermo.A.T - z0).max()),
        "sumY_error_max": float(jnp.abs(Y1.sum(1) - 1).max()),
        "enthalpy_rel_error_max": float(jnp.abs((thermo.h_mix(T1, Y1) - h0) / (jnp.abs(h0) + 1e5)).max()),
        "negative_Y_count": int((Y1 < 0).sum()),
        "uncertainty_vs_error_corr": float(np.corrcoef(np.asarray(sdT), np.asarray(jnp.abs(T1 - y[:, 0])))[0, 1]),
    }
    report[name] = r

# ---- autoregressive ignition rollouts (unseen initial conditions) ---------
rng = np.random.default_rng(123)
cases = [(rng.uniform(1300, 1750), rng.uniform(25, 95) * ct.one_atm, np.exp(rng.uniform(np.log(.6), np.log(2.8))))
         for _ in range(64)]
Y0 = []
for T0, P0, phi in cases:
    gas.set_equivalence_ratio(phi, "CH4", "O2")
    Y0.append(gas.Y.copy())
T0 = jnp.array([c[0] for c in cases]); P0 = jnp.array([c[1] for c in cases]); Y0 = jnp.array(Y0)
NSTEP = 60
exact = jax.jit(jax.vmap(lambda T, P, Y: kin.advance(T, P, Y, DT)))
Te, Ye = T0, Y0
traj = {"exact": [np.asarray(T0)]}
for _ in range(NSTEP):
    Te, Ye, _ = exact(Te, P0, Ye)
    traj["exact"].append(np.asarray(Te))
for name, (f, _) in models.items():
    Tn, Yn = T0, Y0
    traj[name] = [np.asarray(T0)]
    for _ in range(NSTEP):
        Tn, Yn, _ = f(Tn, P0, Yn)
        traj[name].append(np.asarray(Tn))
    Hn, He = np.array(traj[name]), np.array(traj["exact"])
    ig = lambda H: np.argmax(H > T0[None] + 400, 0)  # noqa: E731
    report[name]["rollout_T_RMSE_K"] = float(np.sqrt(((Hn - He) ** 2).mean()))
    report[name]["rollout_final_T_err_K"] = float(np.abs(Hn[-1] - He[-1]).mean())
    report[name]["rollout_ignition_step_err_mean"] = float(np.abs(ig(Hn) - ig(He)).mean())
    report[name]["rollout_drift_element_max"] = float(jnp.abs(Yn @ thermo.A.T - Y0 @ thermo.A.T).max())
os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
np.savez(os.path.join(ROOT, args.out, "rollouts.npz"), T0=np.asarray(T0), **{k: np.array(v) for k, v in traj.items()})

# ---- throughput -----------------------------------------------------------
B = 2048
Tb, Pb, Yb = T[:B], P[:B], Y[:B]
jax.block_until_ready(exact(Tb, Pb, Yb))
t0 = time.time(); jax.block_until_ready(exact(Tb, Pb, Yb)); t_exact = time.time() - t0
f = models[first][0]
jax.block_until_ready(f(Tb, Pb, Yb))
t0 = time.time()
for _ in range(10):
    jax.block_until_ready(f(Tb, Pb, Yb))
t_nn = (time.time() - t0) / 10
report["speed"] = {"batch": B, "exact_gpu_s": t_exact, "neural_gpu_s": t_nn, "speedup": t_exact / t_nn}

print(json.dumps(report, indent=2))
with open(os.path.join(ROOT, args.out, "eval.json"), "w") as fh:
    json.dump(report, fh, indent=2)
