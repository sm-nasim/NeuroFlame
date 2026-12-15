"""Generate (state, state after dt) pairs for the chemistry surrogate.

Constant-pressure, adiabatic 0-D reactors span the rocket-relevant envelope
(20-100 bar, T0 1000-1800 K, phi 0.5-3). States are sampled along each ignition
trajectory, randomly perturbed (so the network sees off-manifold states it will
meet inside a CFD solver), and each is advanced by DT with Cantera's CVODES.

Usage:  python data/generate.py --n-traj 600 --out data/pairs.npz
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mechanism  # noqa: E402

DT = 1e-6  # surrogate step [s]
_gas = None


def _init(rng_cfg=None):
    global _gas
    if rng_cfg:
        RANGE.update(rng_cfg)
    import cantera as ct  # noqa: F401
    _gas = mechanism.load()


def _advance(T, P, Y, dt=DT):
    import cantera as ct
    _gas.TPY = T, P, Y
    r = ct.IdealGasConstPressureReactor(_gas, clone=True, energy="on")
    net = ct.ReactorNet([r])
    net.rtol, net.atol = 1e-9, 1e-15
    net.advance(dt)
    return r.T, r.Y.copy()


RANGE = dict(pmin=20.0, pmax=100.0, tmin=1000.0, tmax=1800.0)


def trajectory(seed):
    import cantera as ct
    rng = np.random.default_rng(seed)
    P = rng.uniform(RANGE["pmin"], RANGE["pmax"]) * ct.one_atm
    T0 = rng.uniform(RANGE["tmin"], RANGE["tmax"])
    phi = np.exp(rng.uniform(np.log(0.5), np.log(3.0)))
    _gas.set_equivalence_ratio(phi, "CH4", "O2")
    _gas.TP = T0, P
    r = ct.IdealGasConstPressureReactor(_gas, clone=True)
    net = ct.ReactorNet([r])
    # integrate to well past ignition, keep every internal step
    states = []
    while net.time < 0.05 and len(states) < 20000:
        net.step()
        states.append((r.T, r.Y.copy()))
        if r.T > T0 + 500 and net.time > 0 and len(states) > 50:
            # stop ~ a few hundred steps after reaching near-equilibrium
            if abs(r.T - states[-2][0]) < 1e-3:
                break
    # subsample ~ 400 states, uniformly in temperature (keeps ignition front dense)
    Ts = np.array([s[0] for s in states])
    targets = np.linspace(Ts.min(), Ts.max(), 300)
    idx = np.unique(np.searchsorted(np.sort(Ts), targets).clip(0, len(Ts) - 1))
    order = np.argsort(Ts)
    pick = list(order[idx]) + list(rng.choice(len(states), 100))
    X, Yn = [], []
    for i in pick:
        T, Y = states[i]
        for k in range(2):  # one clean + one perturbed copy
            if k == 1:
                T = T * (1 + 0.02 * rng.standard_normal())
                Y = np.clip(Y * np.exp(0.3 * rng.standard_normal(Y.shape)), 0, None)
                Y = Y / Y.sum()
            try:
                T1, Y1 = _advance(T, P, Y)
            except Exception:
                continue
            X.append(np.concatenate([[T, P], Y]))
            Yn.append(np.concatenate([[T1, P], Y1]))
    return np.array(X), np.array(Yn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-traj", type=int, default=600)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "pairs.npz"))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--pmin", type=float, default=20.0)
    ap.add_argument("--pmax", type=float, default=100.0)
    ap.add_argument("--tmin", type=float, default=1000.0)
    ap.add_argument("--tmax", type=float, default=1800.0)
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args()
    cfg = dict(pmin=a.pmin, pmax=a.pmax, tmin=a.tmin, tmax=a.tmax)
    with Pool(a.procs, initializer=_init, initargs=(cfg,)) as pool:
        res = []
        seeds = range(a.seed0, a.seed0 + a.n_traj)
        for i, r in enumerate(pool.imap_unordered(trajectory, seeds)):
            res.append(r)
            if i % 50 == 0:
                print(f"traj {i}/{a.n_traj}", flush=True)
    X = np.concatenate([r[0] for r in res if len(r[0])])
    Y = np.concatenate([r[1] for r in res if len(r[1])])
    gas = mechanism.load()
    np.savez_compressed(a.out, x=X, y=Y, dt=DT, species=np.array(gas.species_names))
    print(f"saved {X.shape[0]} pairs -> {a.out}")


if __name__ == "__main__":
    main()
