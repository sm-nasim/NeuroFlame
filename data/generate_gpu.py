"""GPU trajectory generation with the exact JAX kinetics (no Cantera in the loop).

Produces sequences (state_0 ... state_K) at DT spacing for multi-step
(rollout) training. Half the starts are fresh CH4/O2 mixtures, half are states
sampled from the Cantera dataset (covers the whole composition manifold).

    python data/generate_gpu.py --n 8192 --k 32
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import neuroflame  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import cantera as ct  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import mechanism  # noqa: E402
from neuroflame.kinetics import Kinetics  # noqa: E402

DT = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "traj.npz"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pairs", nargs="+", default=["pairs.npz"], help="files (in data/) to draw start states from")
    a = ap.parse_args()

    gas = mechanism.load()
    kin = Kinetics.from_cantera(gas)
    rng = np.random.default_rng(a.seed)
    nf = a.n // 2
    T0 = rng.uniform(1250, 1850, nf)
    P0 = rng.uniform(20, 300, nf) * ct.one_atm
    Y0 = []
    for phi in np.exp(rng.uniform(np.log(0.5), np.log(3.0), nf)):
        gas.set_equivalence_ratio(phi, "CH4", "O2")
        Y0.append(gas.Y.copy())
    pairs = np.concatenate([np.load(os.path.join(os.path.dirname(__file__), f))["x"] for f in a.pairs])
    pairs = pairs[np.abs(np.log(pairs[:, 2:].sum(1))) < 1e-6]  # well-formed states only
    pick = pairs[rng.choice(len(pairs), a.n - nf, replace=False)]
    T0 = np.concatenate([T0, pick[:, 0]])
    P0 = np.concatenate([P0, pick[:, 1]])
    Y0 = np.concatenate([np.array(Y0), pick[:, 2:]])

    adv = jax.jit(jax.vmap(lambda T, P, Y: kin.advance(T, P, Y, DT)))
    seq = np.zeros((a.n, a.k + 1, 2 + gas.n_species))
    t0 = time.time()
    for s in range(0, a.n, a.chunk):
        sl = slice(s, s + a.chunk)
        T, P, Y = jnp.asarray(T0[sl]), jnp.asarray(P0[sl]), jnp.asarray(Y0[sl])
        seq[sl, 0, 0], seq[sl, :, 1], seq[sl, 0, 2:] = T0[sl], P0[sl, None], Y0[sl]
        for k in range(a.k):
            T, Y, _ = adv(T, P, Y)
            seq[sl, k + 1, 0], seq[sl, k + 1, 2:] = np.asarray(T), np.asarray(Y)
            if k % 4 == 0:
                print(f"  chunk {s // a.chunk} step {k}/{a.k}  ({time.time() - t0:.0f}s)", flush=True)
        print(f"{s + a.chunk}/{a.n} trajectories  ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(a.out, seq=seq.astype(np.float32), dt=DT)
    print("saved", a.out, seq.shape)


if __name__ == "__main__":
    main()
