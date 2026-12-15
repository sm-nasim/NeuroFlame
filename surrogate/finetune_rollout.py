"""Multi-step (unrolled) fine-tuning of the surrogate ensemble.

The network is applied autoregressively for U steps on its own outputs
(lax.scan), and the loss over the whole window is back-propagated through the
projection and the Newton temperature solve. A curriculum grows U from 2 to 8.

    python surrogate/finetune_rollout.py --init results/surrogate.pkl --out results/surrogate_ro.pkl
"""
import argparse
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import neuroflame  # noqa: F401,E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import mechanism  # noqa: E402
from neuroflame.model import Norm, boxcox, make_step  # noqa: E402
from neuroflame.thermo import Thermo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="results/surrogate.pkl")
    ap.add_argument("--traj", default="data/traj.npz")
    ap.add_argument("--out", default="results/surrogate_ro.pkl")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--curriculum", type=int, nargs="+", default=[2, 4, 8], help="unroll lengths")
    a = ap.parse_args()

    with open(a.init, "rb") as f:
        m = pickle.load(f)
    norm = Norm(m["norm"])
    thermo = Thermo.from_cantera(mechanism.load())
    step = make_step(norm, thermo)
    project = m["project"]
    params = jax.tree_util.tree_map(jnp.asarray, m["params"])
    M = jax.tree_util.tree_leaves(params)[0].shape[0]

    seq = np.load(a.traj)["seq"]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(seq))
    nval = len(seq) // 10
    S_tr, S_va = jnp.asarray(seq[perm[nval:]]), jnp.asarray(seq[perm[:nval]])
    K = seq.shape[1] - 1

    def rollout_loss(p, s0, target):
        """s0: (B, 2+S); target: (B, U, 2+S)."""
        P = s0[:, 1]

        def body(carry, tgt):
            T, Y = carry
            T1, Y1 = step(p, T, P, Y, project)
            b0 = boxcox(tgt[:, 2:])
            e = ((boxcox(Y1) - b0) / norm.s["d_sd"]) ** 2
            eT = ((T1 - tgt[:, 0]) / 100.0) ** 2
            return (T1, Y1), jnp.mean(e) + 0.1 * jnp.mean(eT)

        _, losses = jax.lax.scan(body, (s0[:, 0], s0[:, 2:]), jnp.swapaxes(target, 0, 1))
        return jnp.mean(losses)

    def batch_windows(data, key, U):
        k1, k2 = jax.random.split(key)
        i = jax.random.randint(k1, (M, a.batch), 0, data.shape[0])
        t = jax.random.randint(k2, (M, a.batch), 0, K - U + 1)
        win = jax.vmap(jax.vmap(lambda ii, tt: jax.lax.dynamic_slice_in_dim(data[ii], tt, U + 1, 0)))(i, t)
        return win[:, :, 0], win[:, :, 1:]

    sched = optax.cosine_decay_schedule(a.lr, a.steps, 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-5))
    ostate = jax.vmap(opt.init)(params)

    def make_train(U):
        @jax.jit
        def train(params, ostate, key):
            s0, tg = batch_windows(S_tr, key, U)
            loss, g = jax.vmap(jax.value_and_grad(rollout_loss))(params, s0, tg)
            upd, ostate = jax.vmap(opt.update)(g, ostate, params)
            return optax.apply_updates(params, upd), ostate, loss
        return train

    @jax.jit
    def val32(params):
        # full-length rollout error on held-out trajectories
        s0, tg = S_va[:1024, 0], S_va[:1024, 1:33]
        return jax.vmap(lambda p: rollout_loss(p, s0, tg))(params)

    curriculum = a.curriculum
    key = jax.random.PRNGKey(3)
    t0 = time.time()
    print(f"start  val(32-step) {val32(params).mean():.3e}", flush=True)
    hist = []
    for ci, U in enumerate(curriculum):
        train = make_train(U)
        n = a.steps // len(curriculum)
        for i in range(n):
            key, k = jax.random.split(key)
            params, ostate, loss = train(params, ostate, k)
            if i % 1000 == 0 or i == n - 1:
                v = float(val32(params).mean())
                hist.append((U, i, float(loss.mean()), v))
                print(f"U={U} step {i:5d}  train {loss.mean():.3e}  val(32-step) {v:.3e}  "
                      f"({time.time() - t0:.0f}s)", flush=True)

    m = dict(m, params=jax.device_get(params), rollout_hist=hist)
    with open(a.out, "wb") as f:
        pickle.dump(m, f)
    print("saved", a.out)


if __name__ == "__main__":
    main()
