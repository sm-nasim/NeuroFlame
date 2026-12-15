"""Train the conservation-constrained ensemble surrogate on the GPU.

    python surrogate/train.py --data data/pairs.npz --steps 30000
"""
import argparse
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import neuroflame  # noqa: F401,E402  (sets XLA flags)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import mechanism  # noqa: E402
from neuroflame.model import Norm, boxcox, init_ensemble, make_step  # noqa: E402
from neuroflame.thermo import Thermo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/pairs.npz"])
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--no-project", action="store_true", help="ablation: plain MLP")
    ap.add_argument("--out", default="results/surrogate.pkl")
    ap.add_argument("--init", default=None, help="warm start from a saved model (keeps its normaliser)")
    ap.add_argument("--warmup", type=int, default=1000)
    a = ap.parse_args()

    # "file.npz*k" repeats a file k times (oversampling, e.g. active-learning pairs)
    xs, ys = [], []
    for spec in a.data:
        path, _, k = spec.partition("*")
        d = np.load(path)
        xs += [d["x"]] * int(k or 1)
        ys += [d["y"]] * int(k or 1)
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(x))
    nval = len(x) // 10
    va, tr = perm[:nval], perm[nval:]
    init = pickle.load(open(a.init, "rb")) if a.init else None
    norm = Norm(init["norm"]) if init else Norm.fit(x[tr], y[tr])
    thermo = Thermo.from_cantera(mechanism.load())
    step = make_step(norm, thermo)
    project = not a.no_project
    S = x.shape[1] - 2
    sizes = init["sizes"] if init else [S + 2] + [a.width] * a.depth + [S]

    X, Yt = jnp.asarray(x), jnp.asarray(y)

    def member_loss(p, idx):
        T, P, Y = X[idx, 0], X[idx, 1], X[idx, 2:]
        T1, Y1 = step(p, T, P, Y, project)
        b0 = boxcox(Y)
        pred = (boxcox(Y1) - b0 - norm.s["d_mu"]) / norm.s["d_sd"]
        targ = (boxcox(Yt[idx, 2:]) - b0 - norm.s["d_mu"]) / norm.s["d_sd"]
        lT = ((T1 - Yt[idx, 0]) / 100.0) ** 2
        return jnp.mean((pred - targ) ** 2) + 0.1 * jnp.mean(lT)

    sched = optax.warmup_cosine_decay_schedule(0, a.lr, min(a.warmup, max(1, a.steps // 2)), a.steps, 1e-5)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-5))
    params = (jax.tree_util.tree_map(jnp.asarray, init["params"]) if init
              else init_ensemble(jax.random.PRNGKey(0), a.members, sizes))
    ostate = jax.vmap(opt.init)(params)
    tr_j, va_j = jnp.asarray(tr), jnp.asarray(va)

    @jax.jit
    def train_step(params, ostate, key):
        # each member sees its own random batch (bootstrap-style diversity)
        idx = tr_j[jax.random.randint(key, (a.members, a.batch), 0, len(tr))]
        loss, g = jax.vmap(jax.value_and_grad(member_loss))(params, idx)
        upd, ostate = jax.vmap(opt.update)(g, ostate, params)
        return optax.apply_updates(params, upd), ostate, loss

    @jax.jit
    def val_loss(params):
        idx = va_j[:8192]
        return jax.vmap(lambda p: member_loss(p, idx))(params)

    key = jax.random.PRNGKey(1)
    t0 = time.time()
    hist = []
    for i in range(a.steps + 1):
        key, k = jax.random.split(key)
        params, ostate, loss = train_step(params, ostate, k)
        if i % 1000 == 0:
            vl = val_loss(params)
            hist.append((i, float(loss.mean()), float(vl.mean())))
            print(f"step {i:6d}  train {loss.mean():.3e}  val {vl.mean():.3e}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump({"params": jax.device_get(params), "norm": norm.state_dict(),
                     "sizes": sizes, "project": project, "hist": hist, "data": a.data,
                     "val_idx": va}, f)
    print("saved", a.out)


if __name__ == "__main__":
    main()
