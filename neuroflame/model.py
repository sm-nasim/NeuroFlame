"""Conservation-constrained neural chemistry surrogate.

Pipeline for one step of size DT at constant pressure:

    (T, P, Y) --Box-Cox--> features --MLP ensemble--> d(BC(Y)) --inverse--> Y_raw
        --element projection--> Y (exact C/H/O mass, sum Y = 1)
        --Newton on h(T,Y) = h0--> T (exact energy)

Novel pieces:
  * The projection is an entropy (KL) projection, Y' = Y exp(-A^T lam): exact
    element conservation and positivity by construction; differentiable and
    used *inside* training (a hard constraint, not a penalty).
  * Temperature is never predicted: it follows from enthalpy conservation.
  * An ensemble of M networks is trained in one vmapped program; its spread is
    the per-cell uncertainty used for hybrid exact/neural integration.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

LAM = 0.1  # Box-Cox exponent
FLOOR = 1e-14  # keeps d/dY (Y^LAM) finite at Y = 0


def boxcox(Y):
    return ((jnp.clip(Y, 0.0, None) + FLOOR) ** LAM - 1.0) / LAM


def inv_boxcox(b):
    # Y lies in [0, 1], so LAM*b + 1 lies in [FLOOR^LAM, (1+FLOOR)^LAM]; clipping both ends
    # also stops float32 overflow when an unrolled network predicts a wild step
    return jnp.clip(jnp.clip(LAM * b + 1.0, FLOOR ** LAM, (1.0 + FLOOR) ** LAM) ** (1.0 / LAM) - FLOOR, 0.0, 1.0)


# ----------------------------------------------------------------- MLP ----
def init_mlp(key, sizes):
    params = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        w = jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / m)
        if i == len(sizes) - 2:
            w = w * 0.01  # start near "no reaction"
        params.append({"w": w, "b": jnp.zeros(n)})
    return params


def mlp(params, x):
    h = x
    for i, layer in enumerate(params):
        z = h @ layer["w"] + layer["b"]
        if i < len(params) - 1:
            z = jax.nn.gelu(z)
            if z.shape == h.shape:  # residual on equal-width hidden layers
                z = z + h
        h = z
    return h


def init_ensemble(key, n_members, sizes):
    keys = jax.random.split(key, n_members)
    return jax.vmap(lambda k: init_mlp(k, sizes))(keys)


# ---------------------------------------------------------- constraint ----
def project_elements(Y, z0, A, iters=24, reg=1e-20):
    """Entropy (KL) projection onto the element-conservation manifold.

    Finds the state closest to the network output Y in relative entropy,
        min_Y'  sum_k Y'_k log(Y'_k / Y_k)   s.t.  A @ Y' = z0,
    whose solution is Y' = Y * exp(-A^T lam). The E (= 3) multipliers lam are
    found by Newton's method. Positivity holds by construction (no clipping),
    so C/H/O mass is exact even when the network is far off; sum(Y') = 1
    follows because every column of A sums to 1. Fully differentiable.
    """
    # a tiny floor keeps every element reachable by a multiplicative correction
    # (if the network zeroes all species carrying an element, lam would diverge)
    Y = jnp.clip(Y, 0.0, None) + 1e-10
    # cheap warm start: unit total mass (KL step for the sum constraint alone)
    Y = Y / jnp.sum(Y, -1, keepdims=True)
    E = A.shape[0]
    lam = jnp.zeros(Y.shape[:-1] + (E,), Y.dtype)
    eye = jnp.eye(E, dtype=Y.dtype)
    for _ in range(iters):
        y = Y * jnp.exp(-jnp.einsum("es,...e->...s", A, lam))
        g = jnp.einsum("es,...s->...e", A, y) - z0
        M = jnp.einsum("es,...s,fs->...ef", A, y, A) + reg * eye
        d = jnp.linalg.solve(M, g[..., None])[..., 0]
        # damp so no species changes by more than a factor e^6 per iteration (the dual is
        # convex, so Newton is well behaved; the cap only guards exp overflow)
        step = jnp.max(jnp.abs(jnp.einsum("es,...e->...s", A, d)), -1, keepdims=True)
        # |lam| <= 75 keeps exp() finite even in float32 (e^75 ~ 4e32 < 3e38, and Y <= 1)
        lam = jnp.clip(lam + d * jnp.minimum(1.0, 6.0 / (step + 1e-30)), -75.0, 75.0)
    return Y * jnp.exp(-jnp.einsum("es,...e->...s", A, lam))


# --------------------------------------------------------- normaliser ----
class Norm:
    """Feature/target statistics; stored as plain arrays for jit."""

    def __init__(self, stats):
        self.s = {k: jnp.asarray(v) for k, v in stats.items()}

    @staticmethod
    def fit(x, y):
        T, P, Y = x[:, 0], x[:, 1], x[:, 2:]
        b0, b1 = np.asarray(boxcox(Y)), np.asarray(boxcox(y[:, 2:]))
        d = b1 - b0
        return Norm(dict(
            T_mu=T.mean(), T_sd=T.std(), lP_mu=np.log(P).mean(), lP_sd=np.log(P).std() + 1e-6,
            b_mu=b0.mean(0), b_sd=b0.std(0) + 1e-6, d_mu=d.mean(0), d_sd=d.std(0) + 1e-6,
        ))

    def features(self, T, P, b):
        s = self.s
        return jnp.concatenate([((T - s["T_mu"]) / s["T_sd"])[..., None],
                                ((jnp.log(P) - s["lP_mu"]) / s["lP_sd"])[..., None],
                                (b - s["b_mu"]) / s["b_sd"]], -1)

    def state_dict(self):
        return {k: np.asarray(v) for k, v in self.s.items()}


# ------------------------------------------------------------ the step ----
def make_step(norm, thermo):
    """Return f(params_one_member, T, P, Y) -> (T1, Y1). Works on any batch shape."""
    A = thermo.A

    def step(params, T, P, Y, project=True):
        b = boxcox(Y)
        d = mlp(params, norm.features(T, P, b)) * norm.s["d_sd"] + norm.s["d_mu"]
        Y1 = inv_boxcox(b + d)
        if project:
            z0 = jnp.einsum("es,...s->...e", A, Y)
            Y1 = project_elements(Y1, z0, A)
        else:
            # same tiny floor as the projection, so an all-zero output cannot give 0/0
            Y1 = Y1 + 1e-10
            Y1 = Y1 / jnp.sum(Y1, -1, keepdims=True)
        h0 = thermo.h_mix(T, Y)
        T1 = thermo.T_from_h(h0, Y1, T)
        return T1, Y1

    return step


def ensemble_step(step, thermo):
    """vmap over the leading member axis of params -> mean prediction + spread.

    The member-mean of projected Y still satisfies the (linear) element
    constraint; T is re-solved from the conserved enthalpy for the mean Y, so
    energy stays exact too. The member spread of T is the uncertainty signal.
    """
    @partial(jax.jit, static_argnames="project")
    def f(eparams, T, P, Y, project=True):
        T1, Y1 = jax.vmap(lambda p: step(p, T, P, Y, project))(eparams)
        Ym = Y1.mean(0)
        Tm = thermo.T_from_h(thermo.h_mix(T, Y), Ym, T1.mean(0))
        return Tm, Ym, T1.std(0)
    return f
