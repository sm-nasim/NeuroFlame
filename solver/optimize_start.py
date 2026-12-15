"""Differentiable engine-start design: gradients through reacting CFD with neural chemistry.

Design variables: chamber fill equivalence ratio phi and fill pressure P_fill.
Objective: maximise start-up impulse (exit thrust integrated over the transient)
while keeping the peak chamber pressure below a structural limit, i.e. avoid a
damaging "hard start". Gradients come from jax.value_and_grad through the whole
simulation (flow solver + neural chemistry + projection + Newton solves), with
jax.checkpoint per macro step to bound memory. A brute-force grid scan of the
same objective validates the optimum.

    python solver/optimize_start.py --model results/overnight/surrogate_final.pkl
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.dirname(__file__))
import neuroflame  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import mechanism  # noqa: E402
from quasi1d import DT_CHEM, T_FROZEN, Gas, load_surrogate, make_rhs, nozzle_radius  # noqa: E402
from neuroflame.thermo import R_U, Thermo  # noqa: E402

P_AMB = 1e5


def build(model, N=200, t_end=4e-4, sub=2, p_lim=120e5):
    gas_ct = mechanism.load()
    th = Thermo.from_cantera(gas_ct)
    gas = Gas(th)
    sur = load_surrogate(os.path.join(ROOT, model), th)
    L = 0.80
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    Rn = nozzle_radius(x)
    A = jnp.asarray(np.pi * Rn**2)
    dAdx = jnp.asarray(np.gradient(np.pi * Rn**2, dx))
    rhs = make_rhs(gas, A, dAdx, dx)
    dt = DT_CHEM / sub
    W = th.W
    iC, iO = gas_ct.species_index("CH4"), gas_ct.species_index("O2")
    # fixed pieces of the initial condition (igniter products and ambient), from Cantera
    gas_ct.set_equivalence_ratio(1.0, "CH4", "O2"); gas_ct.TP = 1500, 20e5; gas_ct.equilibrate("HP")
    Yhot, Thot = jnp.asarray(gas_ct.Y), gas_ct.T
    gas_ct.TPX = 300, P_AMB, "H2O:2, CO2:1"
    Yamb = jnp.asarray(gas_ct.Y)
    kern, cham = jnp.asarray(x < 0.02), jnp.asarray((x >= 0.02) & (x < 0.38))
    ic = int(np.argmin(np.abs(x - 0.15)))
    A_e = float(np.pi * Rn[-1] ** 2)
    nsteps = int(round(t_end / DT_CHEM))

    def initial(phi, P):
        # differentiable fresh-mixture composition: CH4 + (2/phi) O2
        X = jnp.zeros(gas_ct.n_species).at[iC].set(1.0).at[iO].set(2.0 / phi)
        Yf = X * W / jnp.sum(X * W)
        T = jnp.where(kern, Thot, jnp.where(cham, 700.0, 300.0))
        Pc = jnp.where(kern | cham, P, P_AMB)
        Y = jnp.where(kern[:, None], Yhot, jnp.where(cham[:, None], Yf, Yamb))
        rho = Pc * gas.Wmix(Y) / (R_U * T)
        e = gas.e(T, Y)
        U = jnp.concatenate([rho[None], jnp.zeros((1, N)), (rho * e)[None], (rho[:, None] * Y).T])
        return U, T

    def chem(U, T):
        rho = jnp.sum(U[3:], 0)
        Y = (U[3:] / rho).T
        u = U[1] / rho
        e = U[2] / rho - 0.5 * u**2
        p = rho * R_U * T / gas.Wmix(Y)
        hot = T > T_FROZEN
        # "double where": cold cells get a harmless dummy state so no NaN can leak into
        # the gradient through the branch that is discarded anyway
        Ts = jnp.where(hot, T, 1500.0)
        T1, Y1, _ = sur(Ts, p, Y)
        Y1 = jnp.where(hot[:, None], Y1, Y)
        Tn = gas.T_from_e(e, Y1, jnp.where(hot, T1, T))
        return U.at[3:].set((rho[:, None] * Y1).T), Tn

    @jax.checkpoint
    def macro(carry, _):
        U, T = carry
        for _ in range(sub):
            k1, T, _ = rhs(U, T)
            U1 = U + dt * k1
            k2, T, _ = rhs(U1, T)
            U = 0.5 * (U + U1 + dt * k2)
        U, T = chem(U, T)
        rho, u, p, _, _, _, _ = gas.primitives(U, T)
        thrust = (rho[-1] * u[-1] * jnp.abs(u[-1]) + (p[-1] - P_AMB)) * A_e
        return (U, T), (thrust, p[ic], jnp.max(jnp.where(cham | kern, p, 0.0)))

    def simulate(phi, P):
        U, T = initial(phi, P)
        _, (thr, pc, pch) = jax.lax.scan(macro, (U, T), None, length=nsteps)
        return thr, pc, pch

    def unpack(z):
        return 0.5 + 2.5 * jax.nn.sigmoid(z[0]), 5e5 + 45e5 * jax.nn.sigmoid(z[1])

    I_ref = 1e3 * nsteps * DT_CHEM * 50.0   # ~50 kN over the window, for scaling

    def objective(z):
        phi, P = unpack(z)
        thr, pc, pch = simulate(phi, P)
        impulse = jnp.sum(thr) * DT_CHEM
        tau = 2e5
        p_peak = tau * jax.nn.logsumexp(pch / tau)        # smooth max over time
        pen = jax.nn.softplus((p_peak - p_lim) / 5e5) ** 2
        J = -impulse / I_ref + 0.5 * pen
        return J, dict(impulse=impulse, p_peak=p_peak, phi=phi, P=P)

    return objective, unpack, simulate, nsteps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/overnight/surrogate_final.pkl")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--t-end", type=float, default=4e-4)
    ap.add_argument("--p-lim", type=float, default=120.0)
    ap.add_argument("--out", default="results/overnight/optimize")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    objective, unpack, simulate, nsteps = build(a.model, a.N, a.t_end, p_lim=a.p_lim * 1e5)
    vg = jax.jit(jax.value_and_grad(objective, has_aux=True))
    fwd = jax.jit(objective)

    # 1) gradient check against central finite differences
    z0 = jnp.array([0.0, -0.4])   # phi ~ 1.75, P ~ 23 bar
    t0 = time.time()
    (J0, aux0), g = vg(z0)
    print(f"compile+first grad {time.time()-t0:.1f}s  J={float(J0):.4f}  grad={np.asarray(g)}", flush=True)
    h = 1e-3
    fd = [float((fwd(z0.at[i].add(h))[0] - fwd(z0.at[i].add(-h))[0]) / (2 * h)) for i in range(2)]
    print(f"finite-difference grad {fd}", flush=True)
    check = {"autodiff": np.asarray(g).tolist(), "finite_difference": fd}

    # 2) gradient-based optimisation (Adam)
    opt = optax.adam(0.15)
    st = opt.init(z0)
    z, path = z0, []
    for it in range(a.iters):
        (J, aux), g = vg(z)
        path.append(dict(it=it, J=float(J), phi=float(aux["phi"]), P_bar=float(aux["P"]) / 1e5,
                         impulse=float(aux["impulse"]), p_peak_bar=float(aux["p_peak"]) / 1e5))
        print(json.dumps(path[-1]), flush=True)
        if not np.isfinite(float(J)) or not np.all(np.isfinite(np.asarray(g))):
            print("non-finite objective/gradient; stopping"); break
        upd, st = opt.update(g, st)
        z = optax.apply_updates(z, upd)

    # 3) brute-force grid of the same objective (validation of the optimum)
    grid = []
    for zi in np.linspace(-2.5, 2.5, a.grid):
        for zj in np.linspace(-2.5, 2.5, a.grid):
            J, aux = fwd(jnp.array([zi, zj]))
            grid.append(dict(phi=float(aux["phi"]), P_bar=float(aux["P"]) / 1e5, J=float(J),
                             impulse=float(aux["impulse"]), p_peak_bar=float(aux["p_peak"]) / 1e5))
    best = min(grid, key=lambda r: r["J"])
    print("grid best", json.dumps(best), flush=True)

    # traces for the baseline and the optimum
    phi_o, P_o = unpack(z)
    tr = {}
    for name, (phi, P) in {"baseline": (1.0, 20e5), "optimum": (float(phi_o), float(P_o))}.items():
        thr, pc, pch = simulate(phi, P)
        tr[name] = dict(phi=phi, P_bar=P / 1e5, thrust_kN=(np.asarray(thr) / 1e3).tolist(),
                        p_chamber_bar=(np.asarray(pch) / 1e5).tolist())
    json.dump(dict(grad_check=check, path=path, grid=grid, grid_best=best, traces=tr, p_lim_bar=a.p_lim,
                   t_us=(np.arange(nsteps) + 1).tolist()),
              open(os.path.join(ROOT, a.out, "optimize.json"), "w"), indent=1)
    print("saved", os.path.join(a.out, "optimize.json"))


if __name__ == "__main__":
    main()
