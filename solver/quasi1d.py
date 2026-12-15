"""Quasi-1-D reacting compressible flow in a rocket chamber + bell nozzle (JAX/GPU).

Conserved variables per cell, multiplied by area A(x):
    U = [rho, rho*u, E, rho*Y_1 .. rho*Y_S]
Flow: MUSCL (minmod) reconstruction + Rusanov flux, p dA/dx source, SSP-RK2.
Chemistry: operator-split every DT_CHEM = 1 us. Each cell keeps rho and E
(constant volume), the chemistry model updates Y, T follows from internal energy.
So mass, element and energy conservation of the CFD is independent of the
chemistry model's accuracy.

Chemistry modes:
  exact   JAX ROS2 stiff integrator on every hot cell
  neural  conservation-constrained ensemble surrogate
  hybrid  neural everywhere, exact on the K most uncertain cells (ensemble spread)

    python solver/quasi1d.py --mode hybrid --t-end 1e-3
"""
import argparse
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
from neuroflame.thermo import R_U, Thermo  # noqa: E402

DT_CHEM = 1e-6
T_FROZEN = 900.0  # below this CH4/O2 chemistry is negligible over 1 us


# ------------------------------------------------------------ geometry ----
def nozzle_radius(x):
    """Chamber (0-0.30 m, R=0.10) -> throat (0.38 m, R=0.04) -> bell exit (0.80 m, R=0.16)."""
    xc, xt, xe = 0.30, 0.38, 0.80
    Rc, Rt, Re = 0.10, 0.04, 0.16
    conv = Rt + (Rc - Rt) * 0.5 * (1 + np.cos(np.pi * (x - xc) / (xt - xc)))
    s = (x - xt) / (xe - xt)
    bell = Rt + (Re - Rt) * (1.6 * s - 0.6 * s**2)  # parabolic bell, steep then flattening
    return np.where(x < xc, Rc, np.where(x < xt, conv, bell))


# --------------------------------------------------------- thermo bits ----
class Gas:
    def __init__(self, thermo):
        self.th = thermo

    def Wmix(self, Y):
        return 1.0 / jnp.sum(Y / self.th.W, -1)

    def e(self, T, Y):
        return self.th.h_mix(T, Y) - R_U * T / self.Wmix(Y)

    def cv(self, T, Y):
        return self.th.cp_mix(T, Y) - R_U / self.Wmix(Y)

    def T_from_e(self, e, Y, Tg, iters=6):
        def body(T, _):
            return jnp.clip(T - (self.e(T, Y) - e) / self.cv(T, Y), 150.0, 6000.0), None
        return jax.lax.scan(body, Tg, None, length=iters)[0]

    def primitives(self, U, Tg):
        rho = jnp.sum(U[3:], 0)
        Y = jnp.clip(U[3:] / rho, 0.0, 1.0).T          # (N, S)
        u = U[1] / rho
        e = U[2] / rho - 0.5 * u**2
        T = self.T_from_e(e, Y, Tg)
        p = rho * R_U * T / self.Wmix(Y)
        cp = self.th.cp_mix(T, Y)
        gam = cp / (cp - R_U / self.Wmix(Y))
        c = jnp.sqrt(gam * p / rho)
        return rho, u, p, T, Y, c, e


# ---------------------------------------------------------------- flux ----
def minmod(a, b):
    return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)


def make_rhs(gas, A, dAdx, dx):
    """d(U*A)/dt for conserved vars per unit length (U without area)."""

    def rhs(U, Tg):
        rho, u, p, T, Y, c, _ = gas.primitives(U, Tg)
        W = jnp.concatenate([rho[None], u[None], p[None], Y.T], 0)  # primitive (3+S, N)
        # ghost cells: wall at left (reflect u), extrapolate at right (supersonic/outflow)
        Wl = W[:, :1] * jnp.array([1, -1, 1] + [1] * Y.shape[1])[:, None]
        Wg = jnp.concatenate([Wl, Wl, W, W[:, -1:], W[:, -1:]], 1)
        d = minmod(Wg[:, 1:-1] - Wg[:, :-2], Wg[:, 2:] - Wg[:, 1:-1])   # (.., N+2)
        L = (Wg[:, 1:-1] + 0.5 * d)[:, :-1]   # left state at faces i+1/2, faces 0..N
        R = (Wg[:, 1:-1] - 0.5 * d)[:, 1:]

        def flux(Wf):
            r, uu, pp, Yf = Wf[0], Wf[1], Wf[2], Wf[3:].T
            Tf = pp * gas.Wmix(Yf) / (r * R_U)
            ef = gas.e(Tf, Yf)
            Ef = r * (ef + 0.5 * uu**2)
            cp = gas.th.cp_mix(Tf, Yf)
            gm = cp / (cp - R_U / gas.Wmix(Yf))
            cf = jnp.sqrt(gm * pp / r)
            Uf = jnp.concatenate([r[None], (r * uu)[None], Ef[None], (r * Yf.T)], 0)
            F = jnp.concatenate([(r * uu)[None], (r * uu**2 + pp)[None],
                                 ((Ef + pp) * uu)[None], (r * uu * Yf.T)], 0)
            return Uf, F, jnp.abs(uu) + cf

        UL, FL, sL = flux(L)
        UR, FR, sR = flux(R)
        s = jnp.maximum(sL, sR)
        F = 0.5 * (FL + FR) - 0.5 * s * (UR - UL)       # (V, N+1)
        Af = jnp.concatenate([A[:1], 0.5 * (A[1:] + A[:-1]), A[-1:]])
        dUA = -(F[:, 1:] * Af[1:] - F[:, :-1] * Af[:-1]) / dx
        src = jnp.zeros_like(U).at[1].set(p * dAdx)
        return (dUA + src) / A, T, jnp.max(jnp.abs(u) + c)

    return rhs


# ------------------------------------------------------------ chemistry --
def make_chemistry(mode, gas, kin, surrogate, k_hybrid, sigma_thr):
    def chem(U, T):
        rho = jnp.sum(U[3:], 0)
        Y = (U[3:] / rho).T
        u = U[1] / rho
        e = U[2] / rho - 0.5 * u**2
        p = rho * R_U * T / gas.Wmix(Y)
        hot = T > T_FROZEN
        n_exact = jnp.array(0)
        info = {}
        if mode == "exact":
            T1, Y1, _ = jax.vmap(lambda T, P, Y: kin.advance(T, P, Y, DT_CHEM))(T, p, Y)
            n_exact = jnp.sum(hot)
        else:
            T1, Y1, sig = surrogate(T, p, Y)
            if mode == "hybrid":
                score = jnp.where(hot, sig, -1.0)
                top_s, idx = jax.lax.top_k(score, k_hybrid)
                Te, Ye, _ = jax.vmap(lambda T, P, Y: kin.advance(T, P, Y, DT_CHEM))(T[idx], p[idx], Y[idx])
                use = top_s > sigma_thr
                # every exact call is a free, exactly-labelled training pair from the
                # region where the surrogate is least sure: harvested for active learning
                info = dict(x=jnp.concatenate([T[idx, None], p[idx, None], Y[idx]], 1),
                            y=jnp.concatenate([Te[:, None], p[idx, None], Ye], 1),
                            use=use, T_nn=T1[idx], n_unc=jnp.sum(score > sigma_thr))
                Y1 = Y1.at[idx].set(jnp.where(use[:, None], Ye, Y1[idx]))
                n_exact = jnp.sum(use)
        Y1 = jnp.where(hot[:, None], Y1, Y)
        Tn = gas.T_from_e(e, Y1, jnp.where(hot, T1, T))   # constant volume: keep rho, E
        Un = U.at[3:].set((rho[:, None] * Y1).T)
        return Un, Tn, n_exact, info

    return chem


# -------------------------------------------------------------- driver ----
def initial_state(gas_ct, x, P_ch=20e5, T_ch=700.0, P_amb=1e5, phi=1.0):
    """Chamber: CH4/O2 (phi=1) at 20 bar, 700 K, with a hot igniter kernel at the
    injector face. Nozzle (x > throat): cold H2O/CO2 ambient at 1 bar."""
    S = gas_ct.n_species
    N = len(x)
    T, P, Y = np.zeros(N), np.zeros(N), np.zeros((N, S))
    gas_ct.set_equivalence_ratio(phi, "CH4", "O2")
    gas_ct.TP = T_ch, P_ch
    Yfresh = gas_ct.Y.copy()
    gas_ct.TP = 1500, P_ch
    gas_ct.equilibrate("HP")
    Yhot, Thot = gas_ct.Y.copy(), gas_ct.T
    gas_ct.TPX = 300, P_amb, "H2O:2, CO2:1"
    Yamb = gas_ct.Y.copy()
    for i, xi in enumerate(x):
        if xi < 0.02:
            T[i], P[i], Y[i] = Thot, P_ch, Yhot
        elif xi < 0.38:
            T[i], P[i], Y[i] = T_ch, P_ch, Yfresh
        else:
            T[i], P[i], Y[i] = 300.0, P_amb, Yamb
    return T, P, Y


def load_surrogate(path, thermo):
    with open(path, "rb") as f:
        m = pickle.load(f)
    f = ensemble_step(make_step(Norm(m["norm"]), thermo), thermo)
    params = jax.tree_util.tree_map(jnp.asarray, m["params"])
    return lambda T, P, Y: f(params, T, P, Y, project=m["project"])


def run(mode="hybrid", N=800, t_end=1e-3, sub=None, model="results/surrogate_ro.pkl",
        k_hybrid=32, sigma_thr=5.0, out=None, save_every=10, P_ch=20e5, phi=1.0, T_ch=700.0):
    gas_ct = mechanism.load()
    thermo = Thermo.from_cantera(gas_ct)
    gas = Gas(thermo)
    kin = Kinetics.from_cantera(gas_ct)
    surrogate = None if mode == "exact" else load_surrogate(os.path.join(ROOT, model), thermo)

    L = 0.80
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    Rn = nozzle_radius(x)
    A = jnp.asarray(np.pi * Rn**2)
    dAdx = jnp.asarray(np.gradient(np.pi * Rn**2, dx))
    T0, P0, Y0 = initial_state(gas_ct, x, P_ch=P_ch, T_ch=T_ch, phi=phi)
    rho0 = P0 / (R_U * T0 / np.asarray(gas.Wmix(jnp.asarray(Y0))))
    e0 = np.asarray(gas.e(jnp.asarray(T0), jnp.asarray(Y0)))
    U = jnp.asarray(np.concatenate([rho0[None], np.zeros((1, N)), (rho0 * e0)[None], (rho0[:, None] * Y0).T]))
    T = jnp.asarray(T0)

    rhs = make_rhs(gas, A, dAdx, dx)
    chem = make_chemistry(mode, gas, kin, surrogate, k_hybrid, sigma_thr)
    if sub is None:                       # keep the flow CFL fixed as the grid is refined
        sub = max(8, -(-8 * N // 800))
    dt = DT_CHEM / sub

    @jax.jit
    def macro_step(U, T):
        def flow(carry, _):
            U, T = carry
            k1, T, smax = rhs(U, T)
            U1 = U + dt * k1
            k2, T, _ = rhs(U1, T)
            U = 0.5 * (U + U1 + dt * k2)
            return (U, T), smax
        (U, T), smax = jax.lax.scan(flow, (U, T), None, length=sub)
        U, T, n_exact, info = chem(U, T)
        return U, T, jnp.max(smax) * dt / dx, n_exact, info

    nsteps = int(round(t_end / DT_CHEM))
    frames, times, ex_count = [], [], []
    al = {"x": [], "y": [], "use": [], "T_nn": [], "n_unc": []}

    def pack(wall):
        return dict(x=x, R=Rn, t=np.array(times), frames=np.array(frames, dtype=np.float32),
                    fields=["rho", "u", "p", "T", "Mach", "Y_OH", "Y_CH4"], wall=wall, mode=mode,
                    exact_cells=np.array(ex_count), N=N, P_ch=P_ch, phi=phi, T_ch=T_ch,
                    complete=len(ex_count) == nsteps,
                    **({f"al_{k}": np.array(v) for k, v in al.items()} if al["x"] else {}))
    m0 = float(jnp.sum(jnp.sum(U[3:], 0) * A) * dx)
    t0 = time.time()
    for n in range(nsteps):
        U, T, cfl, ne, info = macro_step(U, T)
        ex_count.append(int(ne))
        for k, v in info.items():
            al[k].append(np.asarray(v))
        if n % save_every == 0 or n == nsteps - 1:
            rho, u, p, Tt, Y, c, _ = gas.primitives(U, T)
            frames.append(np.stack([np.asarray(rho), np.asarray(u), np.asarray(p), np.asarray(Tt),
                                    np.asarray(u / c), np.asarray(Y[:, gas_ct.species_index("OH")]),
                                    np.asarray(Y[:, gas_ct.species_index("CH4")])]))
            times.append((n + 1) * DT_CHEM)
            if n % (save_every * 20) == 0:
                print(f"[{mode}] t={((n+1)*DT_CHEM)*1e6:7.1f}us  Tmax={float(Tt.max()):6.0f}K  "
                      f"pmax={float(p.max())/1e5:6.1f}bar  CFL={float(cfl):.2f}  exact-cells={int(ne)}  "
                      f"wall={time.time()-t0:.1f}s", flush=True)
            if not np.isfinite(np.asarray(Tt)).all():
                print("non-finite state, stopping"); break
            if out and n % (save_every * 50) == 0:   # checkpoint partial results
                np.savez_compressed(out, **pack(time.time() - t0))

    wall = time.time() - t0
    res = pack(wall)
    print(f"[{mode}] done {nsteps} chem steps in {wall:.1f}s; mean exact cells/step "
          f"{np.mean(ex_count):.1f}; mass in domain {m0:.4f} -> "
          f"{float(jnp.sum(jnp.sum(U[3:], 0) * A) * dx):.4f} kg (outflow at exit)")
    if out:
        np.savez_compressed(out, **res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid", choices=["exact", "neural", "hybrid"])
    ap.add_argument("--N", type=int, default=800)
    ap.add_argument("--t-end", type=float, default=1e-3)
    ap.add_argument("--model", default="results/surrogate_ro.pkl")
    ap.add_argument("--k-hybrid", type=int, default=32)
    ap.add_argument("--sigma-thr", type=float, default=5.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--p-ch", type=float, default=20.0, help="chamber fill pressure [bar]")
    ap.add_argument("--phi", type=float, default=1.0, help="equivalence ratio of the fill")
    ap.add_argument("--t-ch", type=float, default=700.0, help="fill temperature [K]")
    a = ap.parse_args()
    run(a.mode, a.N, a.t_end, model=a.model, k_hybrid=a.k_hybrid, sigma_thr=a.sigma_thr,
        out=a.out or os.path.join(ROOT, f"results/q1d_{a.mode}.npz"),
        P_ch=a.p_ch * 1e5, phi=a.phi, T_ch=a.t_ch)
