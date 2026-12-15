"""Exact gas-phase chemical kinetics + stiff integrator in JAX (GPU, float64).

Supports what GRI-Mech-type mechanisms need: elementary Arrhenius, three-body,
Lindemann and Troe fall-off, reversible rates from equilibrium constants.
Validated against Cantera's net production rates (experiments/validate_kinetics.py).

The integrator is ROS2 (2-stage L-stable Rosenbrock, Verwer et al. 1999) with an
embedded 1st-order error estimate and adaptive sub-stepping; the Jacobian comes
from jax.jacfwd. Everything is vmapped, so thousands of reactors (CFD cells)
are integrated in parallel on the GPU.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .thermo import R_U, Thermo

P_REF = 101325.0


@dataclass(frozen=True)
class Kinetics:
    thermo: Thermo
    A: jnp.ndarray       # (R,)  forward (or high-P) Arrhenius, SI kmol-m-s
    b: jnp.ndarray
    Ea: jnp.ndarray      # J/kmol
    A0: jnp.ndarray      # (R,)  low-P Arrhenius (fall-off only)
    b0: jnp.ndarray
    Ea0: jnp.ndarray
    nuR: jnp.ndarray     # (R, S)
    nuP: jnp.ndarray
    eff: jnp.ndarray     # (R, S) third-body efficiencies (0 row if none)
    kind: jnp.ndarray    # (R,) 0 elementary, 1 three-body, 2 Lindemann, 3 Troe
    troe: jnp.ndarray    # (R, 4) a, T3, T1, T2 (T2 = 0 -> unused)
    has_T2: jnp.ndarray
    rev: jnp.ndarray     # (R,) 1 if reversible
    idxR: jnp.ndarray    # (R, 3) reactant species index per molecule, S = padding (C=1)
    idxP: jnp.ndarray

    @staticmethod
    def from_cantera(gas):
        R, S = gas.n_reactions, gas.n_species
        z = lambda *s: np.zeros(s)  # noqa: E731
        A, b, Ea, A0, b0, Ea0 = z(R), z(R), z(R), z(R), z(R), z(R)
        eff, kind, troe, hasT2, rev = z(R, S), z(R), z(R, 4), z(R), z(R)
        for i, r in enumerate(gas.reactions()):
            rev[i] = r.reversible
            t = r.reaction_type
            if "falloff" in t:
                hi, lo = r.rate.high_rate, r.rate.low_rate
                A[i], b[i], Ea[i] = hi.pre_exponential_factor, hi.temperature_exponent, hi.activation_energy
                A0[i], b0[i], Ea0[i] = lo.pre_exponential_factor, lo.temperature_exponent, lo.activation_energy
                kind[i] = 3 if "Troe" in t else 2
                if kind[i] == 3:
                    c = list(r.rate.falloff_coeffs)
                    troe[i, :len(c)] = c
                    hasT2[i] = len(c) == 4
            else:
                k = r.rate
                A[i], b[i], Ea[i] = k.pre_exponential_factor, k.temperature_exponent, k.activation_energy
                kind[i] = 1 if "three-body" in t else 0
            if kind[i] > 0:
                tb = r.third_body
                eff[i, :] = tb.default_efficiency
                for sp, e in tb.efficiencies.items():
                    if sp not in gas.species_names:
                        continue
                    eff[i, gas.species_index(sp)] = e
        nuR = gas.reactant_stoich_coeffs.T
        nuP = gas.product_stoich_coeffs.T

        def molecule_index(nu):
            out = np.full((R, 3), S, dtype=np.int32)
            for i in range(R):
                ids = [k for k in range(S) for _ in range(int(round(nu[i, k])))]
                assert len(ids) <= 3 and np.allclose(nu[i], np.round(nu[i]))
                out[i, :len(ids)] = ids
            return out

        j = jnp.asarray
        return Kinetics(Thermo.from_cantera(gas), j(A), j(b), j(Ea), j(A0), j(b0), j(Ea0),
                        j(nuR), j(nuP), j(eff), j(kind), j(troe), j(hasT2), j(rev),
                        j(molecule_index(nuR)), j(molecule_index(nuP)))

    # -------------------------------------------------------------------
    def g_RT(self, T):
        """Standard-state Gibbs / RT per species."""
        th = self.thermo
        a, Tc = th._coef(T)
        T = Tc[..., 0]
        h_rt = (a[..., 0] + a[..., 1] * T / 2 + a[..., 2] * T**2 / 3
                + a[..., 3] * T**3 / 4 + a[..., 4] * T**4 / 5 + a[..., 5] / T)
        s_r = (a[..., 0] * jnp.log(T) + a[..., 1] * T + a[..., 2] * T**2 / 2
               + a[..., 3] * T**3 / 3 + a[..., 4] * T**4 / 4 + a[..., 6])
        return h_rt - s_r

    def wdot(self, T, P, Y):
        """Net molar production rates [kmol/m^3/s] for a single state."""
        th = self.thermo
        Wmix = 1.0 / jnp.sum(Y / th.W)
        rho = P * Wmix / (R_U * T)
        C = rho * jnp.clip(Y, 0.0, None) / th.W
        RT = R_U * T
        kf = self.A * T**self.b * jnp.exp(-self.Ea / RT)
        M = self.eff @ C
        k0 = self.A0 * T**self.b0 * jnp.exp(-self.Ea0 / RT)
        Pr = k0 * M / jnp.where(kf > 0, kf, 1.0)
        lPr = jnp.log10(jnp.clip(Pr, 1e-300, None))
        a, T3, T1, T2 = self.troe.T
        Fc = (1 - a) * jnp.exp(-T / T3) + a * jnp.exp(-T / T1) + self.has_T2 * jnp.exp(-T2 / T)
        lFc = jnp.log10(jnp.clip(Fc, 1e-300, None))
        c = -0.4 - 0.67 * lFc
        n = 0.75 - 1.27 * lFc
        f1 = (lPr + c) / (n - 0.14 * (lPr + c))
        F = jnp.where(self.kind == 3, 10.0 ** (lFc / (1 + f1**2)), 1.0)
        k_fall = kf * Pr / (1 + Pr) * F
        kf = jnp.where(self.kind == 1, kf * M, jnp.where(self.kind >= 2, k_fall, kf))
        dnu = self.nuP - self.nuR
        dG = dnu @ self.g_RT(T)
        Kc = jnp.exp(-dG) * (P_REF / RT) ** jnp.sum(dnu, 1)
        kr = self.rev * kf / Kc
        # mass action via gathers: product of up to 3 molecule concentrations
        # (cheaper than C**nu and has a finite Jacobian at C = 0)
        C1 = jnp.concatenate([C, jnp.ones(1, C.dtype)])
        q = kf * jnp.prod(C1[self.idxR], 1) - kr * jnp.prod(C1[self.idxP], 1)
        return dnu.T @ q

    def rhs(self, y, P):
        """d/dt [T, Y] for an adiabatic constant-pressure reactor."""
        th = self.thermo
        T, Y = y[0], y[1:]
        w = self.wdot(T, P, Y)
        Wmix = 1.0 / jnp.sum(Y / th.W)
        rho = P * Wmix / (R_U * T)
        dY = w * th.W / rho
        hk = th.h_species(T)  # J/kg
        dT = -jnp.sum(hk * th.W * w) / (rho * th.cp_mix(T, Y))
        return jnp.concatenate([dT[None], dY])

    # -------------------------------------------------------------------
    def advance(self, T, P, Y, dt, rtol=1e-4, atol=1e-8, max_steps=5000):
        # rtol=1e-4 reproduces Cantera ignition delays to ~0.5% (experiments/tolerance_study.py)
        """Integrate one reactor by dt with adaptive ROS2. vmap/jit friendly."""
        gam = 1.0 + 1.0 / jnp.sqrt(2.0)
        f = lambda y: self.rhs(y, P)  # noqa: E731
        n = Y.shape[0] + 1
        eye = jnp.eye(n)
        scale = jnp.concatenate([jnp.array([1e3]), jnp.ones(n - 1)])  # T ~ 1e3 K

        def step(carry):
            t, h, y, k = carry
            h = jnp.minimum(h, dt - t)
            J = jax.jacfwd(f)(y)
            lu = jax.scipy.linalg.lu_factor(eye - gam * h * J)
            f0 = f(y)
            k1 = jax.scipy.linalg.lu_solve(lu, f0)
            k2 = jax.scipy.linalg.lu_solve(lu, f(y + h * k1) - 2.0 * k1)
            y1 = y + h * (1.5 * k1 + 0.5 * k2)
            err_v = h * 0.5 * (k1 + k2) / (atol * scale + rtol * jnp.abs(y1))
            err = jnp.sqrt(jnp.mean(err_v**2))
            ok = (err <= 1.0) & jnp.all(jnp.isfinite(y1))
            fac = jnp.clip(0.9 * jnp.where(jnp.isfinite(err), err, 1e10) ** -0.5, 0.2, 5.0)
            t = jnp.where(ok, t + h, t)
            y = jnp.where(ok, y1, y)
            return t, h * fac, y, k + 1

        y0 = jnp.concatenate([T[None], Y])
        cond = lambda c: (c[0] < dt * (1 - 1e-12)) & (c[3] < max_steps)  # noqa: E731
        _, _, y, nsteps = jax.lax.while_loop(cond, step, (0.0, dt / 10, y0, 0))
        return y[0], jnp.clip(y[1:], 0.0, None), nsteps
