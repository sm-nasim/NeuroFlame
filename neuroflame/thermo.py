"""Ideal-gas thermodynamics in JAX (NASA-7 polynomials), exported from Cantera.

Used for exact energy conservation: the surrogate predicts species only, and the
temperature is recovered from conserved mixture enthalpy h(T, Y) = h0 by Newton.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

R_U = 8314.462618  # J/(kmol K)


@dataclass(frozen=True)
class Thermo:
    W: jnp.ndarray       # (S,) molecular weights [kg/kmol]
    lo: jnp.ndarray      # (S, 7) NASA coeffs, T < Tmid
    hi: jnp.ndarray      # (S, 7) NASA coeffs, T >= Tmid
    Tmid: jnp.ndarray    # (S,)
    A: jnp.ndarray       # (E, S) element mass-fraction matrix, z = A @ Y
    species: tuple
    elements: tuple

    @staticmethod
    def from_cantera(gas):
        S = gas.n_species
        lo, hi, Tm = np.zeros((S, 7)), np.zeros((S, 7)), np.zeros(S)
        for k, sp in enumerate(gas.species()):
            c = sp.thermo.coeffs  # [Tmid, hi(7), lo(7)]
            Tm[k], hi[k], lo[k] = c[0], c[1:8], c[8:15]
        W = gas.molecular_weights
        A = np.zeros((gas.n_elements, S))
        for j, el in enumerate(gas.element_names):
            for k in range(S):
                A[j, k] = gas.n_atoms(k, j) * gas.atomic_weight(j) / W[k]
        return Thermo(jnp.asarray(W), jnp.asarray(lo), jnp.asarray(hi),
                      jnp.asarray(Tm), jnp.asarray(A),
                      tuple(gas.species_names), tuple(gas.element_names))

    def _coef(self, T):
        T = jnp.asarray(T)[..., None]
        a = jnp.where((T < self.Tmid)[..., None], self.lo, self.hi)  # (..., S, 7)
        return a, T

    def h_species(self, T):
        """Species specific enthalpy [J/kg], shape (..., S)."""
        a, T = self._coef(T)
        h_rt = (a[..., 0] + a[..., 1] * T / 2 + a[..., 2] * T**2 / 3
                + a[..., 3] * T**3 / 4 + a[..., 4] * T**4 / 5 + a[..., 5] / T)
        return h_rt * R_U * T / self.W

    def cp_species(self, T):
        a, T = self._coef(T)
        cp_r = a[..., 0] + a[..., 1] * T + a[..., 2] * T**2 + a[..., 3] * T**3 + a[..., 4] * T**4
        return cp_r * R_U / self.W

    def h_mix(self, T, Y):
        return jnp.sum(self.h_species(T) * Y, -1)

    def cp_mix(self, T, Y):
        return jnp.sum(self.cp_species(T) * Y, -1)

    def T_from_h(self, h, Y, T_guess, iters=12):
        """Solve h_mix(T, Y) = h by Newton (vectorised)."""
        def body(T, _):
            T = T - (self.h_mix(T, Y) - h) / self.cp_mix(T, Y)
            return jnp.clip(T, 200.0, 6000.0), None
        T, _ = jax.lax.scan(body, T_guess, None, length=iters)
        return T


# Register as a pytree so it can be closed over / passed through jit freely.
jax.tree_util.register_pytree_node(
    Thermo,
    lambda t: ((t.W, t.lo, t.hi, t.Tmid, t.A), (t.species, t.elements)),
    lambda aux, ch: Thermo(*ch, *aux),
)
