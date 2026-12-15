"""Core correctness tests (CPU is fine):  JAX_PLATFORMS=cpu pytest -q tests"""
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
import neuroflame  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import cantera as ct  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import mechanism  # noqa: E402
from neuroflame.kinetics import Kinetics  # noqa: E402
from neuroflame.model import project_elements  # noqa: E402
from neuroflame.thermo import Thermo  # noqa: E402


@pytest.fixture(scope="module")
def gas():
    return mechanism.load()


def burned(gas, phi=1.2, T=1500.0, P=50e5):
    gas.set_equivalence_ratio(phi, "CH4", "O2")
    gas.TP = T, P
    gas.equilibrate("HP")
    return gas


def test_mechanism_size(gas):
    assert gas.n_species == 34
    assert "N2" not in gas.species_names


def test_thermo_matches_cantera(gas):
    th = Thermo.from_cantera(gas)
    g = burned(gas)
    Y = jnp.array(g.Y)
    assert abs(float(th.h_mix(g.T, Y)) - g.enthalpy_mass) < 1e-6 * abs(g.enthalpy_mass) + 1e-3
    assert abs(float(th.cp_mix(g.T, Y)) - g.cp_mass) < 1e-8 * g.cp_mass
    T = float(th.T_from_h(g.enthalpy_mass, Y, jnp.array(2000.0)))
    assert abs(T - g.T) < 1e-6


def test_wdot_matches_cantera(gas):
    kin = Kinetics.from_cantera(gas)
    gas.set_equivalence_ratio(1.0, "CH4", "O2")
    gas.TP = 1600, 40e5
    r = ct.IdealGasConstPressureReactor(gas, clone=True)
    net = ct.ReactorNet([r])
    for t in [1e-7, 2e-6, 5e-6, 1e-4]:
        net.advance(t)
        g = r.phase
        w = np.asarray(kin.wdot(jnp.array(g.T), jnp.array(g.P), jnp.array(g.Y)))
        assert np.abs(w - g.net_production_rates).max() < 1e-8 * np.abs(g.creation_rates).max()


def test_projection_is_exact_and_positive(gas):
    th = Thermo.from_cantera(gas)
    rng = np.random.default_rng(0)
    g = burned(gas)
    Y0 = jnp.array(np.tile(g.Y, (256, 1)))
    z0 = Y0 @ th.A.T
    noisy = jnp.clip(Y0 * jnp.exp(0.2 * rng.standard_normal(Y0.shape)), 0, None)
    Y = project_elements(noisy, z0, th.A)
    assert float(jnp.abs(Y @ th.A.T - z0).max()) < 1e-14
    assert float(jnp.abs(Y.sum(1) - 1).max()) < 1e-12
    assert float(Y.min()) >= 0.0


def test_integrator_ignition_delay(gas):
    kin = Kinetics.from_cantera(gas)
    gas.set_equivalence_ratio(1.0, "CH4", "O2")
    gas.TP = 1700, 50 * ct.one_atm
    Y0 = gas.Y.copy()
    r = ct.IdealGasConstPressureReactor(gas, clone=True)
    net = ct.ReactorNet([r])
    while r.T < 2100:
        net.step()
    t_ref = net.time
    adv = jax.jit(lambda T, Y: kin.advance(T, jnp.array(50 * ct.one_atm), Y, 1e-7))
    T, Y, t = jnp.array(1700.0), jnp.array(Y0), 0.0
    while float(T) < 2100:
        T, Y, _ = adv(T, Y)
        t += 1e-7
    assert abs(t - t_ref) / t_ref < 0.05


def test_projection_robust_to_wild_inputs(gas):
    """Entropy projection stays exact and positive even for badly wrong raw outputs
    (total mass off by 10x, whole species zeroed) - the regime of an untrained net."""
    th = Thermo.from_cantera(gas)
    rng = np.random.default_rng(1)
    g = burned(gas, phi=0.8)
    Y0 = jnp.array(np.tile(g.Y, (512, 1)))
    z0 = Y0 @ th.A.T
    raw = np.asarray(Y0) * np.exp(2.0 * rng.standard_normal(Y0.shape)) * rng.uniform(0.1, 10, (512, 1))
    raw[:64, : th.A.shape[1] // 2] = 0.0          # zero out half the species in some rows
    Y = project_elements(jnp.array(raw), z0, th.A)
    assert bool(jnp.all(jnp.isfinite(Y)))
    assert float(jnp.abs(Y @ th.A.T - z0).max()) < 1e-13
    assert float(Y.min()) >= 0.0
