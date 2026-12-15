"""Ignition-delay accuracy vs speed of the JAX ROS2 integrator at several tolerances."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import neuroflame  # noqa
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np, cantera as ct
import mechanism
from neuroflame.kinetics import Kinetics

gas = mechanism.load(); kin = Kinetics.from_cantera(gas)
DT, NSTEP = 1e-7, 300  # fine output so the steep ignition rise is resolved
cases = [(T0, 50 * ct.one_atm, phi) for T0 in (1500, 1600, 1700, 1800) for phi in (0.7, 1.0, 2.0)]

def ref_tign(T0, P, phi):
    gas.set_equivalence_ratio(phi, "CH4", "O2"); gas.TP = T0, P
    r = ct.IdealGasConstPressureReactor(gas, clone=True); n = ct.ReactorNet([r])
    while r.T < T0 + 400: n.step()
    return n.time

Y0 = []
for T0, P, phi in cases:
    gas.set_equivalence_ratio(phi, "CH4", "O2"); Y0.append(gas.Y.copy())
T0s = jnp.array([c[0] for c in cases]); Ps = jnp.array([c[1] for c in cases]); Y0 = jnp.array(Y0)
ref = np.array([ref_tign(*c) for c in cases])

for rtol, atol in [(1e-5, 1e-9), (1e-4, 1e-8), (1e-3, 1e-7)]:
    adv = jax.jit(jax.vmap(lambda T, P, Y: kin.advance(T, P, Y, DT, rtol, atol)))
    adv(T0s, Ps, Y0)
    T, Y = T0s, Y0; hist = [np.asarray(T)]; sub = 0; t0 = time.time()
    for _ in range(NSTEP):
        T, Y, ns = adv(T, Ps, Y); hist.append(np.asarray(T)); sub += float(ns.mean())
    wall = time.time() - t0
    H = np.array(hist)  # (NSTEP+1, ncase)
    tign = []
    for j, c in enumerate(cases):
        k = np.argmax(H[:, j] > c[0] + 400)
        a, b = H[k - 1, j], H[k, j]   # linear interpolation between output steps
        tign.append(((k - 1) + (c[0] + 400 - a) / (b - a)) * DT)
    err = np.abs(np.array(tign) / ref - 1)
    print(f"rtol {rtol:.0e}: ignition-delay error mean {err.mean()*100:.2f}% max {err.max()*100:.2f}%  "
          f"substeps/us {sub/NSTEP/(DT*1e6):.0f}  wall {wall:.2f}s")
