"""Check JAX kinetics against Cantera and time GPU batch integration."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import neuroflame  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import cantera as ct  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import mechanism  # noqa: E402
from neuroflame.kinetics import Kinetics  # noqa: E402

gas = mechanism.load()
kin = Kinetics.from_cantera(gas)

# 1) production rates at a range of partially burned states
worst = 0.0
for T0, P, phi in [(1200, 20, 0.6), (1500, 60, 1.0), (1700, 100, 2.5)]:
    gas.set_equivalence_ratio(phi, "CH4", "O2")
    gas.TP = T0, P * ct.one_atm
    r = ct.IdealGasConstPressureReactor(gas, clone=True)
    net = ct.ReactorNet([r])
    for tt in np.geomspace(1e-7, 1e-2, 12):
        net.advance(tt)
        g = r.phase
        w_ct = g.net_production_rates
        w_jx = np.asarray(kin.wdot(jnp.array(g.T), jnp.array(g.P), jnp.array(g.Y)))
        # scale by gross production (forward + reverse), since net rates cancel near equilibrium
        sc = np.abs(g.creation_rates).max() + 1e-30
        worst = max(worst, np.abs(w_ct - w_jx).max() / sc)
print(f"max |wdot_jax - wdot_cantera| / max(creation rate) = {worst:.2e}")

# 2) single reactor ignition vs Cantera
gas.set_equivalence_ratio(1.0, "CH4", "O2")
gas.TP = 1500, 50 * ct.one_atm
T, P, Y = jnp.array(gas.T), jnp.array(gas.P), jnp.array(gas.Y)
r = ct.IdealGasConstPressureReactor(gas, clone=True)
net = ct.ReactorNet([r])
adv = jax.jit(lambda T, Y: kin.advance(T, P, Y, 1e-6))
for k in range(30):
    T, Y, _ = adv(T, Y)
    net.advance((k + 1) * 1e-6)
    if k % 5 == 4:
        print(f"t={(k+1)}us  T_jax={float(T):8.2f}  T_cantera={r.T:8.2f}")

# 3) batched GPU throughput
B = 2048
rng = np.random.default_rng(0)
Ts = rng.uniform(1200, 1800, B)
gas.set_equivalence_ratio(1.0, "CH4", "O2")
Yb = np.tile(gas.Y, (B, 1))
Pb = np.full(B, 50 * ct.one_atm)
vadv = jax.jit(jax.vmap(lambda T, P, Y: kin.advance(T, P, Y, 1e-6)))
args = (jnp.array(Ts), jnp.array(Pb), jnp.array(Yb))
jax.block_until_ready(vadv(*args))
t0 = time.time()
out = jax.block_until_ready(vadv(*args))
gpu = time.time() - t0
t0 = time.time()
for i in range(64):
    gas.TPY = Ts[i], Pb[i], Yb[i]
    rr = ct.IdealGasConstPressureReactor(gas, clone=True)
    ct.ReactorNet([rr]).advance(1e-6)
cpu = (time.time() - t0) / 64 * B
print(f"{B} reactors x 1us: GPU JAX {gpu:.3f}s  vs Cantera 1-core (est) {cpu:.3f}s  "
      f"-> {cpu/gpu:.1f}x; mean substeps {float(out[2].mean()):.1f}")
