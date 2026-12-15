# NeuroFlame

**A physics-constrained neural network that speeds up rocket-engine combustion simulations on the GPU (methane–oxygen, JAX).**

![tests](https://github.com/sm-nasim/NeuroFlame/actions/workflows/tests.yml/badge.svg)

<p align="center"><img src="figures/engine_start.gif" width="85%"></p>
<p align="center"><em>Simulated start-up of a methane–oxygen rocket engine. (a) Gas temperature in the chamber and
bell nozzle: the mixture ignites at the injector, burns across the chamber and the hot gas is pushed through the
throat. (b) Pressure along the engine: the hybrid neural/exact method (red dashed) lies on top of the exact solution (black).</em></p>

## The idea in plain words

Simulating combustion inside an engine means solving two things at once: how the gas **flows**, and how
the fuel and oxygen **react**. The chemistry is the slow part. Dozens of species react on time scales
of nanoseconds, so most of the computer time goes into it.

This project trains a **neural network to do the chemistry step instead**. A network on its own is fast
but can break the laws of physics: it can slowly "create" or "lose" carbon, hydrogen or oxygen atoms,
and over a long simulation those errors add up. NeuroFlame fixes this in three ways:

1. **Physics is built into the network.** Every prediction is corrected so that atoms and energy are
   conserved *exactly* (to computer precision), however good or bad the prediction is.
2. **The network knows when it is unsure.** Five networks are trained together; where they disagree,
   that location is handed to the slow but exact chemistry solver instead (a **hybrid** approach).
3. **It learns from its mistakes.** The exact answers computed in those uncertain locations are added
   to the training data, and the network is retrained (**active learning**).

Everything (the exact chemistry solver, the neural network, and the engine-flow solver) is written in
**JAX** and runs on an **NVIDIA A100 GPU**.

## What I built

- **Exact chemistry solver in JAX**: 34 species and 215 reactions (GRI-Mech 3.0 without nitrogen),
  with a stiff Rosenbrock integrator. It matches the standard tool, Cantera, to within 0.5%.
- **Neural chemistry surrogate**: an ensemble of 5 networks with a built-in conservation layer, trained
  on about 500k reacting states and fine-tuned over many time steps so errors do not grow.
- **Engine-start flow solver**: a compressible reacting-flow solver for a combustion chamber and bell
  nozzle, which can use exact, neural or hybrid chemistry.
- **Gradient-based design study**: derivatives taken through the entire simulation (JAX autodiff) to
  search for better start-up conditions.
- **An automated GPU pipeline** that ran overnight: data generation, training, evaluation and
  simulations, with automatic resume after a failure.

## Key results

| | Result |
|---|---|
| Conservation of atoms | exact for the constrained network (error ~1e-15) vs. up to 19% error for a standard network |
| Long-run accuracy | final flame temperature within **1 K** (standard network: 75 K off) |
| Chemistry speed | **~3,200× faster** than exact chemistry on the same GPU |
| Engine-start simulation (hybrid) | same pressure field as the exact solver (2% difference), **5× faster** overall |
| Active learning | error in uncertain regions cut from 500 K to **45 K** in three rounds |

<p align="center"><img src="figures/conservation.png" width="48%"> <img src="figures/solver_profiles.png" width="48%"></p>
<p align="center"><em>Left: (a) the constrained network conserves atoms to machine precision, the standard one does not;
(b) as a result, the standard network predicts the wrong flame temperature after ignition.
Right: temperature and pressure along the engine at three times, for exact, hybrid and neural-only chemistry.</em></p>

## What I learned (honest findings)

- **The network alone is not enough.** Used by itself inside the engine simulation, it met conditions it
  had never seen and the simulation went unstable. The uncertainty-based hybrid catches exactly
  these cases, so it is the method I recommend.
- **Optimisation can exploit model errors.** The gradient-based design found a "better" start-up condition
  according to the network, but checking it with the trusted solver showed it was not better. Designs
  found with a surrogate must be verified.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python data/generate.py --n-traj 600                  # training data (Cantera, CPU)
python surrogate/train.py --data data/pairs.npz       # train the network ensemble (GPU)
python surrogate/finetune_rollout.py                  # multi-step fine-tuning
python solver/quasi1d.py --mode hybrid --out results/q1d_hybrid.npz   # engine-start simulation
python viz/make_gif.py results/q1d_hybrid.npz         # animation
pytest -q tests                                       # tests
```

The full pipeline used for the results above is `scripts/overnight.sh` (about 10 hours on one A100 slice).

## Repository layout

```
neuroflame/   exact chemistry, thermodynamics, neural surrogate + conservation layer
data/         chemistry mechanism and training-data generation
surrogate/    training, multi-step fine-tuning, active learning
solver/       engine-start flow solver, gradient-based design
experiments/  validation, evaluation, figures
viz/          animation (GIF) and an interactive web viewer
scripts/      overnight GPU pipeline
tests/        automated tests
```

## Limitations

The flow is one-dimensional (no turbulence or walls); the nozzle is a generic shape, not any real engine;
GRI-Mech 3.0 was developed for natural gas in air and is used here at higher pressures than it was validated for.

## Credits and license

MIT license (see `LICENSE`). Built with [JAX](https://github.com/jax-ml/jax), [Optax](https://github.com/google-deepmind/optax)
(Apache-2.0) and [Cantera](https://cantera.org) (BSD-3). Chemistry: GRI-Mech 3.0, G. P. Smith et al.,
http://combustion.berkeley.edu/gri-mech/. No third-party data is included: the mechanism is built locally
from the copy that ships with Cantera. All figures and results were produced by this code.
