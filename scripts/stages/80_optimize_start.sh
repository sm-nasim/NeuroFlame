# limit: 2h
# optional
# Differentiable engine-start design through the neural-chemistry CFD.
# Uses the smooth single-step constrained model: in pure-neural mode the active-learning
# model gives an ignition/no-ignition-switching (non-smooth) objective; see
# results/overnight/optimize/optimize_almodel_failed.log. The optimum is then checked
# with the hybrid solver (stage 81).
$PY solver/optimize_start.py --model results/surrogate.pkl --iters 40 --grid 7 \
    --t-end 6e-4 --p-lim 150 --out results/overnight/optimize
