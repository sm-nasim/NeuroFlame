# limit: 3h
# optional
# Exact-chemistry reference engine start (expensive: this is what the surrogate replaces).
$PY solver/quasi1d.py --mode exact --N 800 --t-end 1e-3 --out results/overnight/q1d_exact.npz
