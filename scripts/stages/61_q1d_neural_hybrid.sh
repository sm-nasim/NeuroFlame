# limit: 1h
# optional
M=results/overnight/surrogate_final.pkl
$PY solver/quasi1d.py --mode neural --N 800 --t-end 1e-3 --model $M --out results/overnight/q1d_neural.npz
$PY solver/quasi1d.py --mode hybrid --N 800 --t-end 1e-3 --model $M --out results/overnight/q1d_hybrid.npz
