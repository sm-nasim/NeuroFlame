# limit: 2h
# optional
M=results/overnight/surrogate_final.pkl
for N in 400 1600; do
  $PY solver/quasi1d.py --mode hybrid --N $N --t-end 6e-4 --model $M --out results/overnight/q1d_hybrid_N$N.npz
done
