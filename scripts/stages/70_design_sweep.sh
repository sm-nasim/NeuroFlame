# limit: 2h
# optional
# Start-up transient vs. fill equivalence ratio and fill pressure (hybrid chemistry).
M=results/overnight/surrogate_final.pkl
mkdir -p results/overnight/sweep
for P in 10 20 40; do for phi in 0.8 1.0 1.5 2.5; do
  $PY solver/quasi1d.py --mode hybrid --N 800 --t-end 6e-4 --model $M --p-ch $P --phi $phi \
      --out results/overnight/sweep/q1d_P${P}_phi${phi}.npz || echo "case P=$P phi=$phi failed"
done; done
