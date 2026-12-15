# limit: 2h
# optional
# re-run of the N=1600 grid case with flow sub-steps scaled to N (fixed sub=8 gave CFL>1)
M=results/overnight/surrogate_final.pkl
$PY solver/quasi1d.py --mode hybrid --N 1600 --t-end 6e-4 --model $M --out results/overnight/q1d_hybrid_N1600.npz
