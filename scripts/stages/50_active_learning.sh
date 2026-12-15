# limit: 3h
# optional
# In-the-loop active learning: harvest exact-chemistry calls from hybrid CFD, retrain, repeat.
$PY surrogate/active_learning.py --init results/overnight/surrogate_big_ro.pkl --rounds 3 \
    --N 400 --t-end 2e-4 --traj data/traj_big.npz --outdir results/overnight/al
