# limit: 3h
# Large exact-chemistry trajectory set on the GPU (20-300 bar), 48 steps of 1 us.
[ -s data/traj_big.npz ] && { echo "exists"; exit 0; }
$PY data/generate_gpu.py --n 12288 --k 48 --seed 11 --pairs pairs.npz pairs_hp.npz --out data/traj_big.npz
