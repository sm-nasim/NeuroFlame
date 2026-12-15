# limit: 2h
$PY surrogate/finetune_rollout.py --init results/overnight/surrogate_big.pkl --traj data/traj_big.npz \
    --steps 40000 --batch 256 --lr 2e-4 --curriculum 2 4 8 16 --out results/overnight/surrogate_big_ro.pkl
# plain model gets the same multi-step treatment, for a fair comparison
$PY surrogate/finetune_rollout.py --init results/overnight/surrogate_plain_big.pkl --traj data/traj_big.npz \
    --steps 40000 --batch 256 --lr 2e-4 --curriculum 2 4 8 16 --out results/overnight/surrogate_plain_big_ro.pkl
cp results/overnight/surrogate_big_ro.pkl results/overnight/surrogate_final.pkl
