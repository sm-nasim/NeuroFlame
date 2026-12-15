# limit: 2h
# Re-run of 21 after fixing the 0/0 in the plain model's normalisation (NaN at step 53k).
$PY surrogate/train.py --data data/pairs.npz data/pairs_hp.npz --width 512 --depth 6 \
    --steps 150000 --batch 2048 --lr 1e-3 --no-project --out results/overnight/surrogate_plain_big.pkl
