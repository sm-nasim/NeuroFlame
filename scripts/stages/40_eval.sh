# limit: 1h
$PY experiments/eval_surrogate.py --out results/overnight --models \
    constrained=results/overnight/surrogate_big_ro.pkl \
    plain=results/overnight/surrogate_plain_big_ro.pkl \
    constrained_1step=results/overnight/surrogate_big.pkl \
    plain_1step=results/overnight/surrogate_plain_big.pkl
