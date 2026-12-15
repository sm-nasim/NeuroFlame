# limit: 1h
# optional
$PY experiments/figures.py --res results/overnight
runs=""
for m in hybrid exact neural; do [ -s results/overnight/q1d_$m.npz ] && runs="$runs results/overnight/q1d_$m.npz"; done
[ -n "$runs" ] && $PY viz/export.py --eval results/overnight/eval.json $runs
git add -A && git commit -q -m "Overnight results: big models, active learning, engine-start runs, design optimisation

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git log --oneline -1
