# limit: 3h
# Wait for the CPU (Cantera) high-pressure dataset started earlier.
until [ -s data/pairs_hp.npz ]; do sleep 30; done
$PY -c "import numpy as np; d=np.load('data/pairs_hp.npz'); print('pairs_hp', d['x'].shape)"
