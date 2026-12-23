"""Reproduce the cross-block inner products reported for Algorithm 1."""
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
here = Path(__file__).resolve().parent
root = Path(os.environ.get("COVFOURIER_PROJECT_ROOT", here.parents[1]))
sys.dont_write_bytecode = True
sys.path.insert(0, str(root / "code"))

import numpy as np
from scipy.linalg import solve_triangular
from cfgp import core

def cross_defect(basis, block):
    gram_block = core.gram_matmat(basis.G, block)
    cross = solve_triangular(basis.L, gram_block[:basis.n], lower=True)
    return float(np.max(np.abs(cross)))

rows = []
for hurst in (0.55, 0.75, 0.95):
    b = core.CFBasis(hurst, 256)
    rows.append(dict(H=hurst, n=b.n, N=b.Naux, initial=cross_defect(b, b.cf.dw),
                     corrected=cross_defect(b, b.dw)))
    assert rows[-1]["corrected"] < 1e-13
(here / "orthogonality.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
