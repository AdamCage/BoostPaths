"""Fresh development permutations for the budget experiment. Run in repo root."""
from hashlib import sha256
from pathlib import Path
import sys
import os

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"src"), str(HERE.parent/"strong"), str(HERE.parent/"direction")]

import numpy as np
from sklearn.model_selection import StratifiedKFold
from boostpaths import label_budget as b
from fresh_data import index_hash


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def jobs():
    for panel, name, x, y in b.panels():
        assert panel in (28,33) and len(y)>128 and np.isfinite(x).all()
        i = b.NAMES.index(name)
        for r in range(4):
            order = np.random.default_rng([954171, i, r]).permutation(len(y))
            tr, te = order[:128], order[128:]
            folds = []
            if np.bincount(y[tr], minlength=2).min() >= 3:
                cv = StratifiedKFold(3, shuffle=True, random_state=954171000 + 4*i + r)
                folds = list(cv.split(x[tr], y[tr]))
            seed = 1550000000 + 32768*(4*i+r)
            yield "budget",name,r,128,x,y,tr,te,folds,seed


def fold_hash(folds):
    return index_hash([j for pair in folds for a in pair for j in (len(a),*a)])
