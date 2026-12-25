"""Stage 051. Compare unmodified and patched native builds in separate processes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys

import lightgbm as lgb
import numpy as np

from . import temporal_core as c, penalty_engines as eng, penalty_oracle as oracle
from .penalty_verify import seal, verify


def trees(model):
    return model.dump_model()["tree_info"]


def builds(stock):
    if oracle.has_patch() == stock:
        raise ValueError("Wrong build. Set PYTHONPATH to outputs/lgb-path")
    rows = []
    for world in c.WORLDS:
        for i, size in enumerate((1000, 3000, 5000, 10000)):
            seed = c.seed_for(51, world, i)
            b = c.draw(world, size, seed)
            q = c.draw(world, 500, seed + 1, dose=1.25)
            x = np.vstack([b.X, q.X])
            args = dict(rounds=80, seed=seed, l2=3., history="previous")
            base = eng._fit("lightgbm", b.X, b.y, **args, penalty=0.)
            path = eng._prefixes("lightgbm", base, x, 80)
            row = dict(source=world, n=size, seed=seed, prefixes=path.size,
                       path_sha256=sha256(path.tobytes()).hexdigest(),
                       trees_sha256=sha256(c.encode(trees(base))).hexdigest())
            if not stock:
                modified = eng._fit("lightgbm", b.X, b.y, **args, penalty=.5)
                other = eng._prefixes("lightgbm", modified, x, 80)
                np.testing.assert_array_equal(path[:, :2], other[:, :2])
                if trees(base)[:2] != trees(modified)[:2]:
                    raise AssertionError("Different initial trees")
                changed = np.flatnonzero((path != other).any(axis=0))
                row.update(first_changed=int(changed[0] + 1) if changed.size else 0,
                           difference=float(np.abs(path[:, -1]-other[:, -1]).mean()))
            rows.append(row)
    return rows


def audit():
    stock = Path("outputs/lgb-stock").resolve()
    if not (stock / "lightgbm/lib").is_dir():
        raise FileNotFoundError("Run native/build.py --stock first")
    env = dict(os.environ, PYTHONPATH=str(stock))
    raw = sp.check_output([sys.executable, "-m", "boostpaths.penalty_audit", "stock"], env=env)
    control = json.loads(raw)
    patched = builds(False)
    for base, path in zip(control, patched, strict=True):
        if not base.items() <= path.items():
            raise AssertionError("Zero-penalty build parity failed")
    if not any(r["first_changed"] for r in patched):
        raise AssertionError("Penalty never changed any profile")
    checked = oracle.audit()
    return {"parity.csv": c.csv_bytes(patched), "oracle.csv": c.csv_bytes(checked),
            "summary.json": c.encode(dict(same=len(patched), prefixes=sum(r["prefixes"] for r in patched),
                                          decisions=len(checked), candidates=sum(r["candidates"] for r in checked),
                                          gain_error=max(r["gain_error"] for r in checked),
                                          step_error=max(r["step_error"] for r in checked)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stock", "run", "refit"))
    parser.add_argument("--out", type=Path, default=Path("results/051"))
    a = parser.parse_args()
    if a.action == "stock":
        if not Path(lgb.__file__).resolve().is_relative_to(Path("outputs/lgb-stock").resolve()):
            raise RuntimeError("Did not load the stock source build")
        print(json.dumps(builds(True)))
    else:
        data = audit()
        if a.action == "run":
            a.out.mkdir(parents=True, exist_ok=True)
            if any(a.out.iterdir()):
                raise FileExistsError(a.out)
            for name, blob in data.items():
                (a.out / name).write_bytes(blob)
            seal(51, a.out, ["penalty_audit", "penalty_oracle"], data)
        for name, blob in data.items():
            if blob != (a.out / name).read_bytes():
                raise RuntimeError(name)
        verify(51, a.out)
