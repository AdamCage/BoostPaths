"""Post-hoc sensitivity of the 033 fixed comparison to numerical interpolation."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import expected_priority as ep, random_holdout as rh


def compute(folder):
    rh.verify(folder)
    rows, differences = [], []
    with np.load(folder / "panel.npz", allow_pickle=False) as archive:
        for name in rh.TASKS:
            X, y = rh.read_task(name)
            z = np.full(len(y), np.nan)
            gaussian = np.full((rh.N_FIXED, len(y)), np.nan)
            for f in range(5):
                train, test, _ = rh.spec(name, y, f)
                saved = archive[f"{name}_{f}_fixed"]
                gaussian[:, test] = saved[:, rh.FIXED.index("gaussian")]
                a, b = [ep.fit(X[train], y[train], resolution=n) for n in (4096, 8192)]
                base = a.margin(X[test])
                np.testing.assert_array_equal(base, saved[0, rh.FIXED.index("expected")])
                z[test] = b.margin(X[test])
                same = all(np.array_equal(getattr(a, k), getattr(b, k))
                           for k in ("features", "borders", "children"))
                delta = rh.h.loss(z[test], y[test]) - rh.h.loss(base, y[test])
                rows.append(dict(task=name, fold=f, n=len(test), same_structure=int(same),
                                 changed_logits=np.count_nonzero(z[test] != base),
                                 loss_delta=delta.mean()))
            if not np.isfinite(z).all() or not np.isfinite(gaussian).all():
                raise ValueError(name)
            differences.append(rh.h.loss(gaussian, y).mean() - rh.h.loss(z, y).mean())
    d = np.array(differences)
    idx = np.random.default_rng(33001).integers(len(d), size=(40000, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [.0125, .9875])
    content = rh.csv_bytes(rows)
    info = dict(inputs={k: sha256((folder / k).read_bytes()).hexdigest()
                        for k in ("manifest.json", "panel.npz")},
                code_sha256=rh.digest("src/boostpaths/random_sensitivity.py"),
                precision_sha256=sha256(content).hexdigest(),
                resolution=8192, mean=d.mean(), low=lo, high=hi,
                changed_models=sum(1-r["same_structure"] for r in rows),
                changed_logits=int(sum(r["changed_logits"] for r in rows)))
    return {"precision.csv": content, "precision.json": rh.h.encode(info)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/033"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    outputs = compute(args.out)
    for name, data in outputs.items():
        path = args.out / name
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"{name} differs")
    print(outputs["precision.json"].decode())


if __name__ == "__main__":
    main()
