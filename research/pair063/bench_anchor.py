"""063 post hoc audit. Can the Gate anchor clear the previously fixed thresholds alone?"""

import argparse

import numpy as np
import pandas as pd
from bench_fit import HERE, study, vectors

from boostpaths.pairboost import _margin, gate_paths


def variants(x, y, test, seed):
    anchor = _margin(gate_paths(x, y, seed), test)
    b = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
    return np.column_stack([anchor, 0.75 * anchor + 0.25 * b])


def records():
    targets = study.read(HERE / "bench_target_cases.csv").query('model=="PairGate"')
    timing = study.read(HERE.parent / "gate062" / "dev_timing.csv").query(
        'model=="Gate" and trial==0'
    )
    expected = study.read(HERE / "real.csv").query('panel=="dev" and model=="Gate"')
    hashes = timing.set_index(["task", "repeat"]).raw_hash.to_dict()
    assert len(hashes) == 14
    rows = []
    for job in study.jobs("development"):
        _, task, r, _, xx, yy, tr, te, folds, seed = job
        if (task, r) not in hashes:
            continue
        x, y, test = np.asarray(xx[tr], float), np.asarray(yy[tr], float), xx[te]
        oof = np.full((128, 2), np.nan)
        for k, (a, v) in enumerate(folds):
            oof[v] = variants(x[a], y[a], x[v], seed + 8192 * k)
        assert np.isfinite(oof).all()
        cv = np.mean(np.logaddexp(0.0, oof) - y[:, None] * oof, axis=0)
        z = variants(x, y, test, seed + 24576)
        assert vectors(z[:, 0]) == hashes[task, r]
        loss = np.mean(np.logaddexp(0.0, z) - yy[te, None] * z, axis=0)
        old = expected[(expected.task == task) & (expected.repeat == r)].raw_loss.item()
        np.testing.assert_allclose(loss[0], old, rtol=0.0, atol=1.0e-12)
        for j, name in enumerate(("Gate", "GatePrior")):
            for t in targets[targets.task == task].itertuples(index=False):
                rows.append(
                    {
                        "task": task,
                        "repeat": r,
                        "model": name,
                        "reference": t.reference,
                        "defined": t.defined,
                        "T": t.T,
                        "hit": t.defined and cv[j] <= t.T,
                        "oof_loss": cv[j],
                        "raw_loss": loss[j],
                        "pairgate_hit": t.hit,
                        "pairgate_oof": t.oof_loss,
                        "pairgate_raw": t.raw_loss,
                    }
                )
    data = pd.DataFrame(rows)
    assert len(data) == 56
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frame = records()
    dest = HERE / "bench_anchor.csv"
    if args.check:
        pd.testing.assert_frame_equal(
            study.read(dest),
            frame,
            check_dtype=False,
            check_exact=False,
            atol=1.0e-11,
            rtol=1.0e-10,
        )
    else:
        frame.to_csv(dest, index=False, float_format="%.17g", lineterminator="\n")
    for key, g in frame.groupby(["reference", "model"]):
        print(
            key,
            "hits",
            int(g.hit.sum()),
            "of",
            int(g.defined.sum()),
            "logloss",
            g.raw_loss.mean(),
            "PairGate minus anchor",
            (g.pairgate_raw - g.raw_loss).mean(),
            "wins",
            (g.pairgate_raw < g.raw_loss).sum(),
            "different hits",
            g.task[g.pairgate_hit != g.hit].tolist(),
        )
