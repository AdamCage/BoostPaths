"""Exploratory follow-up to 062. Replay the depth permutation control on development data."""

from pathlib import Path

from dev_controls import (
    HERE,
    fallback,
    np,
    perf_counter,
    run,
    score,
    study,
    threadpool_limits,
    vector_hash,
)
from prefix import PrefixBoost, shuffle


class Recorded(PrefixBoost):
    """Keep the per-fit depths without changing the estimator's training loop."""

    def _run(self, x, y, seed):
        paths, attempts = super()._run(x, y, seed)
        depth = np.stack([np.count_nonzero(p.splits >= 0, axis=1) for p in paths])
        available = np.count_nonzero(self.trace_[..., 3] > 0, axis=-1)
        assert depth.shape == available.shape == (3, 512)
        assert (depth <= available).all()
        self.audit.append((seed, len(y), depth, available))
        return paths, attempts


def depth_audit(gate, rand, seed):
    assert len(gate.audit) == len(rand.audit) == 4
    records = {}
    for k, (g, r) in enumerate(zip(gate.audit, rand.audit, strict=True)):
        fit_seed, n, depth, _ = g
        assert fit_seed == r[0] == seed + k * 8192
        assert n == r[1] and (n == 128) == (k == 3)
        proposed = np.stack([shuffle(d, fit_seed, m) for m, d in enumerate(depth)])
        np.testing.assert_array_equal(
            np.sort(proposed.reshape(-1, 16), axis=1),
            np.sort(depth.reshape(-1, 16), axis=1),
        )
        actual = r[2]
        np.testing.assert_array_equal(actual, np.minimum(r[3], proposed))
        name = ("inner0", "inner1", "inner2", "full")[k]
        clipped = actual < proposed
        records.update(
            {
                name + "_clipped": int(clipped.sum()),
                name + "_shortfall": int((proposed - actual).sum()),
                name + "_changed": int(np.count_nonzero(actual != depth)),
                name + "_blocks": int(
                    np.count_nonzero(clipped.reshape(-1, 16).any(axis=1))
                ),
                name + "_gate": int(depth.sum()),
                name + "_rand": int(actual.sum()),
            }
        )
    return records


def evaluate(job):
    meta = study.metadata(job)
    _, _, _, _, x, y, tr, te, folds, seed = job
    x, y, xt, yt = x[tr], y[tr], x[te], y[te]
    if not folds:
        rows = fallback(meta, ("Rand",), y, yt)
        rows[0].update(gate_raw=rows[0]["raw_hash"], gate_cal=rows[0]["cal_hash"])
        return rows
    with threadpool_limits(limits=1):
        objects = []
        for mode in ("gate", "rand"):
            obj = Recorded(mode=mode, seed=seed)
            obj.audit = []
            t0 = perf_counter()
            obj.fit(x, y, folds=folds)
            raw = obj.raw_margin(xt)
            a, b = obj.coef_
            cal = a * raw + b
            elapsed = perf_counter() - t0
            objects.append(obj)
            if mode == "gate":
                gate_raw, gate_cal = vector_hash(raw), vector_hash(cal)
        info = depth_audit(*objects, seed)
        return [
            score(
                meta,
                "Rand",
                yt,
                raw,
                cal,
                a,
                b,
                elapsed,
                choice=-1,
                gate_raw=gate_raw,
                gate_cal=gate_cal,
                **info,
            )
        ]


if __name__ == "__main__":
    run("random_dev", ("Rand",), None, evaluate, [Path(__file__), HERE / "prefix.py"])
