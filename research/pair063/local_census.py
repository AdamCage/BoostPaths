"""063. Audit sparse recovery counts against all final-fit Gate trees."""

import argparse

from study063 import HERE, _margin, metrics, save, synthetic

# isort: split
import numpy as np
import pandas as pd

from boostpaths.maxbias import MaxBiasBoost
from boostpaths.symmetric import Profile, prepare, proposals

KEY = ["B", "p", "repeat", "law", "seed"]


def audit(args, rows):
    b, p, r, law, seed = args
    meta, x, y, test, truth, _, key = synthetic(b, p, r, law)
    assert key == seed
    full_seed = seed + 24576
    model = MaxBiasBoost(mode="gate")
    paths = model._run(x, y, full_seed)[0]
    raw = metrics(truth, _margin(paths, test), True)["loss"]
    prep = prepare(x)
    out = []
    for m, path in enumerate(paths):
        labels = proposals(
            prep,
            Profile(3, 16, 1.0, 512),
            full_seed if not m else [full_seed, 48307, m],
        )[:, :, :3, 0]
        # A tree must see both columns among proposals at distinct depths.
        eligible = np.zeros(512, bool)
        for i in range(3):
            for j in range(3):
                if i != j:
                    eligible |= (labels[:, i] == 0).any(1) & (labels[:, j] == 1).any(1)
        accepted = model.trace_[m, :, :, 2] > 0
        depth = (accepted * np.arange(1, 4)).max(axis=1)
        early = accepted.cumprod(axis=1).sum(axis=1)
        active = np.arange(3)[None, :] < depth[:, None]
        columns = np.where(active, path.splits, -1)
        both = (columns == 0).any(1) & (columns == 1).any(1)
        restored = depth > early
        assert not (both & ~eligible).any()
        # Reconstruct the sampling design independently of gate_steps.py.
        selected = np.zeros(512, bool)
        ts = np.arange(0, 512, 16) + np.random.default_rng(
            [full_seed, 62032, m]
        ).integers(16, size=32)
        selected[ts] = True
        out.append(
            np.column_stack((eligible, both, restored, restored & both, selected))
        )
    frame = np.array(out, dtype=int)
    for start, end, tag in [(0, 512, "all"), (0, 128, "first"), (384, 512, "last")]:
        window = frame[:, start:end, :]
        np.testing.assert_array_equal(
            window[window[:, :, 4] > 0, 2:4].sum(axis=0),
            rows.loc[tag, ["recover", "pair"]].to_numpy(dtype=int),
        )
    a, bth, rec, both_rec, n = frame.sum(axis=(0, 1))
    assert n == 96
    return dict(
        **meta,
        gate_raw=raw,
        trees=1536,
        offered=a,
        chosen=bth,
        restored=rec,
        restored_both=both_rec,
    )


def census():
    g = pd.read_csv(HERE / "gate_steps.csv")
    sample = g[(g.B == 128) & (g.law.isin(["xor", "switch"]))]
    results = [
        audit(key, rows.set_index("window")) for key, rows in sample.groupby(KEY)
    ]
    assert len(results) == 512
    source = pd.read_csv(HERE / "sim.csv").query("model == 'Gate'")
    frame = pd.DataFrame(results)
    check = frame.merge(source, on=KEY, how="left", validate="1:1")
    np.testing.assert_allclose(check.gate_raw, check.raw_loss, rtol=0, atol=1e-14)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    save("local_census", census(), args.check)
