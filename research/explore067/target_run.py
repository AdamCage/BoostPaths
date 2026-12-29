"""067. Targeted refits on the original 066 pilot only."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "signal066"))
import numpy as np
import pandas as pd
from data66 import cases, unpack
from gain66 import path
from marginal_run import signal
from scale66 import KEY, read, risk
from scipy.stats import t
from scout66 import init
from target67 import proposals, select, term

from boostpaths.decisionpair import baseline

MODES = list(product(("term", "local"), (0, 2, 8, 24), ("soft", "full")))
PRIMARY = "term_8_soft"


def run(j):
    x, y, test, yt, folds, seed = unpack(j)
    y0, t0, cv, full, _, fb = read(j)
    assert (
        np.array_equal(y, y0)
        and np.array_equal(yt, t0)
        and bool(fb) == (not bool(folds))
    )
    start = time.perf_counter_ns()
    if fb:
        scores = {}
        z = q = np.full(len(yt), baseline(y))
    else:
        with np.load(path(j), allow_pickle=False) as g:
            assert int(g["seed"]) == seed
            pair = g["pred"][:, :2]
            count = g["counts"][0, 0]
        _, z = signal(y, cv, full, full[:, 6:8])
        _, q = signal(y, cv, full, pair)
        start = time.perf_counter_ns()
        scores = proposals(x, y, folds, seed, cv)
        assert count == sum(rec[0] > np.log(2) for rec in scores.values())
    elapsed = (time.perf_counter_ns() - start) / 1e6
    base = dict(
        zip(KEY, j[:4], strict=True),
        p=x.shape[1],
        fb=int(fb),
        nominated=len(scores),
        ms=elapsed,
        signal=risk(yt, q),
        fresh=risk(yt, z),
    )
    preds = {}
    result = []
    for kind, cut, weight in MODES:
        key, h, s = select(scores, kind)
        chosen = key is not None and (not cut or h > np.log(cut))
        w = (s if weight == "soft" else 1.0) if chosen else 0.0
        if key not in preds and w > 0:
            model = term(x, y, key)
            preds[key] = None if model is None else model.margin(test)
        used = w > 0 and preds[key] is not None
        d = preds[key] * w if used else 0.0
        changed = int(np.max(np.abs(d)) > 1.0e-10)
        pair = key if chosen else (-1, -1)
        result.append(
            dict(
                **base,
                model=f"{kind}_{cut}_{weight}",
                x1=pair[0],
                x2=pair[1],
                approved=int(chosen),
                used=int(used),
                weight=w if used else 0.0,
                changed=changed,
                target=changed * int(pair == (0, 1)),
                risk=risk(yt, z + d),
                extra=risk(yt, q + d),
            )
        )
    return result


def compare(a, b):
    v = a - b
    n = len(v)
    e = t.ppf(0.975, n - 1) * v.std() / np.sqrt(n)
    loo = (v.sum() - v) / (n - 1)
    return {
        "n": n,
        "loss": a.mean(),
        "reference": b.mean(),
        "delta": v.mean(),
        "lo": v.mean() - e,
        "hi": v.mean() + e,
        "wins": (v < -1e-12).sum(),
        "losses": (v > 1e-12).sum(),
        "loo_high": loo.max(),
        "loo_low": loo.min(),
    }


def aggregate(frame):
    assert frame.groupby(KEY).size().eq(len(MODES)).all()
    assert not frame.duplicated([*KEY, "model"]).any()
    assert (
        (frame.target <= frame.changed).all()
        and (frame.changed <= frame.used).all()
        and (frame.used <= frame.approved).all()
    )
    assert frame.loc[frame.fb == 1, "used"].eq(0).all()
    f = frame[frame.panel != "sim"]
    v = frame[frame.panel == "sim"]
    assert f.task.nunique() == 67 and len(v) == 480 * len(MODES)
    groups = [
        ("all", f),
        *v.groupby("task"),
        ("three", v[v.task.isin(["switch", "shift", "xor"])]),
    ]
    for group, g in groups:
        unit = "task" if group == "all" else "repeat"
        for b, temp in [(0, g), *g.groupby("B")]:
            for name, m in temp.groupby("model"):
                z = m.groupby(unit)[["signal", "fresh", "risk", "extra"]].mean()
                for left, right in [
                    ("risk", "signal"),
                    ("risk", "fresh"),
                    ("extra", "signal"),
                ]:
                    yield dict(
                        group=group,
                        B=b,
                        model=name,
                        left=left,
                        right=right,
                        **compare(z[left], z[right]),
                        splits=len(m),
                        approved=m.approved.sum(),
                        used=m.used.sum(),
                        changed=m.changed.sum(),
                        target=m.target.sum(),
                    )


def audit(x):
    for tag in ("pilot", "synthetic"):
        a = pd.read_csv(HERE.parent / "signal066" / f"refine_{tag}.csv.gz")
        a = a.query("mode==3 and hi==1.125 and policy in ['g2','fresh']").pivot(
            index=KEY, columns="policy", values="loss"
        )
        pilot = x[x.model == PRIMARY].set_index(KEY).loc[a.index]
        for col, other in [("signal", "g2"), ("fresh", "fresh")]:
            np.testing.assert_allclose(pilot[col], a[other], rtol=0.0, atol=1e-9)
    print("Validated both baselines", len(x))


def save(x, check):
    audit(x)
    out = pd.DataFrame(aggregate(x))
    dest = HERE / "target_summary.csv"
    if check:
        pd.testing.assert_frame_equal(
            out, pd.read_csv(dest), check_dtype=False, rtol=1e-9, atol=1e-10
        )
    else:
        out.to_csv(dest, index=False, float_format="%.17g")
    print(
        out.query("B==0 and model==@PRIMARY and left=='risk' and right=='signal'")
        .round(6)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    file = HERE / "target_rows.csv.gz"
    if args.check:
        x = pd.read_csv(file)
    else:
        js = [j for stage in ("pilot", "synthetic") for j in cases(stage)]
        with ProcessPoolExecutor(args.workers, initializer=init) as pool:
            x = pd.DataFrame([r for group in pool.map(run, js) for r in group])
        x.to_csv(
            file,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    save(x, args.check)
