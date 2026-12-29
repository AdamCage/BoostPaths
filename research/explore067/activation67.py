"""Count how often optimizing the pair's validation scale affects the recorded 067 fits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
from analysis67 import HERE, SPLIT, compare, load, output, stop
from budget67 import digest, jobs, profile, ss, stream_seed
from scout66 import init
from shrink67 import step

from boostpaths import blendpair as bp


def one(item):
    j, r = item
    meta, x, y, test, yt, folds, seed = ss.real(j)
    old_sum = np.zeros(len(test))
    new_sum = np.zeros(len(test))
    info = []
    if not r.step:
        assert r.fallback
        return info, {
            **{k: meta[k] for k in SPLIT},
            "original": r.loss,
            "alternate": r.loss,
            "changed": 0,
            "models": 0,
        }
    original = bp.evidence
    target = bp.targeted
    for i in range(r.step):
        sv = {}
        blocks = {}

        def evidence(*args, sv=sv):
            scores = original(*args)
            for k, rec in scores.items():
                sv.setdefault(k, np.zeros(2))[:] += rec
            return scores

        def remember(a, b, g, d, blocks=blocks):
            blocks.update(d)
            return target(a, b, g, d)

        s = stream_seed(seed, i)
        with (
            patch.object(bp, "evidence", evidence),
            patch.object(bp, "targeted", remember),
        ):
            model = bp.BlendPairBoost(seed=s).fit(x, y, folds=folds)
        assert set(sv) == set(model.gains_)
        gains = {}
        for k, (u, v) in sv.items():
            assert abs(model.gains_[k] - (u - 0.5 * v)) < 1e-10
            a = step(u, v)
            gains[k] = a * u - 0.5 * a * a * v
            assert gains[k] >= model.gains_[k] - 1e-10
        old = model.decision_function(test)
        old_sum += old
        refit, w = target(x, y, gains, blocks)
        before = int(model.target_ is not None)
        model.target_ = refit
        model.target_weight_ = w
        new = model.decision_function(test)
        new_sum += new
        info.append(
            {
                **{k: meta[k] for k in SPLIT},
                "p": x.shape[1],
                "member": i,
                "seed": s,
                "n": len(sv),
                "before": before,
                "after": int(refit is not None),
                "h": max(model.gains_.values(), default=0.0),
                "h_opt": max(gains.values(), default=0.0),
                "changed": int(not np.array_equal(old, new)),
            }
        )
    assert digest(old_sum / r.step) == r.digest
    loss = ss.study.metrics(yt, new_sum / r.step)["loss"]
    return info, {
        **{k: meta[k] for k in SPLIT},
        "original": r.loss,
        "alternate": loss,
        "changed": int(not np.array_equal(old_sum, new_sum)),
        "models": int(r.step),
    }


def summarize(x, q, frame):
    assert len(x) == frame.step.sum() and len(q) == len(frame)
    assert not x.duplicated([*SPLIT, "member"]).any() and not q.duplicated(SPLIT).any()
    np.testing.assert_allclose(
        q.set_index(SPLIT).loc[frame.index, "original"],
        frame.loss,
        rtol=0.0,
        atol=1e-13,
    )
    for name, f in [
        ("all", x),
        ("p<=6", x[x.p <= 6]),
        ("7..64", x[x.p.between(7, 64)]),
        ("p>64", x[x.p > 64]),
    ]:
        if f.empty:
            continue
        table = q if name == "all" else q[q.task.isin(f.task)]
        tasks = table.groupby("task")[["alternate", "original"]].mean()
        yield {
            "scope": name,
            "models": len(f),
            "approved": (f.h > np.log(2)).sum(),
            "eligible": (f.h_opt > np.log(2)).sum(),
            "pass24": (f.h > np.log(24)).sum(),
            "pass24_opt": (f.h_opt > np.log(24)).sum(),
            "hmax": f.h.max(),
            "optmax": f.h_opt.max(),
            "original": f.before.sum(),
            "alternate": f.after.sum(),
            "changed": f.changed.sum(),
            **compare(tasks.alternate, tasks.original),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    z, _, cap = load("transfer")
    f = stop(z, "cpu", cap).query("model=='Blend'").set_index(SPLIT)
    if args.check:
        x = pd.read_csv(HERE / "activation_rows.csv")
        q = pd.read_csv(HERE / "activation_splits.csv")
    else:
        items = [(j, f.loc[j[:4]]) for j in jobs(*profile("transfer")[1:])]
        with ProcessPoolExecutor(args.workers, initializer=init) as pool:
            results = list(pool.map(one, items))
        x = pd.DataFrame([row for rows, _ in results for row in rows])
        q = pd.DataFrame([rec for _, rec in results])
        output(x, "activation_rows", False)
        output(q, "activation_splits", False)
    summary = pd.DataFrame(summarize(x, q, f))
    output(summary, "activation_summary", args.check)
    print(summary.iloc[:, :13].to_string(index=False))
