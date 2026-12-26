"""First-use and structural interventions for the paired 33-tree experiment.

Run from the repository root with PYTHONPATH=src. The main simulator is
independent. A small numerical check uses boostpaths.phase_model.fit_path.
"""
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import erf, prod, sqrt
from pathlib import Path
from typing import NamedTuple

for pool_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[pool_name] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import logsumexp, ndtri, softmax
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).parent
REPS, N, NT, T = 192, 128, 2048, 33
TASKS, WORLDS = (1, 2, 3, 8), ("additive", "interaction")
SEED = 91260833
HEADS = ("natural", "common", "known")
METRICS = (
    "err", "coverage", "miss_floor", "visible_err", "risk", "constant", "H", "size",
    "first", "both", "any", "complete", "time_left", "used_trees", "reuses", "noise",
    "first1", "first2", "use1", "use2", "err1", "err2", "short_leaf", "empty_leaf",
)


class Scene(NamedTuple):
    k: int
    world: str
    r: int
    seed: int
    x: np.ndarray
    y: np.ndarray
    truth: np.ndarray
    A: np.ndarray
    groups: tuple


class Structure(NamedTuple):
    index: np.ndarray
    count: np.ndarray
    moments: np.ndarray
    seen: np.ndarray
    splits: int
    noise: int


def target(k):
    f = np.array([[1.], [.6]]) / sqrt(1.36)
    if k == 1:
        return f
    if k == 2:
        return f * np.array([.8, -.8])
    a = (2*np.pi/k)*np.arange(k)
    return np.array([np.cos(a), np.sin(a)])


def sample(job):
    k, world, r = job
    i, j = TASKS.index(k), WORLDS.index(world)
    rng = np.random.default_rng([SEED, i, j, r])
    x = rng.normal(size=(N + NT, 12))
    groups = ((0,), (1,)) if world == "additive" else ((0, 2), (1, 3))
    signal = np.column_stack([np.sign(x[:, axes].prod(axis=1)) for axes in groups])
    a = target(k)
    f = signal @ a
    if k == 1:
        y = f[:N] + rng.normal(size=(N, 1))
        truth = f[N:]
    else:
        p = softmax(f, axis=1)
        idx = (rng.random((N, 1)) > p[:N].cumsum(axis=1)[:, :-1]).sum(axis=1)
        y, truth = np.eye(k)[idx], p[N:]
    return Scene(k, world, r, SEED + 100*((2*i+j)*REPS+r),
                 x.astype(np.float32), y, truth, a, groups)


def cdf(x):
    return .5*(1+erf(x/sqrt(2)))


def leaf_moments(boxes, groups):
    # Each box maps active input columns to lower and upper bounds.
    # Integrate the ideal real-valued threshold rules (without float32 input rounding).
    weights = np.zeros((2, len(boxes)))
    seen = np.zeros(2, dtype=bool)
    total = 0.
    for leaf, box in enumerate(boxes):
        bounds = {a: (cdf(lo), cdf(hi)) for a, (lo, hi) in box.items()}
        total += prod(hi-lo for lo, hi in bounds.values())
        for j, axes in enumerate(groups):
            if all(a in box for a in axes):
                seen[j] = True
                weights[j, leaf] = prod(
                    abs(hi-.5)-abs(lo-.5) if a in axes else hi-lo
                    for a, (lo, hi) in bounds.items())
    assert abs(total-1.) < 1e-12
    assert np.abs(weights.sum(axis=1)).max() < 1e-12
    return weights, seen


def forced(scene, t):
    axes = scene.groups[t-1]
    signs = list(product((False, True), repeat=len(axes)))
    boxes = [{a: ((0., np.inf) if sign else (-np.inf, 0.))
              for a, sign in zip(axes, row, strict=True)} for row in signs]
    idx = np.zeros(len(scene.x), np.int32)
    for axis in axes:
        idx = 2*idx + (scene.x[:, axis] > 0)
    weights, seen = leaf_moments(boxes, scene.groups)
    counts = np.bincount(idx[:N], minlength=len(signs))
    assert seen[t-1] and seen.sum() == 1
    return Structure(idx, counts, weights, seen, len(boxes)-1, 0)


def search(scene, t, response):
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=6, random_state=scene.seed+t)
    tree.fit(scene.x[:N], response)
    obj = tree.tree_
    boxes, leaves = [], []

    def walk(node, box):
        if obj.children_left[node] < 0:
            boxes.append(box)
            leaves.append(node)
            return
        axis, cut = obj.feature[node], obj.threshold[node]
        lo, hi = box.get(axis, (-np.inf, np.inf))
        assert lo < cut < hi
        walk(obj.children_left[node], {**box, axis: (lo, cut)})
        walk(obj.children_right[node], {**box, axis: (cut, hi)})

    walk(0, {})
    coeff, seen = leaf_moments(boxes, scene.groups)
    mapping = np.full(obj.node_count, -1, np.int32)
    mapping[leaves] = np.arange(len(leaves))
    idx = mapping[tree.apply(scene.x)]
    assert idx.min() >= 0
    counts = np.bincount(idx[:N], minlength=len(leaves))
    assert counts.min() >= 6
    relevant = set().union(*scene.groups)
    outside = sum(a >= 0 and a not in relevant for a in obj.feature)
    plan = Structure(idx, counts, coeff, seen, len(leaves)-1, int(outside))
    return plan, obj.value[leaves].reshape(-1, scene.k)


def refit_weights(plan, response):
    sums = np.zeros((len(plan.count), response.shape[1]))
    np.add.at(sums, plan.index[:N], response)
    return sums / np.maximum(plan.count[:, None], 1)


def risk(scene, scores):
    if scene.k == 1:
        return 1. + np.square(scores - scene.truth).mean()
    return (logsumexp(scores, axis=1) - (scores * scene.truth).sum(axis=1)).mean()


def fit(scene, head, push, locked=None, delay=None):
    z = np.full((len(scene.x), scene.k), scene.y.mean() if scene.k == 1 else 0.)
    constant = risk(scene, z[N:])
    prev = np.zeros_like(scene.y)
    steps = []
    seen_at = np.full(2, T+1)
    uses = np.zeros(2, dtype=int)
    total = outside = touches = short = empty = 0
    tv, bend = np.zeros(N), np.zeros(N)
    a = np.zeros_like(scene.A)
    begin = (1 if head == "natural" else 2) if delay is None else delay
    for t in range(1, T+1):
        score = z[:N]
        e = scene.y - (score if scene.k == 1 else softmax(score, axis=1))
        response = (1. if t == 1 else 1.25)*(.08*scene.k*e)
        if push and t > begin:
            response -= .25 * prev
        if locked is not None:
            plan = locked[t-1]
            values = refit_weights(plan, response)
        elif head == "known" and t <= 2:
            plan = forced(scene, t)
            values = refit_weights(plan, response)
        else:
            plan, values = search(scene, t, response)
        steps.append(plan)
        short += int((plan.count < 6).sum())
        empty += int((plan.count == 0).sum())
        a += plan.moments @ values
        seen_at[plan.seen] = np.minimum(seen_at[plan.seen], t)
        uses += plan.seen
        touches += int(plan.seen.any())
        total += plan.splits
        outside += plan.noise
        v = values[plan.index]
        z += v
        if t > 1:
            bend += np.linalg.norm(v[:N] - prev, axis=1)
            tv += np.linalg.norm(v[:N], axis=1)
        prev = v[:N]
    if scene.k > 1:
        assert np.max(np.abs(z.sum(axis=1))) < 1.e-11
    denom = np.square(scene.A).sum()
    err = np.square(a - scene.A).sum(axis=1)/denom
    missing = np.square(scene.A[uses == 0]).sum()/denom
    assert abs(err[uses == 0].sum() - missing) < 1.e-13
    h = np.divide(bend, tv, out=np.zeros_like(tv), where=tv > 1.e-12)
    row = dict(err=err.sum(), coverage=(a*scene.A).sum()/denom, miss_floor=missing,
               visible_err=err.sum()-missing, risk=risk(scene, z[N:]), constant=constant,
               H=h.mean(), size=tv.mean()/(T-1), first=seen_at.min(), both=seen_at.max(),
               any=int(uses.max()>0), complete=int(uses.min()>0),
               time_left=max(0, T-seen_at.max()), used_trees=touches,
               reuses=np.maximum(uses-1, 0).sum(), noise=outside/max(1, total),
               first1=seen_at[0], first2=seen_at[1], use1=uses[0], use2=uses[1],
               err1=err[0], err2=err[1], short_leaf=short, empty_leaf=empty)
    assert tuple(row) == METRICS
    return row, steps, z


def one(job):
    s = sample(job)
    rows = []
    for head in HEADS:
        if head != "common":
            fast, fplan, fz = fit(s, head, False)
        push, pplan, pz = fit(s, head, True)
        fp = fit(s, head, True, locked=fplan)[0]
        pf = fit(s, head, False, locked=pplan)[0]
        arms = {"ff": fast, "pp": push, "fp": fp, "pf": pf}
        shared = 1 if head == "natural" else 2
        for left, right in zip(fplan[:shared], pplan[:shared], strict=True):
            assert np.array_equal(left.index, right.index)
        if head == "natural":
            after = fast if fast["both"] >= T else fit(s, head, True, delay=fast["both"])[0]
            assert after["first"] == fast["first"] and after["both"] == fast["both"]
            arms["after"] = after
        else:
            for name in ("first", "both", "any", "complete", "reuses", "used_trees"):
                assert fast[name] == fp[name] and push[name] == pf[name]
        for key, row in arms.items():
            rows.append(dict(k=s.k, world=s.world, repeat=s.r, head=head, arm=key, **row))
    return rows


def checks():
    from boostpaths.phase_model import fit_path

    discrepancy = frozen = 0.
    for k, world in product(TASKS, WORLDS):
        s = sample((k, world, 0))
        for mode in ("fast", "push"):
            push = mode == "push"
            row, plan, z = fit(s, "natural", push)
            y = s.y.argmax(axis=1) if k > 1 else s.y[:, 0]
            other = fit_path(s.x[:N], y, s.x[N:], k, mode, s.seed)[T]
            discrepancy = max(discrepancy, float(np.max(np.abs(other-z))))
            rebuilt = fit(s, "natural", push, locked=plan)[2]
            frozen = max(frozen, float(np.max(np.abs(rebuilt-z))))
        for t in (1, 2):
            p = forced(s, t)
            index = p.index[:N]
            assert np.array_equal(np.bincount(index, minlength=len(p.count)), p.count)
            val = np.array([prod(sign) for sign in product((-1, 1),
                           repeat=len(s.groups[t-1]))])
            np.testing.assert_allclose(p.moments @ val, np.eye(2)[t-1], atol=1e-14)
    assert max(discrepancy, frozen) < 1e-12
    return dict(max_phase_model_error=discrepancy, max_same_schedule_replay_error=frozen)


def summarize(data):
    means = data.groupby(["k", "world", "head", "arm"])[list(METRICS)].mean().reset_index()
    rows = []
    for (k, world), group in data.groupby(["k", "world"]):
        views = {(h, arm): a.set_index("repeat")[list(METRICS)].sort_index()
                 for (h, arm), a in group.groupby(["head", "arm"])}
        contrasts = {}
        for head in HEADS:
            fast, push, fp, pf = (views[head, arm] for arm in ("ff", "pp", "fp", "pf"))
            contrasts[head] = push - fast
            contrasts[head + "_weights_fast"] = fp-fast
            contrasts[head + "_structure_push"] = push-fp
            contrasts[head + "_weights_push"] = push-pf
            contrasts[head + "_structure_fast"] = pf-fast
            for name in ("fast", "push"):
                np.testing.assert_allclose(contrasts[head],
                    contrasts[head+"_weights_"+name] + contrasts[head+"_structure_"+
                    ("fast" if name == "push" else "push")], atol=1e-13)
        contrasts["after"] = views["natural", "after"]-views["natural", "ff"]
        contrasts["interaction_known_common"] = contrasts["known"]-contrasts["common"]
        for name, diff in contrasts.items():
            assert diff.shape == (REPS, len(METRICS)) and np.isfinite(diff.values).all()
            avg, se = diff.mean(), diff.sem()
            for m in METRICS:
                primary = name == "known" and world == "interaction" and m == "err"
                z = ndtri(1-.05/(2*len(TASKS))) if primary else None
                rows.append(dict(k=k, world=world, contrast=name, metric=m, delta=avg[m],
                                 se=se[m], lo4=avg[m]-z*se[m] if primary else None,
                                 hi4=avg[m]+z*se[m] if primary else None,
                                 smaller=(diff[m]<0).sum(), equal=(diff[m]==0).sum()))
    return means, pd.DataFrame(rows)


def path(kind):
    return ROOT / ("discovery-"+kind+".csv")


def main():
    audit = checks()
    jobs = list(product(TASKS, WORLDS, range(REPS)))
    print("Checks", audit, "jobs", len(jobs), flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, block in enumerate(pool.map(one, jobs, chunksize=4), 1):
            rows.extend(block)
            if i % 96 == 0:
                print(i, "histories", flush=True)
    data = pd.DataFrame(rows)
    assert len(rows) == 13*len(jobs)
    assert not data.duplicated(["k", "world", "repeat", "head", "arm"]).any()
    means, contrasts = summarize(data)
    for table, kind in ((data, "runs"), (means, "means"), (contrasts, "contrasts")):
        table.to_csv(path(kind), index=False, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    print(contrasts[contrasts.lo4.notna()].to_string(index=False))
    audit.update(histories=len(jobs), records=len(rows), seed=SEED, numpy=np.__version__,
                 sklearn=sklearn.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    audit["sha256_LF"] = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for p in (ROOT/"discovery-design.md", Path(__file__),
                                    path("runs"), path("means"), path("contrasts"))}
    (ROOT/"discovery-checks.json").write_text(json.dumps(audit, indent=2)+"\n",
                                              encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
