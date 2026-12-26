"""Conditional-risk directions and stopping decisions in plain 65-tree boosting.

Run from the root with the regularization environment. Only aggregate outputs
are written. Histories and labels are generated afresh in memory.
"""
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import hashlib

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE.parent / "two_phase"))

import numpy as np
import pandas as pd
from scipy.stats import t as student
import scipy
import sklearn

import laws
from boostpaths.phase_model import fit_path


K = (1, 2, 3, 8)
WORLDS = ("additive", "interaction", "smooth", "rare")
SIZES = (128, 512)
R, FOLD, M = 384, 128, 1024
TRAIN_SEED, TEST_SEED = 73590145, 73590147
GRIDS = {"coarse": laws.GRID.copy(), "dense": np.arange(66)}
THRESHOLDS = (0., .001, .005)
N_INTERVALS = len(GRIDS["coarse"])-1
FAMILY = len(K)*len(WORLDS)*len(SIZES)
assert N_INTERVALS == 17 and FAMILY == 32
T_INDIV = student.isf(.025/(FAMILY*N_INTERVALS*M), R-1)
T_POLICY = student.isf(.025/(2*FAMILY), FOLD-1)


def train(k, world, n, r):
    w = WORLDS.index(world)
    rng = np.random.default_rng([TRAIN_SEED, w, k, r])
    law = laws.law(rng.normal(size=(512, 12)), k, world)
    if k == 1:
        y = law.target[:, 0] + rng.normal(size=512)
    else:
        y = np.sum(rng.random((512, 1)) > law.target.cumsum(axis=1)[:, :-1], axis=1)
    seed = TRAIN_SEED + 100*((w*len(K)+K.index(k))*R+r)
    return law.x[:n], y[:n], seed


def panel(k, world):
    rng = np.random.default_rng([TEST_SEED, WORLDS.index(world), k])
    test = laws.law(rng.normal(size=(M, 12)), k, world)
    x = test.x
    pair = np.full(M, world == "interaction")
    if world == "rare":
        pair[:] = test.groups["rare"]
    a = np.where(pair, x[:, 0]*x[:, 2], x[:, 0])
    b = np.where(pair, x[:, 1]*x[:, 3], x[:, 1])
    near = np.min(np.abs(x[:, :2]), axis=1) < .35
    near |= pair & (np.min(np.abs(x[:, 2:4]), axis=1) < .35)
    group = (a>0).astype(int) + 2*(b>0) + 4*near + 8*pair
    return test, group


def decisions(risks, groups):
    # Input is either (time, X), or (fit, time, X) for clairvoyant policies.
    point = risks.argmin(axis=-2)
    global_ = np.broadcast_to(risks.mean(axis=-1).argmin(axis=-1)[..., None], point.shape)
    grouped = np.empty_like(point)
    for label in np.unique(groups):
        members = groups == label
        grouped[..., members] = risks[..., members].mean(axis=-1).argmin(axis=-1)[..., None]
    return dict(global_=global_, group=grouped, point=point)


def evaluate(risks, chosen):
    index = np.broadcast_to(chosen, risks.shape[:-2] + (risks.shape[-1],))
    return np.take_along_axis(risks, index[..., None, :], axis=-2)[..., 0, :].mean(-1)


def policy_table(loss, grid, groups, meta):
    # Selection never uses C. Evaluate frozen selectors on C and compare
    # with a separately labeled clairvoyant selector for each C realization.
    q = loss[:, grid, :]
    train_a = q[:FOLD].mean(axis=0)
    train_b = q[FOLD:2*FOLD].mean(axis=0)
    train_ab = .5*(train_a+train_b)
    heldout = q[2*FOLD:]
    values, times = {}, {}
    for key, source in (("A", train_a), ("B", train_b), ("AB", train_ab), ("C_oracle", heldout)):
        times[key] = decisions(source, groups)
        values[key] = {level: evaluate(heldout, t) for level, t in times[key].items()}
    agg = dict(**meta, groups=len(np.unique(groups)), min_group=np.unique(groups, return_counts=True)[1].min())
    primary = meta["scale"] == "main" and meta["grid"] == "coarse"
    for level in ("global_", "group", "point"):
        name = level.rstrip("_")
        fit = evaluate(train_ab, times["AB"][level])
        held = values["AB"][level]
        oracle = values["C_oracle"][level]
        gain = values["AB"]["global_"]-held
        ceiling = values["C_oracle"]["global_"]-oracle
        known_fit = evaluate(train_ab, times["AB"]["global_"])-fit
        at, bt = grid[times["A"][level]], grid[times["B"][level]]
        chosen = grid[times["AB"][level]]
        difference = np.abs(at-bt)
        se = gain.std(ddof=1)/np.sqrt(FOLD)
        ci = primary and level != "global_"
        line = dict(self_risk=fit, heldout=held.mean(), optimism=held.mean()-fit,
                    apparent_gain=known_fit, gain=gain.mean(), gain_se=se,
                    lo64=gain.mean()-T_POLICY*se if ci else None,
                    hi64=gain.mean()+T_POLICY*se if ci else None,
                    gain_A=(values["A"]["global_"]-values["A"][level]).mean(),
                    gain_B=(values["B"]["global_"]-values["B"][level]).mean(),
                    retro=oracle.mean(), retro_gain=ceiling.mean(),
                    retro_gain_se=ceiling.std(ddof=1)/np.sqrt(FOLD),
                    choice_cost=(held-oracle).mean(),
                    stop=chosen.mean(), stop0=(chosen == 0).mean(), stop65=(chosen == 65).mean(),
                    equal_AB=(difference == 0).mean(), near_AB=(difference <= 4).mean(),
                    abs_AB=difference.mean(), median_AB=np.median(difference),
                    retro_stop=grid[times["C_oracle"][level]].mean())
        agg.update({f"{name}_{key}": val for key, val in line.items()})
    for key in ("AB", "C_oracle"):
        source = train_ab if key == "AB" else heldout
        fitted = [evaluate(source, chosen) for chosen in times[key].values()]
        assert all(np.all(l >= r - 1e-12) for l, r in zip(fitted, fitted[1:]))
    eligible = train_ab <= train_ab.min(axis=0)+.001
    first, last = grid[eligible.argmax(axis=0)], grid[::-1][eligible[::-1].argmax(axis=0)]
    width = last-first
    agg.update(near_span=width.mean(), near_span_median=np.median(width),
               near_count=eligible.sum(axis=0).mean(),
               near_disconnected=(np.diff(eligible.astype(int), axis=0).clip(min=0).sum(axis=0)
                                  + eligible[0] > 1).mean(),
               held_0=heldout[:, 0].mean(), held_65=heldout[:, -1].mean())
    # Distribution over time for visualization; always weight X equally.
    trows = []
    for i, step in enumerate(grid):
        trows.append(dict(**meta, step=step, mean_risk_ab=train_ab[i].mean(),
                          mean_risk_c=heldout[:, i].mean(), point=(times["AB"]["point"]==i).mean(),
                          group=(times["AB"]["group"]==i).mean(),
                          global_choice=int(times["AB"]["global_"][0]==i),
                          retro_point=(times["C_oracle"]["point"]==i).mean(),
                          retro_global=(times["C_oracle"]["global_"][:, 0]==i).mean()))
    return agg, trows


def one_sided(v, threshold):
    # Positive alternative for E[v] > threshold.
    excess = v.mean()-threshold
    se = v.std(ddof=1)/np.sqrt(len(v))
    if not se:
        return float(excess <= 0)
    return float(student.sf(excess/se, len(v)-1))


def update(tracker, signs):
    start, prev, count = tracker
    active = signs != 0
    count += ((prev != 0) & active & (prev != signs))
    mask = (prev == 0) & active
    start[mask] = signs[mask]
    prev[active] = signs[active]


def summarize_turns(tracker, label):
    start, _, changes = tracker
    metrics = dict(quiet=(start==0).mean(), falling=((start<0)&(changes==0)).mean(),
                   rising=((start>0)&(changes==0)).mean(),
                   single=((start<0)&(changes==1)).mean(),
                   reverse=((start>0)&(changes==1)).mean(), many=(changes>=2).mean())
    assert abs(sum(metrics.values())-1) < 1e-12
    metrics.update(mean_changes=changes.mean(), median_changes=np.median(changes))
    return {f"{label}_{key}": val for key, val in metrics.items()}


def direction(diff, cutoff):
    return (diff>cutoff).astype(np.int8) - (diff < -cutoff)


def intervals(loss, grid, meta):
    tables = []
    counts = []
    for tau in THRESHOLDS:
        main = meta["grid"] == "coarse" and meta["scale"] == "main" and tau == .001
        individual = np.zeros((3, R, M), dtype=np.int8)
        average = np.zeros((3, M), dtype=np.int8)
        rows = []
        for left, right in zip(grid[:-1], grid[1:], strict=True):
            threshold = tau*(right-left)/4
            d = loss[:, right, :]-loss[:, left, :]
            da = d[:2*FOLD].mean(axis=0)
            dc = d[2*FOLD:]
            sx = direction(d, threshold)
            sa = direction(da, threshold)
            update(individual, sx)
            update(average, sa)
            down, up = sa < 0, sa > 0
            mixed = min(down.mean(), up.mean()) >= .1
            neg = (sx<0).mean(axis=1)
            pos = (sx>0).mean(axis=1)
            mixed_r = ((neg >= .1) & (pos >= .1)).mean()
            inside = dc[:, down].mean(axis=1) if down.any() else None
            outside = dc[:, up].mean(axis=1) if up.any() else None
            c_sign = direction(dc.mean(axis=0), threshold)
            agree = (c_sign==sa) & (sa!=0)
            row = dict(**meta, tau=tau, left=left, right=right,
                       fitting_down=neg.mean(), fitting_up=pos.mean(), fitting_mixed=mixed_r,
                       down=down.mean(), up=up.mean(), mixed=int(mixed),
                       down_repeated=(agree & down).mean(), up_repeated=(agree & up).mean(),
                       held_down=inside.mean() if down.any() else None,
                       held_up=outside.mean() if up.any() else None,
                       held_down_se=inside.std(ddof=1)/np.sqrt(FOLD) if down.any() else None,
                       held_up_se=outside.std(ddof=1)/np.sqrt(FOLD) if up.any() else None)
            if main:
                p = (max(one_sided(-inside, threshold), one_sided(outside, threshold))
                     if mixed else 1.)
                p_adj = min(1., p*FAMILY*N_INTERVALS)
                mu = d.mean(axis=0)
                radius = T_INDIV*d.std(axis=0, ddof=1)/np.sqrt(R)
                row.update(joint_p=p, adjusted=p_adj, confirmed=int(p_adj<.05),
                           certain_down=(mu+radius < -threshold).mean(),
                           certain_up=(mu-radius > threshold).mean())
            rows.append(row)
        line = dict(**meta, tau=tau,
                    **summarize_turns(individual, "fit"), **summarize_turns(average, "avg"),
                    fit_mixed=np.mean([v["fitting_mixed"] for v in rows]),
                    mean_mixed=sum(v["mixed"] for v in rows))
        if main:
            line.update(confirmed=sum(v["confirmed"] for v in rows),
                        confirmed_points_both=sum(min(v["certain_down"], v["certain_up"])>0
                                                  for v in rows),
                        confirmed_points_10=sum(min(v["certain_down"], v["certain_up"])>=.1
                                                for v in rows))
        counts.append(line)
        tables.extend(rows)
    return tables, counts


def study(job):
    k, world, n = job
    test, group = panel(k, world)
    raw = np.empty((R, 66, M))
    weights = np.empty(R)
    absent = 0
    for r in range(R):
        x, y, seed = train(k, world, n, r)
        if k>1:
            absent += int(len(np.unique(y))<k)
        z = fit_path(x, y, test.x, k, "plain", seed)[:, n:]
        raw[r] = laws.conditional(z, test)
        weights[r] = laws.weight(y, k)
        if k > 1:
            assert abs(raw[r, 0].mean()-np.log(k)) < 1.e-12
        if r == 0:
            # Independent pointwise check against the loss expression.
            if k == 1:
                check = 1.+(z[:, :, 0]-test.target[:, 0])**2
            else:
                from scipy.special import log_softmax
                check = -(log_softmax(z, axis=-1)*test.target).sum(axis=-1)
            np.testing.assert_allclose(raw[r], check, rtol=0., atol=1e-12)
    assert np.isfinite(raw).all() and (raw >= test.floor-1e-12).all()
    out = dict(policies=[], times=[], intervals=[], turns=[])
    for scale in (("main", "raw") if k == 1 else ("main",)):
        loss = raw*weights[:, None, None] if scale == "main" and k == 1 else raw
        for label, grid in GRIDS.items():
            meta = dict(k=k, world=world, n=n, scale=scale, grid=label, absent=absent)
            p, t = policy_table(loss, grid, group, meta)
            d, switches = intervals(loss, grid, meta)
            out["policies"].append(p)
            out["times"].extend(t)
            out["intervals"].extend(d)
            out["turns"].extend(switches)
    return out


def path(label):
    return HERE/f"oracle-{label}.csv"


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    assert np.array_equal(GRIDS["coarse"], np.r_[0, 1:66:4])
    names = ("policies", "times", "intervals", "turns")
    combined = {name: [] for name in names}
    files = [Path(__file__), HERE/"oracle-design.md", Path(laws.__file__),
             ROOT/"src/boostpaths/phase_model.py"]
    source = {p.name: digest(p) for p in files}
    jobs = list(product(K, WORLDS, SIZES))
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, data in enumerate(pool.map(study, jobs), 1):
            for name in names:
                combined[name].extend(data[name])
            print(i, "of", len(jobs), jobs[i-1], flush=True)
    assert source == {p.name: digest(p) for p in files}
    for name in names:
        pd.DataFrame(combined[name]).to_csv(path(name), index=False, lineterminator="\n",
                                           float_format="%.13g")
    stamp = dict(fits=len(jobs)*R, histories=R, test_rows=M, train_seed=TRAIN_SEED,
                 test_seed=TEST_SEED, numpy=np.__version__, scipy=scipy.__version__,
                 sklearn=sklearn.__version__, pandas=pd.__version__,
                 t_individual=float(T_INDIV), t_policy=float(T_POLICY),
                 sha256_LF={**source, **{path(n).name:digest(path(n)) for n in names}})
    (HERE/"oracle-checks.json").write_text(json.dumps(stamp, indent=2)+"\n",
                                            encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
