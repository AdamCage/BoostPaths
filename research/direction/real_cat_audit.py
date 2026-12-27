"""Verify CatBoost controls and summarize task-weighted calibration effects."""
import argparse
import json
import platform
import sys
from hashlib import sha256

import scipy
import sklearn
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import t as student

from real_cat import (HERE, OLD, REF, OUT, TEMP, LOSSES, SCORE, jobs, archive, load_check,
                      cv_affine, catboost, np, pd)

sys.path.insert(0, str(OLD))
import mixture


ROOT = HERE.parents[1]
META = HERE / "real_cat_meta.json"
TABLE = HERE / "real_cat_summary.csv"


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sources():
    manifest = json.loads((REF / "manifest.json").read_text())
    paths = [ROOT / "experiments" / "054.json", OLD / "mixture_runs.csv",
             OLD / "mixture.py", REF / "manifest.json", REF / "splits.csv", REF / "choices.csv",
             HERE / "real_cat_design.md", HERE / "real_data.py", HERE / "real_cat.py",
             HERE / "real_cat_audit.py"]
    for key in ("choices.csv", "splits.csv"):
        assert digest(REF / key) == manifest["artifacts"][key]
    for key in ("experiments/054.json", "src/boostpaths/label_budget.py",
                "src/boostpaths/holdout_data.py", "src/boostpaths/random_sources.py"):
        assert digest(ROOT / key) == manifest["inputs"][key]
    return dict(python=platform.python_version(), catboost=catboost.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                numpy=np.__version__, sha256_lf={p.relative_to(ROOT).as_posix():digest(p)
                                              for p in paths})


def calibrator_test():
    rng = np.random.default_rng(62561)
    slopes = []
    for n in (64, 128, 256, 512):
        y = rng.integers(0, 2, n)
        p = rng.normal(size=57)
        for z in (rng.normal(size=n), y*2.-1, 1.-y*2., np.zeros(n)):
            a, b = cv_affine(z, y)
            slopes.append(a)
            np.testing.assert_allclose(expit(a*p+b), mixture.calibrate(z,y,p), rtol=0., atol=1e-14)
    assert 0. in slopes and max(slopes)>1.


def check(frame, data, complete):
    _, _, ref = archive(data)
    load_check(frame, data, ref, complete)
    base = frame.query("series=='base'").set_index(["task", "repeat"])
    assert len(base) == len(ref)
    fresh = base[base.source == "refit"]
    print("Maximum replay deviation", abs(fresh[LOSSES] - ref.loc[fresh.index, LOSSES]).max().max())
    archived = base[base.source == "archive"]
    loss0 = []
    for row in archived.itertuples():
        b = brentq(lambda w: 128*expit(w) - row.n_positive + 8*w, -20., 20.)
        loss0.append(np.logaddexp(0., b) - b*row.n_eval_positive / row.n_eval)
    gap = abs(archived.std_cal - loss0).min()
    print("Minimum distance to fitted zero-slope loss", gap)
    assert gap > 1e-6 and np.array_equal(archived.auc_std_full, archived.auc_std_cal)
    assert (fresh.slope >= 0).all()
    assert (frame.query("source=='constant'").std_cal == frame.query("source=='constant'").std_full).all()
    slots = {}
    for series, task, r, B, x, y, tr, te, folds, seed in data:
        if series == "sizes":
            slots.setdefault((task, r), {})[B] = tr, te, seed
    for choices in slots.values():
        tr, te, seed = choices[512]
        for B, (sub, test, s) in choices.items():
            assert s == seed and np.array_equal(tr[:B], sub) and np.array_equal(te, test)
    if complete:
        assert len(slots) == 88
        assert frame.fallback.sum() == 4
        nonconstant = frame[frame.source=="refit"]
        assert np.all(nonconstant.slope >= 0)
        print("Zero slopes on refit rows", (nonconstant.slope == 0).sum())


def summary(frame):
    rows = []
    for (series, B), g in frame.groupby(["series", "B"]):
        tasks = g.groupby("task")[SCORE].mean()
        n = len(tasks)
        d = tasks.std_cal - tasks.std_full
        half = student.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n)
        fits = g[g.source == "refit"]
        rows.append(dict(series=series, B=B, tasks=n, rows=len(g), **tasks.mean().to_dict(),
                         difference=d.mean(), lower=d.mean()-half, upper=d.mean()+half,
                         wins=int((d < -1e-12).sum()), harmed01=int((d > .01).sum()),
                         median=d.median(), min=d.min(), max=d.max(),
                         fallback=int(g.fallback.sum()), timed=len(fits),
                         median_seconds_cal=fits.seconds_cal.median(),
                         median_seconds_full=fits.seconds_full.median()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    meta = sources()
    calibrator_test()
    frame = pd.read_csv(TEMP if args.checkpoint else OUT)
    check(frame, list(jobs()), not args.checkpoint)
    if args.checkpoint:
        return
    table = summary(frame)
    print(table.round(7).to_string(index=False))
    if args.save:
        table.to_csv(TABLE, index=False, lineterminator="\n")
        META.write_text(json.dumps(meta, indent=2)+"\n",encoding="utf-8")
    else:
        assert json.loads(META.read_text()) == meta
        pd.testing.assert_frame_equal(table,pd.read_csv(TABLE),atol=1.e-12,rtol=0.)


if __name__ == "__main__":
    main()
