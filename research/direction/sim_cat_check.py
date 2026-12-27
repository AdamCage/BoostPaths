"""Verify the binary simulations and reproduce selected scores via mixture.predict."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product

from sim_cat import KEYS, META, RUNS, WORLDS, draw, expit, metadata, np, read, test_labels, threadpool_limits
from sim_cat_retry import CHECK, failures, sources
from mixture import predict as reference


def law_moments(world, points):
    """Population moments from an independent specification of the signal distribution."""
    signs = np.array(list(product((-1., 1.), repeat=3)))
    weights = np.array([1.3, .85, .55])
    a = signs @ weights
    if world in ("linear", "rare"):
        t, w = np.polynomial.hermite_e.hermegauss(points)
        w = w / np.sqrt(2*np.pi)
        if world == "linear":
            z = t*np.linalg.norm(weights)
        else:
            z = np.r_[-4.5+.9*t, -1.25+np.hypot(.9,.8)*t]
            w = np.r_[.9*w, .1*w]
    else:
        z = np.zeros(1) if world == "null" else np.r_[.15*a, 1.8*a] if world == "contrast" else a
        w = np.full(len(z), 1./len(z))
    probs = expit(z)
    entropy = np.logaddexp(0., z) - z*probs
    return w @ np.column_stack((probs, entropy, probs*(1-probs)))


def check_generator():
    seeds = set()
    counts = {}
    for key in KEYS:
        world, r, _, _ = key
        x0, y0, xt0, prob0, group0, _, seed0 = draw(world, r, 512, 128)
        assert seed0 not in seeds
        seeds.add(seed0)
        for b in (64, 128, 256, 512):
            for p in (12, 128):
                x, y, xt, prob, group, folds, seed = draw(world, r, b, p)
                assert x.shape == (b, p) and xt.shape == (512, p)
                assert seed == seed0
                assert np.array_equal(x, x0[:b, :p]) and np.array_equal(y, y0[:b])
                assert np.array_equal(xt, xt0[:, :p])
                assert np.array_equal(prob, prob0) and np.array_equal(group, group0)
                assert prob.shape == group.shape == (512,) and np.all((prob > 0) & (prob < 1))
                assert not np.array_equal(x, xt[:b])
                if world == "duplicates":
                    assert np.array_equal(x[:, :2], x[:, 8:10])
                    assert np.array_equal(xt[:, :2], xt[:, 8:10])
                if world == "rare":
                    assert np.array_equal(group, xt[:, 6] > 1.2815515655446004)
                if folds:
                    assert len(folds) == 3 and np.bincount(y, minlength=2).min() >= 3
                    assert np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(b))
                    for a, v in folds:
                        assert np.array_equal(np.sort(np.r_[a, v]), np.arange(b))
                        assert np.ptp(y[a]) == np.ptp(y[v]) == 1
                else:
                    assert np.bincount(y, minlength=2).min() < 3
                    counts[world, b, p] = counts.get((world, b, p), 0)+1
    print("2048 training samples checked, fallbacks by (world,B,p)", counts)
    for world in WORLDS:
        target = law_moments(world, 128)
        np.testing.assert_allclose(target, law_moments(world, 256), atol=1e-10, rtol=0.)
        p = np.concatenate([draw(world, r, 128, 12)[3] for r in range(32)])
        data = np.column_stack((p, -p*np.log(p)-(1-p)*np.log1p(-p), p*(1-p)))
        error = abs(target-data.mean(0))
        assert np.all(error < 5*data.std(axis=0)/np.sqrt(len(p)) + 1e-11)
        print(world, "population prevalence, entropy, Brier floor", *target.round(7))


def check_table():
    assert metadata() == json.loads(META.read_text(encoding="utf-8"))
    assert sources() == json.loads(CHECK.read_text(encoding="utf-8"))
    rows = read()
    assert list(rows) == KEYS
    for key, row in rows.items():
        _, y, _, prob, group, folds, seed = draw(*key)
        assert int(row["seed"]) == seed and int(row["n_group"]) == group.sum()
        assert int(row["positives"]) == y.sum() and int(row["fallback"]) == int(not folds)
        assert int(row["minority"]) == np.bincount(y, minlength=2).min()
        assert abs(float(row["test_rate"])-prob.mean()) < 1e-14
        assert float(row["seconds"]) >= float(row["seconds_full"]) > 0
        for method in ("std_cal", "std_full"):
            for start, mask in (("", np.ones(len(group), dtype=bool)), ("group_", group)):
                p = prob[mask]
                entropy = -(p*np.log(p)+(1-p)*np.log1p(-p)).mean()
                assert float(row[start+method]) >= entropy-1e-13
                assert 1. >= float(row[start+"bs_"+method]) >= (p*(1-p)).mean()-1e-13
            assert 0 < float(row["obs_"+method]) < np.inf
            assert 0 < float(row["obs_bs_"+method]) <= 1
    for key, event in failures().items():
        assert event["seed"] == rows[key]["seed"]
        assert event["message"].startswith("ABNORMAL")
        assert float(event["slope"]) >= 0 and float(event["kkt"]) < 1e-8
    print("256 scores checked. SHA256 (LF)", sha256(RUNS.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    return rows


def replay(key_row):
    key, row = key_row
    x, y, xt, prob, group, folds, seed = draw(*key)
    with threadpool_limits(limits=1):
        if key in failures():
            # Reproduce all prefixes on the original feature batches, then check
            # the recorded calibration coefficients against the KKT equations.
            from mixture import fit
            audit = failures()[key]
            coef = float(audit["slope"])
            bias = float(audit["offset"])
            oof = np.full(len(y), np.nan)
            for k, (a, v) in enumerate(folds):
                pred = fit("std", x[a], y[a], np.vstack([x[v], xt]), seed+k*8192)
                oof[v] = pred[:len(v), -1]
            scores = fit("std", x, y, xt, seed+3*8192)[:, -1]
            err = expit(coef*oof+bias)-y
            slope = oof @ err+8*(coef-1.)
            offset = err.sum()+8*bias
            assert abs(offset) < 1e-8 and slope >= -1e-8
            assert coef == 0 or abs(slope) < 1e-8
            results = {"cal": expit(coef*scores+bias), "full": expit(scores)}
        elif folds:
            results = reference("std", x, y, xt, seed, folds)
        else:
            q = np.full(len(xt), (y.sum()+.5)/(len(y)+1.))
            results = {"cal": q, "full": q}
    obs = test_labels(*key[:2], prob)
    errors = []
    for short in ("cal", "full"):
        q = results[short]
        logit = np.log(q) - np.log1p(-q)
        e = np.logaddexp(0., logit) - prob*logit
        b = prob*(1.-q)**2 + (1.-prob)*q**2
        direct = {"": e.mean(), "bs_": b.mean(),
                  "group_": e[group].mean(), "group_bs_": b[group].mean(),
                  "obs_": (np.logaddexp(0., logit)-obs*logit).mean(),
                  "obs_bs_": ((obs-q)**2).mean()}
        for prefix, expected in direct.items():
            saved = float(row[prefix+"std_"+short])
            errors.append(abs(saved-expected))
    return max(errors)


def summary(rows):
    print("world n_fallback LL_cal LL_full cal-full se Brier_cal Brier_full group_cal group_full rate")
    for world in (*WORLDS, "all"):
        selected = [row for key, row in rows.items() if world == "all" or key[0] == world]
        def field(name):
            return np.array([float(row[name]) for row in selected])
        diff = (field("std_cal")-field("std_full")).reshape(-1, 32)
        se = np.sqrt((diff.var(axis=1, ddof=1)/32).sum())/len(diff)
        vals = [field("std_cal").mean(), field("std_full").mean(), diff.mean(), se]
        vals.extend(field(name).mean() for name in
                    ("bs_std_cal", "bs_std_full", "group_std_cal", "group_std_full", "test_rate"))
        print(world, int(field("fallback").sum()), *[f"{v:.6f}" for v in vals])
    for name in ("seconds", "seconds_full"):
        a = np.array([float(row[name]) for row in rows.values() if not int(row["fallback"])])
        print(name, "nonfallback mean, median", a.mean(), np.median(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-only", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    check_generator()
    if not args.generator_only:
        records = check_table()
        summary(records)
        if args.refit:
            # First fit in each mechanism, every fallback and recovered optimization.
            chosen = []
            for world in WORLDS:
                w = [(key, row) for key, row in records.items() if key[0] == world]
                chosen.append(next((key, row) for key, row in w if not int(row["fallback"])))
                chosen.extend((key, row) for key, row in w if int(row["fallback"]))
            chosen.extend((key, records[key]) for key in failures() if key not in dict(chosen))
            with ProcessPoolExecutor(max_workers=4) as pool:
                error = max(pool.map(replay, chosen))
            print(len(chosen), "reference replays, max absolute error", error)
            assert error < 1e-11
