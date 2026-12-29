"""Cross-task calibration on 67 pilot tables. No component training."""

import argparse
from dataclasses import dataclass
from time import process_time

import numpy as np
import pandas as pd
from data66 import HERE, cases
from scale66 import read  # NPZ reader only. No forecast routines from the grid.
from scipy.special import expit
from scipy.stats import t
from threadpoolctl import threadpool_limits

from boostpaths import decisionpair as dp

KEY = ["panel", "task", "repeat", "B"]
BEST = "k0.3_s2_r8_e2_m1"
FEATURES = ["m", "m_q", "K_G", "K_G_u", "b_half", "A_G", "A_G_u", "I", "I_u"]
DIM = {"Core": 5, "Pair": 9}
REFERENCE = ["Off65", "Decision65", BEST]
FOLDS = 5


def assignment(names):
    order = np.random.default_rng(660519).permutation(sorted(names))
    return {str(name): i % FOLDS for i, name in enumerate(order)}


def risk(y, z):
    return float((np.logaddexp(0.0, z) - y * z).mean())


def archived(y, cv, full, paired):
    """Fixed 065 calibration from the centered OOF matrices, independent of scale66."""
    columns = [1, 4, 10, 11, 5] if paired else [1, 4, 6, 7, 5]
    train = cv[:, columns]
    weights = np.array([0.6, 0.2, 0.1, 0.2] if paired else [0.8, 0, 0, 0.2])
    s, rho = dp.agreement(y, dp.mix(train, 1.0) @ weights)
    b = dp.baseline(y)
    beta = dp.calibrate(
        dp.mix(train, rho), y, b, 0.5 + 0.5 * np.clip(s / 6, 0, 1), paired
    )
    return b + dp.mix(full[:, columns], rho) @ beta[:4] + beta[4]


def features(y, folds, cv, full, fallback):
    """No test outcomes, names, sample identifiers or outer fold numbers."""
    b = dp.baseline(y)
    if fallback:
        assert not folds and np.count_nonzero(cv) == np.count_nonzero(full) == 0
        z = np.full(len(full), b)
        return z, z, np.zeros((len(z), len(FEATURES)))
    off = archived(y, cv, full, False)
    local = archived(y, cv, full, True)
    prior = np.full(len(y), np.nan)
    for a, v in folds:
        assert not np.intersect1d(a, v).size
        assert np.isnan(prior[v]).all()
        prior[v] = dp.baseline(y[a])
    assert np.isfinite(prior).all()
    mix = cv[:, 4:6] @ np.array([0.7, 0.3])
    residual = y - expit(prior + mix)
    s, rho = dp.agreement(y, mix)
    q = 2 * np.clip(s / 6, 0, 1) - 1

    def directions(z):
        gate = (1 - rho) * z[:, 1] + rho * z[:, 4]
        return z[:, 5] - gate, z[:, 10] - gate, z[:, 11]

    cols = [off - b, (off - b) * q]
    for j, (d, e) in enumerate(zip(directions(cv), directions(full), strict=True)):
        norm = np.linalg.norm(d)
        score = np.clip(d @ residual / (1.5 * norm), -1, 1) if norm > 0 else 0.0
        cols.extend((e, e * score))
        if j == 0:
            cols.append(np.full(len(e), 0.5 * b))
    design = np.column_stack(cols)
    assert np.isfinite(design).all()
    return off, local, design


@dataclass
class Example:
    key: tuple
    held: int
    truth: np.ndarray
    off: np.ndarray
    x: np.ndarray
    fallback: bool
    base_risks: tuple


def collect():
    refs = pd.read_csv(HERE / "scale.csv.gz", usecols=KEY + REFERENCE).set_index(KEY)
    assert refs.index.is_unique and len(refs) == 536
    groups = assignment(set(refs.index.get_level_values("task")))
    assert len(groups) == 67
    unique = {name: set() for name in groups}
    result = []
    records = set()
    cost = 0.0
    for j in cases("pilot"):
        key = j[:4]
        assert key not in records
        records.add(key)
        y, truth, cv, full, _, fallback = read(j)
        np.testing.assert_array_equal(y, j[5][j[6]])
        np.testing.assert_array_equal(truth, j[5][j[7]])
        assert cv.shape == (len(y), 12) and full.shape == (len(truth), 20)
        assert bool(fallback) == (min(y.sum(), len(y) - y.sum()) < 3)
        start = process_time()
        off, local, x = features(y, j[8], cv, full, bool(fallback))
        cost += process_time() - start
        base = (risk(truth, off), risk(truth, local), float(refs.loc[key, BEST]))
        np.testing.assert_allclose(
            base, refs.loc[key].to_numpy(), rtol=1e-10, atol=1e-11
        )
        unique[key[1]].update(j[7])
        result.append(Example(key, groups[key[1]], truth, off, x, bool(fallback), base))
    assert records == set(refs.index)
    return result, {k: len(v) for k, v in unique.items()}, cost


def fit(train, p):
    """Equal task weights, eight cases each. Newton with positive ridge."""
    x = np.ascontiguousarray(np.vstack([r.x[:, :p] for r in train]))
    y = np.concatenate([r.truth for r in train])
    offset = np.concatenate([r.off for r in train])
    weight = np.concatenate(
        [np.full(len(r.truth), 1 / len(r.truth)) for r in train]
    ) / len(train)
    assert np.isclose(weight.sum(), 1)
    ridge = 0.002
    eye = np.eye(p)

    def cost(w):
        logits = offset + x @ w
        return float(
            weight @ (np.logaddexp(0, logits) - y * logits) + 0.5 * ridge * (w @ w)
        )

    w = np.zeros(p)
    for _ in range(30):
        prob = expit(offset + x @ w)
        grad = x.T @ (weight * (prob - y)) + ridge * w
        if np.max(np.abs(grad)) < 1e-9:
            return w
        hessian = x.T @ ((weight * prob * (1 - prob))[:, None] * x) + ridge * eye
        step = np.linalg.solve(hessian, grad)
        old = cost(w)
        for k in range(32):
            proposal = w - step * 2.0 ** (-k)
            if cost(proposal) <= old + 1e-14:
                w = proposal
                break
        else:
            raise RuntimeError("Insufficient Newton descent")
    raise RuntimeError("Gradient above tolerance")


def crossfit(records, unique):
    rows, params = [], []
    train_cpu = pred_cpu = 0
    for fold in range(FOLDS):
        train = [r for r in records if r.held != fold]
        test = [r for r in records if r.held == fold]
        names = {r.key[1] for r in train}
        held = {r.key[1] for r in test}
        assert names.isdisjoint(held) and names | held == set(unique)
        assert len(train) == 8 * len(names) and len(test) == 8 * len(held)
        models = {}
        for name, p in DIM.items():
            start = process_time()
            beta = fit(train, p)
            train_cpu += process_time() - start
            models[name] = beta
            params.append(
                {
                    "held": fold,
                    "model": name,
                    "train_tasks": len(names),
                    "test_tasks": len(held),
                    "train_rows": sum(len(r.truth) for r in train),
                    "train_distinct": sum(unique[k] for k in names),
                    "usable_rows": sum(len(r.truth) for r in train if not r.fallback),
                    **dict(zip(FEATURES[:p], beta, strict=True)),
                }
            )
        for r in test:
            row = dict(zip(KEY, r.key, strict=True))
            row.update(held=fold, fallback=r.fallback, n=len(r.truth))
            row.update(dict(zip(REFERENCE, r.base_risks, strict=True)))
            for name, beta in models.items():
                start = process_time()
                z = r.off + r.x[:, : len(beta)] @ beta
                pred_cpu += process_time() - start
                row[name] = risk(r.truth, z)
                if r.fallback:
                    assert row[name] == row["Off65"]
            rows.append(row)
    data = pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)
    assert not data.duplicated(KEY).any() and len(data) == 536
    assert data.groupby("task").held.nunique().eq(1).all()
    return data, pd.DataFrame(params), train_cpu, pred_cpu


def groups(data):
    yield "all", data
    for column in ("B", "panel", "held"):
        for tag, z in data.groupby(column):
            yield f"{column}_{tag}", z


def summarize(data):
    rows = []
    fields = [*REFERENCE, *DIM]
    tasks = data.groupby(["panel", "task", "held"], as_index=False)[fields].mean()
    assert len(tasks) == 67
    for group, z in groups(data):
        unit = z.groupby("task")[fields].mean()
        for model in DIM:
            for ref in [*REFERENCE, *(["Core"] if model == "Pair" else [])]:
                d = unit[model] - unit[ref]
                radius = t.ppf(0.975, len(d) - 1) * d.sem()
                loo = (d.sum() - d) / (len(d) - 1)
                rows.append(
                    {
                        "scope": group,
                        "model": model,
                        "baseline": ref,
                        "tasks": len(unit),
                        "loss": unit[model].mean(),
                        "reference": unit[ref].mean(),
                        "delta": d.mean(),
                        "low": d.mean() - radius,
                        "high": d.mean() + radius,
                        "wins": int((d < -1e-12).sum()),
                        "ties": int((d.abs() <= 1e-12).sum()),
                        "median": d.median(),
                        "loo_min": loo.min(),
                        "loo_max": loo.max(),
                    }
                )
    return tasks, pd.DataFrame(rows)


def save(label, table, check):
    path = HERE / ("meta_" + label + ".csv")
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            table,
            check_dtype=False,
            check_exact=False,
            atol=2e-10,
            rtol=2e-10,
        )
    else:
        table.to_csv(path, index=False, float_format="%.17g")


def main(check):
    start = process_time()
    records, unique, feature_cpu = collect()
    data, params, fit_cpu, pred_cpu = crossfit(records, unique)
    tasks, summary = summarize(data)
    cpu = {
        "all_cpu_s": process_time() - start,
        "features_cpu_s": feature_cpu,
        "outer_fit_cpu_s": fit_cpu,
        "outer_predict_cpu_s": pred_cpu,
        "table_rows": sum(unique.values()),
        "repeated_rows": int(data.n.sum()),
        "fallbacks": int(data.fallback.sum()),
    }
    for label, table in [
        ("rows", data),
        ("weights", params),
        ("tasks", tasks),
        ("summary", summary),
    ]:
        save(label, table, check)
    if not check:
        save("cost", pd.DataFrame([cpu]), False)
    print(cpu)
    print(summary.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    with threadpool_limits(limits=1):
        main(parser.parse_args().check)
