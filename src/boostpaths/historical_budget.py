"""Protocol 019. Limited observed labels, held-out logistic disagreement and size shift."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import rollout as rt
from . import rollout_io as io

LEARNED = ("scaled", "context", "ordered", "permuted")
METHODS = (*LEARNED, "challenger", *rt.DIRECT)
CONTRASTS = (("ordered", "challenger"), ("ordered", "context"), ("ordered", "permuted"),
             ("ordered", "scaled"), ("ordered", "ratio"), ("challenger", "ratio"),
             ("challenger", "context"))
INPUTS = ("p", "q", "amount", "ratio", "step")


def logistic_inputs(query, cap):
    return np.column_stack([query.x, query.amount/cap])


def challenger(cfg, source, y, queries):
    """Fit on the observable prefix only. The challenger never sees the evaluated booster."""
    if len(y) == 0 or len(y) > len(source.x) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary prefix")
    if len(np.unique(y)) == 1:
        return np.full(len(queries.x), (1 + y.sum())/(2 + len(y)))
    first, second, _ = cfg["ceilings"]
    model = make_pipeline(StandardScaler(), LogisticRegression(**cfg["logistic"]))
    model.fit(logistic_inputs(source, first)[:len(y)], y)
    return model.predict_proba(logistic_inputs(queries, second))[:, 1]


def scaled_requests(query, factor):
    if not np.isfinite(factor) or factor <= 0.:
        raise ValueError("Invalid size factor")
    x = query.x.copy()
    if factor != 1.:
        x[:, 0] /= factor
        x[:, 1] = x[:, 2] + x[:, 0]
    return rt.Requests(x, query.amount.copy(), query.revenue * factor)


def compute(task):
    cfg, algorithm, rep, first = task
    data = rt.archive(cfg, rep, first)
    rng = rt.seeds(cfg, rep)
    historical = rt.historical_features(cfg, algorithm, data, rng)
    targets = {name: scaled_requests(data.future, f) for name, f in cfg["scales"].items()}
    reference, fitted = {}, {}
    for budget in cfg["budgets"]:
        prefix = data.source_y[:budget]
        fitted[budget] = rt.fit_diagnostics(cfg["regressor"], rng.learner, historical,
                                            prefix, methods=LEARNED)
        for scale, query in targets.items():
            reference[budget, scale] = challenger(cfg, data.source, prefix, query)
    tables = {"metrics": [], "batches": [], "shift": []}
    arrays = {"orders": [], "panels": [], "predictions": []}
    for world, signs in cfg["worlds"].items():
        if first != signs[0]:
            continue
        observed = rt.outcomes(cfg, rep, 3, data.early, signs)
        history = rt.append(data.recent, data.early, observed)
        booster = rt.fit_booster(cfg, algorithm, history, rng.current)
        for scale, query in targets.items():
            current = rt.inputs_for(algorithm, booster, history.x, query, cfg["ceilings"][1],
                                    rng.current_permutation)
            q = current.q
            tags = dict(algorithm=algorithm, replicate=rep, world=world, scale=scale)
            predictions = {}
            for budget in cfg["budgets"]:
                scores, signed = rt.predict(fitted[budget], current)
                rival = reference[budget, scale]
                scores["challenger"] = abs(rival - q)
                predictions[budget] = scores, rival, signed["ordered"]
            # Generate evaluation targets only after every diagnostic prediction is fixed.
            p = rt.probability(query, signs)
            error = abs(q-p)
            a = query.x[:, 0]
            outside = int((a > data.source.x[:, 0].max()).sum())
            tables["shift"].append(dict(**tags, above=outside, mae=error.mean(),
                                         mean_ratio=a.mean(), mean_p=p.mean(), mean_q=q.mean()))
            arrays["panels"].append(np.column_stack([p, q, query.amount, a, current.rules["step"]]))
            for budget, (scores, rival, signed) in predictions.items():
                key = dict(**tags, budget=budget)
                order = rt.ranking(error, scores, METHODS)
                all_rows = np.ones(len(q), dtype=bool)
                tables["metrics"].append({**key, **rt.hits(order, all_rows, METHODS)})
                tables["batches"].append({**key, **rt.batches(order, METHODS)})
                arrays["orders"].append(order)
                arrays["predictions"].append(np.column_stack([rival, signed]))
    return tables, arrays


def paired_differences(cfg, rows):
    """Pair scale or budget comparisons by simulated portfolio, preserving engine matches."""
    cube = {}
    for row in rows:
        key = row["world"], row["scale"], row["budget"], row["replicate"], row["algorithm"]
        if key in cube:
            raise ValueError("Duplicate comparison")
        cube[key] = np.array([row[k] / row["k"] for k in METHODS])
    n = cfg["replicates"]
    draws = np.random.default_rng([cfg["seed"], 999]).integers(
        n, size=(cfg["bootstrap_resamples"], n))
    summary = {}
    for world in cfg["worlds"]:
        def rates(scale, b):
            return np.array([[cube[world, scale, b, i, a] for a in cfg["algorithms"]]
                             for i in range(n)]).mean(axis=1)
        contrasts = {f"more_{scale}": rates(scale, 600) - rates(scale, 75) for scale in cfg["scales"]}
        contrasts.update({f"size_{b}": rates("double", b) - rates("original", b)
                          for b in cfg["budgets"]})
        for name, delta in contrasts.items():
            values = {}
            for method, d in zip(METHODS, delta.T, strict=True):
                lo, hi = np.quantile(d[draws].mean(axis=1), [.025, .975])
                values[method] = dict(mean=d.mean(), low=lo, high=hi)
            summary[f"{world}_{name}"] = values
    return summary


def calculate(cfg, jobs):
    tasks = [(cfg, a, i, s) for a, i, s in product(cfg["algorithms"], range(cfg["replicates"]), (0, 1))]
    tables = {name: [] for name in ("metrics", "batches", "shift")}
    collected = {name: [] for name in ("orders", "panels", "predictions")}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (records, values) in enumerate(pool.map(compute, tasks), 1):
            for name in tables:
                tables[name].extend(records[name])
            for name in collected:
                collected[name].extend(values[name])
            if i % 24 == 0:
                print(i, "/", len(tasks), flush=True)
    arrays = {}
    fields = dict(orders=("truth", *METHODS), panels=INPUTS, predictions=("challenger", "signed"))
    for name in collected:
        arrays[name] = dict(data=np.stack(collected[name]), columns=np.array(fields[name]))
    result = {name: io.summaries(cfg, tables[name], ("world", "scale", "budget"), METHODS, CONTRASTS)
              for name in ("metrics", "batches")}
    result["paired"] = paired_differences(cfg, tables["metrics"])
    primary = result["metrics"]["repeat_original_600"]["contrasts"]["ordered_challenger"]
    return tables, arrays, primary, result


if __name__ == "__main__":
    io.main("019", calculate)
