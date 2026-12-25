"""Protocol 018. Learn diagnostics only on revealed first-expansion outcomes."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import rollout as rt
from . import rollout_io as io
from .exposure import typical

CONTRASTS = (("ordered", "context"), ("ordered", "permuted"), ("ordered", "scaled"),
             ("ordered", "bag"), ("leaves", "context"), ("bag", "leaves"),
             ("context", "scaled"), ("context", "naive"), ("scaled", "raw"),
             ("scaled", "model"), ("ordered", "ratio"), ("context", "step"))
PANEL_COLUMNS = ("q", "p", "amount", "ratio", "total_ratio", "typical", "context", "ordered")
SOURCE_COLUMNS = ("q", "y", "amount", "ratio")
TABLES = ("metrics", "typical", "batches", "first", "signals", "sources")
ARRAYS = ("orders", "panels", "early_orders", "early_panels", "sources")


def evaluate(fitted, features, query, mask, signs):
    # The forecast call sees no truth, mechanism id or observed test outcomes.
    scores, signed = rt.predict(fitted, features)
    p = rt.probability(query, signs)
    residual = p - features.q
    order = rt.ranking(abs(residual), scores)
    values = np.column_stack([features.q, p, query.amount, query.x[:, :2], mask,
                              signed["context"], signed["ordered"]])
    errors = {name: float(np.mean((v-residual)**2)) for name, v in signed.items()
              if name != "naive"}
    return order, values, dict(mae=np.mean(abs(residual)), zero=np.mean(residual**2), **errors)


def compute(task):
    cfg, algorithm, rep, first = task
    data = rt.archive(cfg, rep, first)
    rng = rt.seeds(cfg, rep)
    historical = rt.historical_features(cfg, algorithm, data, rng)
    fitted = rt.fit_diagnostics(cfg["regressor"], rng.learner, historical, data.source_y)
    latest, early = rt.current_features(cfg, algorithm, data, rng)
    mask = typical(data.recent.x, data.future.x)
    early_mask = typical(data.recent.x, data.early.x)
    above = float((data.future.x[:, 0] > data.source.x[:, 0].max()).mean())
    tags = dict(algorithm=algorithm, replicate=rep)
    tables = {name: [] for name in TABLES}
    arrays = {name: [] for name in ARRAYS}
    source_id = dict(**tags, first=first)
    tables["sources"].append(dict(**source_id, positives=int(data.source_y.sum()),
                                   above_ratio=above, typical=int(mask.sum())))
    arrays["sources"].append(np.column_stack([historical.q, data.source_y,
                                               data.source.amount, data.source.x[:, 0]]))
    for world, signs in cfg["worlds"].items():
        if signs[0] != first:
            continue
        key = dict(**tags, world=world)
        nine, v, _ = evaluate(fitted, early, data.early, early_mask, signs)
        arrays["early_orders"].append(nine)
        arrays["early_panels"].append(v)
        tables["first"].append({**key, **rt.batches(nine)})
        for n in (0, cfg["early"]):
            if n:
                observed = rt.outcomes(cfg, rep, 3, data.early, signs)
                current, _ = rt.current_features(cfg, algorithm, data, rng, observed)
            else:
                current = latest
            order, values, err = evaluate(fitted, current, data.future, mask, signs)
            cell = dict(**key, n_high=n)
            arrays["orders"].append(order)
            arrays["panels"].append(values)
            tables["metrics"].append({**cell, **rt.hits(order, np.ones_like(mask))})
            tables["typical"].append({**cell, **rt.hits(order, mask)})
            tables["batches"].append({**cell, **rt.batches(order)})
            tables["signals"].append({**cell, **err})
    return tables, arrays


def calculate(cfg, jobs):
    tasks = [(cfg, a, i, s) for a, i, s in product(cfg["algorithms"], range(cfg["replicates"]), (0, 1))]
    tables = {name: [] for name in TABLES}
    collected = {name: [] for name in ARRAYS}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (records, values) in enumerate(pool.map(compute, tasks), 1):
            for name in TABLES:
                tables[name].extend(records[name])
            for name in ARRAYS:
                collected[name].extend(values[name])
            if i % 24 == 0:
                print(i, "/", len(tasks), flush=True)
    arrays = {}
    for name in ARRAYS:
        columns = (SOURCE_COLUMNS if name == "sources" else
                   ("truth", *rt.METHODS) if name.endswith("orders") else PANEL_COLUMNS)
        arrays[name] = dict(data=np.stack(collected[name]), columns=np.array(columns))
    result = {}
    for name in ("metrics", "typical", "batches", "first"):
        axes = ("world",) if name == "first" else ("world", "n_high")
        result[name] = io.summaries(cfg, tables[name], axes, rt.METHODS, CONTRASTS)
    primary = result["metrics"]["repeat_9"]["contrasts"]["ordered_context"]
    return tables, arrays, primary, result


if __name__ == "__main__":
    io.main("018", calculate)
