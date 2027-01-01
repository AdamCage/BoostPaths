"""Replay validation decisions, then and only then compute external measurements."""

from collections import Counter
import csv
import gzip
import io
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from boostpaths.expression_paths.grammar import (
    ARITY,
    OPS,
    Expression,
    scalar,
    tolerances,
)
from .experiment import (
    OUT,
    CACHE,
    ExpressionBoost,
    dictionary,
    get,
    pack,
    sha,
    train,
    write,
    read,
)
from .diagnostics import diagnostics

HEADER = "method,attempt,tree,node,path,op,a,b,c,d,cut,mr,q,jump,n,axis,gain,fee,shift"


def measure(fun, X):
    # Wall latency on the current machine, median of repeated warm calls.
    fun(X)
    times = []
    for j in range(5):
        start = time.perf_counter_ns()
        f = fun(X)
        times.append(time.perf_counter_ns() - start)
    return f, sorted(times)[2]


def quality(split, f):
    p = split.y if split.p is None else split.p
    out = dict(
        loss=float(np.mean(np.logaddexp(0.0, f) - p * f)),
        labeled=float(np.mean(np.logaddexp(0.0, f) - split.y * f)),
        auc=float(roc_auc_score(split.y, f)),
        brier=float(np.mean((split.y - expit(f)) ** 2)),
        test_hash=sha(f.tobytes()),
    )
    return out


def statistics(m, method, i, writer):
    # Per accepted parent; the right child is determined by path, not row ID.
    ops = Counter()
    for t, j, path, a in m.nodes():
        if a[0] < 0:
            continue
        key = tuple(map(int, a[:5]))
        ops[key] += 1
        writer.writerow(
            (
                method,
                i,
                t,
                j,
                path,
                *key,
                a[5],
                int(a[6]),
                a[7],
                a[8],
                int(a[11]),
                *a[12:],
            )
        )
    proposed = np.zeros(4, dtype=np.int64)
    passed = proposed.copy()
    total = proposed.copy()
    tried = 0
    for t, logs in enumerate(m.logs_):
        tried += len(logs)
        if not logs:
            continue
        for counts, arrays in (
            (total, [v[:, 0] for v, k in logs.values()]),
            (proposed, [v[:, 0] for v, k in logs.values()]),
            (passed, [v[:k, 0] for v, k in logs.values()]),
        ):
            if t >= m.best_iteration and counts is not total:
                continue
            index = np.concatenate(arrays)
            counts += np.bincount(np.array(ARITY)[index], minlength=5)[1:]
    orders = []
    for k in (1, 2, 3, 4):
        won = sum(n for a, n in ops.items() if ARITY[a[0]] == k)
        if k == 1:
            available = m.n_features_in_
            proposed[0] = passed[0] = (
                sum(map(len, m.logs_[: m.best_iteration])) * available
            )
            total[0] = tried * available
        else:
            available = m.available_[k - 2]
        orders.append(
            dict(
                order=k,
                available=available,
                proposed=int(proposed[k - 1]),
                screened=int(passed[k - 1]),
                filtered=int(proposed[k - 1] - passed[k - 1]),
                won=won,
                tried_with_patience=int(total[k - 1]),
            )
        )
    frequencies = Counter()
    for key, n in ops.items():
        frequencies[OPS[key[0]].name] += n
    top = [
        (str(Expression.from_key(key)), n) for key, n in ops.most_common() if key[0]
    ][:10]
    return dict(orders=orders, families=dict(frequencies), top=top)


def paths(model, split):
    result = []
    for row in (0, 1, 2):
        x = split.X[row]
        f = model.intercept_
        trace = []
        for t, root in enumerate(model.roots_):
            j = 0
            shift = float(model.trees_[root, 15])
            step = shift
            turns = []
            while model.trees_[root + j, 0] >= 0:
                a = model.trees_[root + j]
                expr = Expression.from_key(a)
                value = scalar(expr.key, x, x, model.tol_, model.positive)
                right = int(value > a[5]) if np.isfinite(value) else int(a[6])
                impact = float(model.learning_rate * (right - a[7]) * a[8])
                turns.append(
                    [
                        j,
                        str(expr),
                        float(a[5]),
                        right,
                        impact,
                    ]
                )
                j = int(a[9 + right])
                step += impact
            f += step
            trace.append(dict(tree=t, shift=shift, steps=turns, logit=f))
        if abs(model.decision_function(x[None, :])[0] - f) > 1.0e-12:
            raise ArithmeticError("Path replay failure")
        result.append(dict(synthetic_index=row, initial=model.intercept_, trees=trace))
    return result


def external(job):
    key, case, protocol, state, decision = job
    path = CACHE / protocol / decision / (key + ".json")
    nodes = OUT / "nodes" / (key + ".csv.gz")
    if (
        path.exists()
        and nodes.exists()
        and read(path)["nodes"] == sha(nodes.read_bytes())
    ):
        return key
    if state["protocol"] != protocol or state["key"] != key:
        raise ValueError("Mixed protocols")
    d = get(case)
    table = io.StringIO()
    table.write(HEADER + "\n")
    writer = csv.writer(table, lineterminator="\n")
    bank = [Expression.from_key(k) for k in state["bank"]]
    tol = tolerances(d.train.X)
    records = []
    for method in case["methods"]:
        tuned = state["choices"].get(method)
        for i in sorted({0, tuned if tuned is not None else 0}):
            model, log = train(d, method, i, case["seed"], bank)
            trials = state["trials"][method]
            if any(trials[i][k] != v for k, v in log.items()):
                raise ValueError((key, method, i, "validation replay", log, trials[i]))
            flags = (["fixed"] if i == 0 else []) + (["budget"] if tuned == i else [])
            fe = method.endswith("-FE") and method != "global-FE"

            def transform(X):
                return dictionary.extend(X, bank, tol) if fe else X

            def predict(X):
                return model.decision_function(transform(X))

            X = d.test.X
            _, single = measure(predict, X[:1])
            f, batch = measure(predict, X)
            metrics = dict(
                one_ns=single, batch_ns=batch, n_test=len(f), **quality(d.test, f)
            )
            detail = {}
            if d.shift is not None:
                metrics["shift"] = quality(d.shift, predict(d.shift.X))["loss"]
            if isinstance(model, ExpressionBoost):
                metrics.update(model.stats(X))
                detail.update(statistics(model, method, i, writer))
                detail["recovery"] = diagnostics(model, d)
                if method == "local-4" and key in ("ros-25401", "segment-25401"):
                    write(OUT / (key + "-paths.json"), pack(paths(model, d.test)))
            else:
                costs = None
                if fe:
                    costs = np.array([1] * X.shape[1] + [len(e.indices) for e in bank])
                metrics.update(model.stats(transform(X), costs))
                if fe:
                    metrics["bytes"] += len(
                        pack(dict(keys=state["bank"], tol=tol.tolist()))
                    )
            for regime in flags:
                fixed = regime == "fixed"
                last = trials[0] if fixed else trials[-2]
                row = dict(
                    key=key,
                    method=method,
                    regime=regime,
                    attempt=i,
                    best=log["best"],
                    attempted=log["attempted"],
                    validation=log["validation"],
                    cpu=last["total"] / 1e9,
                    peak=last["peak"],
                    attempts=last["i"] + 1,
                    cap=None if fixed else state["cap"] / 1e9,
                    spent=(last if fixed else trials[-1])["total"] / 1e9,
                    over=0.0 if fixed else (trials[-1]["total"] - state["cap"]) / 1e9,
                    **metrics,
                )
                records.append(dict(row=row, **detail))
    blob = gzip.compress(table.getvalue().encode(), compresslevel=5, mtime=0)
    write(nodes, blob)
    write(
        path,
        pack(
            dict(
                key=key,
                protocol=protocol,
                decision=decision,
                nodes=sha(blob),
                records=records,
            )
        ),
    )
    return key
