"""243. One numeric path per library, with CPU-funded validation trials."""
import time

from research.cpu202 import search
import numpy as np


MIN_TRIALS = 2
MAX_TRIALS = 32


def proposal(name, n, seed, i):
    """Two faster starts, then the numeric 202 stream skipping its slot six."""
    if not 0 <= i < MAX_TRIALS:
        raise ValueError("Invalid trial index")
    slot = max(0, i - 2)
    params, native = search.proposal(name, int(n), int(seed), slot + int(slot >= 6), False)
    if native:
        raise ValueError("Expected numeric configuration")
    if i < 2:
        field = {"catboost": "depth", "lightgbm": "num_leaves", "xgboost": "max_depth"}[name]
        width = (31, 127) if name == "lightgbm" else (6, 8)
        params.update(learning_rate=(.12, .09)[i], **{field: width[i]})
    return params


def _schedule(count, refits):
    if (type(count) is not int or not MIN_TRIALS <= count <= MAX_TRIALS
            or not isinstance(refits, (list, tuple)) or not refits
            or any(type(i) is not int or not MIN_TRIALS - 1 <= i < count for i in refits)
            or list(refits) != sorted(set(refits))):
        raise ValueError("Invalid replay schedule")
    return count, tuple(refits)


def _due(i, remaining, winner, elapsed, n_inner, n_train):
    # Predict a refit cost solely to decide when to try it. Charge measured CPU.
    return i + 1 >= MIN_TRIALS and (
        i + 1 == MAX_TRIALS
        or remaining * n_inner * winner["evaluated"] <= elapsed * n_train * winner["rounds"])


def _trial(params, curve, cap):
    a = np.asarray(curve, dtype=np.float64)
    if a.ndim != 1 or not 1 <= a.size <= cap or not np.isfinite(a).all():
        raise ValueError("Invalid validation curve")
    j = int(np.argmin(a))
    return dict(params=params, curve=a.tolist(), curve_hash=search.source.digest(a),
                evaluated=len(a), rounds=j + 1, loss=float(a[j]))


def _summary(trials, best, refits):
    w = trials[best]
    return dict(trials=trials, refits=refits, indices=[best], weights=[1.0],
                evaluated=[w["evaluated"]], rounds=[w["rounds"]],
                path_losses=[w["loss"]], curves_hash=w["curve_hash"])


def _validate(x, y, tr, va):
    if (x.ndim != 2 or not x.shape[1] or y.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError("Expected finite numeric data and binary labels")
    if (len(tr) + len(va) != len(x)
            or any(i.ndim != 1 or not i.size or i.dtype.kind not in "iu"
                   or i.min() < 0 or i.max() >= len(x) for i in (tr, va))):
        raise ValueError("Invalid split")
    idx = np.concatenate((tr, va)).astype(np.intp, copy=False)
    if not np.all(np.bincount(idx, minlength=len(x)) == 1) or np.unique(y[tr]).size != 2:
        raise ValueError("Invalid partition or single-class training data")


def race(name, seed, x, y, tr, va, cap, target_ns, replay=None):
    """Select by first minimum, then refit on the full outer training data.

    Replay takes (number of trials, zero-based trial slots triggering a refit).
    A refit at slot i may belong to any winner among slots 0 through i.
    """
    if type(cap) is not int or cap <= 0 or type(target_ns) is not int or target_ns <= 0:
        raise ValueError("Invalid cap or target")
    count, plan = (MAX_TRIALS, ()) if replay is None else _schedule(*replay)
    start = time.process_time_ns()
    x, y, tr, va = map(np.asarray, (x, y, tr, va))
    _validate(x, y, tr, va)
    a, b, valid = x[tr], y[tr], (x[va], y[va])
    trials, refits, clock = [], [], []
    spent, kept, best = 0, 0, 0
    fitted = None
    for i in range(count):
        params = proposal(name, len(tr), seed, i)
        before = time.process_time_ns()
        inner, curve = search.train(name, params, a, b, cap, valid, [])
        elapsed = time.process_time_ns() - before
        del inner
        spent += elapsed
        clock.append(dict(search_ns=elapsed, refit_ns=0))
        trials.append(_trial(params, curve, cap))
        if trials[i]["loss"] < trials[best]["loss"]:
            best, fitted, kept = i, None, 0
        w = trials[best]
        refit = i in plan if replay is not None else (
            fitted is None and _due(i, target_ns - spent, w, clock[best]["search_ns"], len(tr), len(x)))
        if refit:
            if fitted is not None:
                raise ValueError("Repeated refit of the same winner")
            before = time.process_time_ns()
            fitted, _ = search.train(name, w["params"], x, y, w["rounds"], None, [])
            kept = time.process_time_ns() - before
            clock[i]["refit_ns"] = kept
            refits.append(i)
        if replay is None and fitted is not None and spent + kept >= target_ns:
            break
    if fitted is None:
        raise ValueError("Missing final winner refit")
    model = search.Ensemble(name, None, ((fitted, False),), [1.0])
    details = _summary(trials, best, refits)
    ledger = dict(target_ns=target_ns, n_train=len(x), clock=clock, cost_ns=spent + kept,
                  full_ns=time.process_time_ns() - start)
    return model, details, ledger


def audit(name, seed, n_inner, cap, target_ns, details, ledger):
    """Validate an original journal. Return False only at an underfunded hard cap."""
    trials, clock = details["trials"], ledger["clock"]
    count, plan = _schedule(len(trials), details["refits"])
    n_train = ledger["n_train"]
    if (type(n_inner) is not int or type(n_train) is not int or not 0 < n_inner < n_train
            or type(cap) is not int or cap <= 0 or type(target_ns) is not int or target_ns <= 0
            or len(clock) != count or ledger["target_ns"] != target_ns
            or any(type(ledger[key]) is not int for key in ("cost_ns", "full_ns", "target_ns"))):
        raise ValueError("Invalid ledger")
    spent, total, best, kept = 0, 0, 0, None
    for i, (trial, entry) in enumerate(zip(trials, clock, strict=True)):
        if trial != _trial(proposal(name, n_inner, seed, i), trial["curve"], cap):
            raise ValueError("Changed configuration or validation result")
        elapsed, refit = entry["search_ns"], entry["refit_ns"]
        if any(type(v) is not int or v < 0 for v in (elapsed, refit)):
            raise ValueError("Invalid duration")
        spent += elapsed
        total += elapsed + refit
        if trial["loss"] < trials[best]["loss"]:
            best, kept = i, None
        due = kept is None and _due(i, target_ns - spent, trials[best], clock[best]["search_ns"],
                                    n_inner, n_train)
        if due != (i in plan) or (not due and refit):
            raise ValueError("Incorrect refit schedule")
        if due:
            kept = refit
        if kept is not None and spent + kept >= target_ns and i + 1 < count:
            raise ValueError("Continued after budget")
    if kept is None or (spent + kept < target_ns and count < MAX_TRIALS):
        raise ValueError("Early stop")
    if ledger["cost_ns"] != spent + kept or ledger["full_ns"] < total:
        raise ValueError("Invalid CPU totals")
    for key, value in _summary(trials, best, list(plan)).items():
        if details[key] != value:
            raise ValueError("Incorrect winner")
    return spent + kept >= target_ns
