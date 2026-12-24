"""Validation, scoring and paired contrasts from saved raw logits."""
import csv
from io import StringIO

import numpy as np
from scipy.special import expit

from . import intervention as iv
from .trajectory import MODES


def archive(out, key):
    return out / "panels" / ("-".join(map(str, key)) + ".npz")


def evaluate(cfg, key, panels):
    data = iv.load_panel(cfg, key)
    methods, profiles = cfg["methods"], cfg["profiles"]
    controlled = [m for m in methods if m in MODES]
    n, m = len(data.labels), len(methods)
    shifted = data.grid is not None
    shapes = dict(validation=(m, len(profiles), len(data.valid)), matched=(m, n),
                  details=(len(controlled), len(iv.DIAGNOSTICS)),
                  predictions=(m, 2+len(data.grid) if shifted else 1, n))
    if shifted:
        shapes["refits"] = (m, cfg["refits"], n)
    if set(panels) != set(shapes):
        raise ValueError(f"Bad panel fields {key}")
    for name, shape in shapes.items():
        if panels[name].shape != shape or not np.isfinite(panels[name]).all():
            raise ValueError(f"Invalid panel {key} {name}")
    d, r, level = key
    group = dict(replicate=r, n_high=level) if shifted else dict(dataset=d, replicate=r, noise=level)
    tuning, scores = [], []
    for i, method in enumerate(methods):
        errors = [iv.loss(data.y[data.valid], pred) for pred in panels["validation"][i]]
        best = min(range(len(errors)), key=lambda trial: (errors[trial], trial))
        for trial, val in enumerate(errors):
            tuning.append(dict(**group, method=method, trial=trial, val_loss=val))
        pars = profiles[best]
        raw = panels["predictions"][i, 0]
        matched = panels["matched"][i]
        if best == (scores[0]["trial"] if i else best) and not np.array_equal(raw, matched):
            raise ValueError("Inconsistent matched prediction")
        row = dict(**group, method=method, trial=best, rounds=pars["rounds"],
                   strength=cfg["strengths"][method][pars["level"]],
                   log_loss=iv.loss(data.labels, raw), ece=iv.calibration(data.labels, raw),
                   matched_loss=iv.loss(data.labels, matched), expected_loss=None,
                   matched_expected=None, prob_mae=None, mean_bias=None)
        if data.prob is not None:
            err = expit(raw)-data.prob
            row.update(expected_loss=iv.loss(data.prob, raw), matched_expected=iv.loss(data.prob, matched),
                       prob_mae=float(np.mean(abs(err))), mean_bias=float(err.mean()))
        if shifted:
            grid = expit(panels["predictions"][i, 1:-1])
            truth = np.stack([s.p for s in data.grid])
            low = panels["predictions"][i, -1]
            gap = grid[-1]-grid[0]
            box = ((data.test[:, :2] >= data.X[:, :2].min(axis=0)) &
                   (data.test[:, :2] <= data.X[:, :2].max(axis=0))).all(axis=1)
            row.update(instability=float(panels["refits"][i].std(axis=0, ddof=1).mean()),
                       response_mae=float(np.mean(abs(gap-(truth[-1]-truth[0])))),
                       profile_mae=float(np.mean(abs(grid-truth))),
                       ordinary_expected=iv.loss(data.ordinary.p, low),
                       reverse=float(np.mean(gap < -1e-12)),
                       reverse_any=float(np.mean((np.diff(grid, axis=0)<-1e-12).any(axis=0))),
                       inside_box=float(box.mean()))
        details = panels["details"][controlled.index(method)] if method in controlled else None
        for j, field in enumerate(iv.DIAGNOSTICS):
            row[field] = None if details is None else float(details[j])
        scores.append(row)
    return tuning, scores


def paired(rows, a, b, field, seed):
    """Stratify by fixed table. Within each, resample entire paired repeats."""
    differences, groups = [], {}
    for row in rows:
        key = (row.get("dataset", "credit"), row["replicate"])
        if row["method"] in (a, b):
            groups.setdefault(key, {})[row["method"]] = row[field]
    rng = np.random.default_rng(seed)
    draws = np.zeros(10000)
    means = {}
    for domain in sorted({k[0] for k in groups}):
        delta = np.array([v[a]-v[b] for k, v in groups.items() if k[0] == domain])
        means[domain] = float(delta.mean())
        differences.extend(delta)
        draws += rng.choice(delta, (len(draws), len(delta))).mean(1)
    lo, hi = np.quantile(draws/len(means), [.025, .975])
    return {"mean": float(np.mean(list(means.values()))), "low": float(lo), "high": float(hi),
            "lower": int(np.sum(np.array(differences) < 0)), "pairs": len(differences),
            "by_dataset": means}


def summarize(cfg, scores):
    is_credit = cfg["id"] == "011"
    selected = ([r for r in scores if r["n_high"] == 9] if is_credit else
                [r for r in scores if r["noise"] == 0])
    method = "adaptive" if is_credit else "curvature"
    endpoint = "expected_loss" if is_credit else "log_loss"
    columns = (["log_loss", "expected_loss", "ece", "instability", "response_mae", "profile_mae",
                "ordinary_expected", "matched_expected", "C", "C_rel", "energy"] if is_credit else
               ["log_loss", "ece", "matched_loss", "C", "C_rel", "energy"])
    report = {"primary": f"{method} minus standard on {endpoint}", "selected": len(scores),
              "differences": {name: paired(selected, method, "standard", name, cfg["seed"]+4)
                              for name in columns}}
    if is_credit:
        report["controls"] = {m: paired(selected, "adaptive", m, endpoint, cfg["seed"]+4)
                              for m in ("curvature", "shrink", "business")}
        report["regimes"] = {str(n): paired([r for r in scores if r["n_high"] == n],
                             method, "standard", endpoint, cfg["seed"]+4) for n in cfg["n_high"]}
    else:
        noisy = [r for r in scores if r["noise"] > 0]
        report["noisy"] = paired(noisy, method, "standard", "expected_loss", cfg["seed"]+4)
    return report


def collect(cfg, out, *, checking):
    design = iv.design(cfg)
    if set((out / "panels").glob("*.npz")) != {archive(out, k) for k in design}:
        raise ValueError("Missing or unexpected raw panels")
    tuning, scores = [], []
    for key in design:
        with np.load(archive(out, key), allow_pickle=False) as arrays:
            trials, metrics = evaluate(cfg, key, dict(arrays))
        tuning.extend(trials)
        scores.extend(metrics)
    for name, rows in (("tuning", tuning), ("metrics", scores)):
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = out / (name+".csv")
        if checking:
            if path.read_bytes() != stream.getvalue().encode():
                raise ValueError(f"Inconsistent {name}")
        else:
            path.write_bytes(stream.getvalue().encode())
    return summarize(cfg, scores)
