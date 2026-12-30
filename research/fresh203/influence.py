"""Source influence and two-sided exact sign tests for 203. Standard library only.

Run with --build to regenerate the two diagnostic CSVs, or without arguments to
verify them. The decision registered in 201 is evaluated by cpu202.check.audit.
All additional comparisons here are descriptive.
"""
import argparse
import csv
from functools import lru_cache
from io import StringIO
from itertools import product
from math import comb, isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import SIGNS
from research.cpu202.check import LIBS, PHASES, SEEDS, audit
from research.joint115.verify import RESULTS, close, require, student, table


OUT = RESULTS/"203"
DIRECTION = {"logloss": 1, "brier": 1, "auc": -1, **SIGNS}
EPS = 1e-12


def sign_p(wins, losses):
    """Two-sided exact equal-tail binomial test conditional on all non-tied signs."""
    n = wins + losses
    if n == 0:
        return 1.
    tail = sum(comb(n, k) for k in range(min(wins, losses)+1))
    return min(1., (2*tail)/(1 << n))


@lru_cache(maxsize=None)
def _critical(n):
    return student(n-1, 1-.025/3)/sqrt(n)


def _bounds(d):
    width = _critical(len(d))*stdev(d)
    return mean(d)-width, mean(d)+width


def _signs(pts, panels):
    results = []
    for phase, name, rival, metric in product(PHASES, panels, LIBS, DIRECTION):
        tasks = panels[name]
        direction = DIRECTION[metric]
        a = [pts[phase, t, "aligned"][metric] for t in tasks]
        b = [pts[phase, t, rival][metric] for t in tasks]
        d = [direction*(x-y) for x, y in zip(a, b, strict=True)]
        wins, losses = sum(x < -EPS for x in d), sum(x > EPS for x in d)
        p = sign_p(wins, losses)
        total = sum(d)
        leave = [(total-x)/(len(d)-1) for x in d]
        groups = []
        if name == "all":
            for panel, members in panels.items():
                if panel != "all":
                    groups.append(mean(v for t, v in zip(tasks, d, strict=True) if t not in members))
        r = dict(phase=phase, panel=name, metric=metric, model="aligned", rival=rival,
                 direction=direction, n=len(d), aligned_mean=mean(a), rival_mean=mean(b),
                 delta=mean(d), median=median(d), wins=wins, losses=losses,
                 ties=len(d)-wins-losses, sign_n=wins+losses, sign_p=p,
                 sign_p_bonf3=min(1., 3*p) if name == "all" and metric == "logloss" else None,
                 loo_min=min(leave), loo_max=max(leave),
                 logo_min=min(groups) if groups else None, logo_max=max(groups) if groups else None)
        require(0 < p <= 1 and p == sign_p(losses, wins), (name, rival, metric, "sign test"))
        # Check the tail sum independently via the outcomes at least as far from n/2.
        n = r["sign_n"]
        close(p, sum(comb(n, k) for k in range(n+1) if abs(2*k-n) >= abs(wins-losses))/(1 << n))
        close(r["delta"], direction*(mean(a)-mean(b)))
        results.append(r)
    return results


def _influence(pts, panels, ledger):
    tasks = panels["all"]
    group = {t: p for p, names in panels.items() if p != "all" for t in names}
    scopes = [("all", "all", "", tasks)]
    scopes.extend(("panel", p, "", members) for p, members in panels.items() if p != "all")
    scopes.extend(("task", group.get(t, "all"), t, [t]) for t in tasks)
    results = []
    for rival in LIBS:
        loss = {phase: {t: pts[phase, t, rival]["logloss"] for t in tasks} for phase in PHASES}
        ref = {t: pts["fixed", t, "aligned"]["logloss"] for t in tasks}
        gaps = {p: {t: ref[t]-loss[p][t] for t in tasks} for p in PHASES}
        for scope, panel, task, names in scopes:
            excluded = set(names)
            kept = [t for t in tasks if t not in excluded]
            row = dict(scope=scope, panel=panel, task=task, rival=rival, n=len(names), n_without=len(kept),
                       aligned_loss=mean(ref[t] for t in names))
            for phase in PHASES:
                d = gaps[phase]
                sample = [d[t] for t in names]
                rest = [d[t] for t in kept]
                full = mean(d.values())
                without = mean(rest) if rest else None
                low, high = _bounds(rest) if rest else (None, None)
                row.update({phase+"_loss": mean(loss[phase][t] for t in names),
                            phase+"_delta": mean(sample), phase+"_median": median(sample),
                            phase+"_without": without, phase+"_median_without": median(rest) if rest else None,
                            phase+"_shift": without-full if rest else None,
                            phase+"_flip": int(without*full < 0) if rest else None,
                            phase+"_low_without": low, phase+"_high_without": high})
                if rest:
                    close(len(rest)*without + len(sample)*mean(sample), len(d)*full)
            # Negative change is a reduction in the library's held-out loss after tuning.
            diff = [loss["tuned"][t]-loss["fixed"][t] for t in names]
            close(mean(diff), row["fixed_delta"]-row["tuned_delta"])
            budget = [ledger[t, seed, rival] for t, seed in product(names, SEEDS)]
            own = sum(u["budget"] for u in budget)
            total = sum(u["actual"] for u in budget)
            fixed = sum(u["fixed"] for u in budget)
            charged = sum(u["counted"] for u in budget)
            require(total >= fixed and own > 0 and total >= charged, (rival, scope, task, "budget"))
            for k, phase, method in ((own, "fixed", "aligned"), (fixed, "fixed", rival), (total, "tuned", rival)):
                close(k, len(SEEDS)*sum(pts[phase, t, method]["cpu"] for t in names))
            row.update(tuning_delta=mean(diff), tuning_median=median(diff),
                       tuning_wins=sum(v < -EPS for v in diff), tuning_losses=sum(v > EPS for v in diff),
                       fits=len(budget), trials=sum(u["trials"] for u in budget),
                       native_trials=sum(u["native_trials"] for u in budget),
                       native_selected=sum(u["native_selected"] for u in budget),
                       novel_selected=sum(u["novel"] for u in budget),
                       met=sum(u["met"] for u in budget), aligned_cpu=own, fixed_cpu=fixed, tuned_cpu=total,
                       counted_cpu=charged, extra_cpu=total-fixed, tuned_ratio=total/own, counted_ratio=charged/own)
            results.append(row)
    return results


def _check(tag, panels, signs, influence):
    published = {(r["phase"], r["panel"], r["rival"], r["metric"]): r for r in table(tag, "effects")}
    by_key = {(r["phase"], r["panel"], r["rival"], r["metric"]): r for r in signs}
    require(len(signs) == len(by_key) == len(panels)*len(PHASES)*len(DIRECTION)*len(LIBS),
            "Sign coverage")
    for key, r in published.items():
        ours = by_key[key]
        close(r["delta"], ours["delta"])
        require(all(int(r[f]) == ours[f] for f in ("wins", "losses")), ("Sign counts", key))
    require(len(influence) == len(LIBS)*(len(panels)+len(panels["all"])), "Deletion coverage")
    for r in influence:
        if r["scope"] != "task":
            for phase in PHASES:
                row = by_key[phase, r["panel"], r["rival"], "logloss"]
                close(row["delta"], r[phase+"_delta"])
                close(row["median"], r[phase+"_median"])
    for rival, phase in product(LIBS, PHASES):
        row = by_key[phase, "all", rival, "logloss"]
        for scope, key in (("task", "loo"), ("panel", "logo")):
            deleted = [r[phase+"_without"] for r in influence if r["rival"] == rival and r["scope"] == scope]
            if deleted:
                close(row[key+"_min"], min(deleted))
                close(row[key+"_max"], max(deleted))
        sample = [r[phase+"_delta"] for r in influence if r["scope"] == "task" and r["rival"] == rival]
        low, high = _bounds(sample)
        bounds = published[phase, "all", rival, "logloss"]
        close(low, bounds["low"])
        close(high, bounds["high"])


def _encode(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        require(all(not isinstance(x, float) or isfinite(x) for x in r.values()), "Non-finite diagnostic")
        writer.writerow({k: format(x, ".12g") if isinstance(x, float) else x for k, x in r.items()})
    return stream.getvalue().encode()


def _tables(tag):
    cfg, points, detail = audit(tag)
    panels = cfg["panels"]
    pts = {(r["phase"], r["task"], r["model"]): r for r in points}
    ledger = {(r["task"], r["seed"], r["model"]): r for r in detail}
    require(len(pts) == len(points) and len(detail) == len(ledger), "Duplicate keys")
    for t in cfg["order"]:
        for metric in (*DIRECTION, "cpu"):
            require(pts["fixed", t, "aligned"][metric] == pts["tuned", t, "aligned"][metric],
                    (t, "candidate differs between phases"))
    signs = _signs(pts, panels)
    influence = _influence(pts, panels, ledger)
    _check(tag, panels, signs, influence)
    return {"sign.csv": _encode(signs), "influence.csv": _encode(influence)}


def verify():
    for path, data in _tables(203).items():
        require((OUT/path).read_bytes() == data, (203, path, "recomputation"))
        print(f"203 verified {path} with {len(data.splitlines())-1} rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    if parser.parse_args().build:
        for path, data in _tables(203).items():
            (OUT/path).write_bytes(data)
    verify()
