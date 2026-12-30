"""Rebuild the 157–160 summaries and certify the population floors with Python -S."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import exp, fsum, isclose, isfinite, log, prod, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.joint115.verify import ROOT, archive, require, student
from research.confirm143.check_bench import LIBS, PRED, _contrast, _csv, _json, _rank
from research.confirm143.check_scale import _protocol, _reduce, _short_fit, _table


DUO = ("duo", "grid", "screened")
BRANCH = ("local", "shared")
EXTRA = ("axis5", *LIBS)
LAWS = ("chain", "xor", "additive")
WIDTHS = (5, 9)
SEEDS = range(159002, 159050)


def _hashes(r, fields):
    require(all(len(r[k]) == 64 and len(bytes.fromhex(r[k])) == 32 for k in fields.split()),
            ("Invalid digest", r["model"]))


def _historical():
    designs, fits = {}, {}
    for r in archive(155, 45)+archive(156, 14):
        t, m = r["task"], r["model"]
        require(designs.setdefault(t, r["design"]) == r["design"] and (t, m) not in fits,
                (t, m, "historical pairing"))
        fits[t, m] = r
    for r in archive(151, 4):
        fits["mobility", r["model"]] = r
    require(len(set(designs.values())) == 7, "Historical designs")
    return designs, fits


def _record(t, r):
    fit, predict, peak = r["cpu"], r["predict"], r["rss"]
    if isinstance(fit, dict):  # 151 has separate CPU, elapsed time and memory measurements.
        fit, predict, peak = fit["fit"], predict["cpu"], peak["fit"]
    return dict(task=t, model=r["model"], steps=sum(r["rounds"]), fit=fit, predict=predict,
                peak=peak, **_short_fit(r))


def _structure(r, limits, paired):
    m, levels = r["model"], r["structure"]
    field = "joint" if paired else "different"
    ratio = []
    for j, (s, n, w, depth) in enumerate(zip(levels, r["rounds"], r["weights"], limits, strict=True)):
        count = s[field]
        require(0 <= s["continued"] <= count <= s["levels"] <= n*depth, (m, j, "levels"))
        if paired:
            require(count <= (n if m != "duo" and j in (1, 5) else 0) and
                    0 <= s["rejected"] <= (n*depth if m == "screened" and j in (1, 5) else 0),
                    (m, j, "bivariate paths"))
        elif m == "shared":
            require(count == 0, "Shared route changed")
        ratio.append(w*count/(n if paired else max(s["levels"], 1)))
    require(isclose(fsum(ratio), r["weighted"], rel_tol=1e-13), (m, "weighted routes"))
    fields = ("levels", field, "continued", "rejected") if paired else ("levels", field, "continued")
    return dict(model=m, weighted=fsum(ratio), error=r["error"],
                **{k: sum(s[k] for s in levels) for k in fields})


def check157():
    p, old = _protocol(157), _protocol(156)
    tasks, models = p["order"], (*DUO, *BRANCH, *LIBS)
    designs, fits = _historical()
    require(p["limit"] == 48 and tasks == old["order"] and set(tasks) == designs.keys() and
            p["settings"] == [[i, local] for i in (2, 4, 5) for local in (False, True)], "157 protocol")
    depths = [len(old["settings"][i][0]) for i, _ in p["settings"]]
    details, data = [], {}
    for (t, m), r in zip(product(tasks, DUO), archive(157, 21), strict=True):
        require((r["task"], r["model"], r["design"]) == (t, m, designs[t]), (t, m, "157 split"))
        _hashes(r, "phi_hash design")
        data[t, m] = _record(t, r)
        local = fsum(r["weights"][1::2])
        require(isclose(local, r["local"], rel_tol=1e-13), (t, m, "local weight"))
        details.append(dict(task=t, local=local, **_structure(r, depths, True)))

    # 157 imported 156 CSV controls at 12 significant digits. Recreate that precision
    # from the original journals, then check sensitivity to exact ties separately.
    full = {k: v.copy() for k, v in data.items()}
    for key in product(tasks, (*BRANCH, *LIBS)):
        full[key] = row = _record(key[0], fits[key])
        data[key] = {k: float(format(x, ".12g")) if isinstance(x, float) else x for k, x in row.items()}
    _rank(data, tasks, models)
    _rank(full, tasks, models)
    records = list(data.values())
    _table(157, "tasks", "task model", records)
    _table(157, "geometry", "task model", details)
    _table(157, "means", "model", _reduce(records, "model", "logloss auc brier rank", "fit predict", "peak"))
    loss = {m: [data[t, m]["logloss"] for t in sorted(tasks)] for m in models}
    effects = [dict(model=m, reference=v, **_contrast(sorted(tasks), loss[m], loss[v], 1))
               for m, v in product(DUO, models) if m != v]
    _csv(157, "contrasts", "model reference", effects)
    changed = {k: full[k]["rank"] for k in data if data[k]["rank"] != full[k]["rank"]}
    require(changed == {**{("mobility", m): 2.5 for m in (*DUO, "shared")},
                        ("sftrees", "duo"): 3.5, ("sftrees", "local"): 3.5}, "157 tie sensitivity")
    ranks = ", ".join(f"{m}={mean(full[t,m]['rank'] for t in tasks):.4f}" for m in (*DUO, *BRANCH))
    print(f"157 verified 56 scores and 21 contrasts. Mean ranks with unrounded controls: {ranks}.")


def _paths(r, limit):
    require(len(r["weights"]) == len(r["rounds"]) == len(r["evaluated"]) == 6 and
            all(1 <= n <= j <= limit for n, j in zip(r["rounds"], r["evaluated"])) and
            min(r["weights"]) >= 0 and isclose(fsum(r["weights"]), 1., abs_tol=1e-10, rel_tol=0.),
            ("Six paths", r["model"]))
    _hashes(r, "curves_hash design")


def check158():
    p, base, old = _protocol(158), _json(151), _json(156)
    models, t = (*LIBS, *BRANCH), "mobility"
    designs, fits = _historical()
    require(p["task"] == t and p["seed"] == 151011 and p["limit"] == 192 and p["patience"] == 50 and
            p["data"] == base["data"] and p["design"] == designs[t] and p["order"] == list(models) and
            all(p["settings"][m] == base["settings"][m] for m in LIBS) and
            all(p["settings"][m] == dict(old["params"], local=m == "local", n_estimators=192,
                                         random_state=151011) for m in BRANCH), "158 protocol")
    data, geometry, paths = {}, [], []
    for m, r in zip(models, archive(158, 5), strict=True):
        before = fits[t, m]
        _short_fit(before)
        _paths(r, 192)
        _hashes(r, "first_hash raw_hash pred_hash")
        require((r["task"], r["model"], r["seed"], r["design"]) == (t, m, 151011, designs[t]) and
                r["first_hash"] == before["curves_hash"] and r["first_rounds"] == before["rounds"] and
                r["first_weights"] == before["weights"] and 0 <= r["auc"] <= 1 and
                0 <= r["brier"] <= 1 and 0 <= r["logloss"] < before["logloss"], (m, "158 prefix or loss"))
        if m in BRANCH:
            _hashes(r, "phi_hash")
            require(0 <= r["error"] <= 1e-8, (m, "reconstruction"))
            geometry.append(_structure(r, [len(a[0]) for a in old["settings"]], False))
        cols = ("evaluated", "best_rounds", "min_loss", "rounds", "weights")
        for i, (count, best, v, n, w) in enumerate(zip(*(r[k] for k in cols), strict=True)):
            require(1 <= best <= count and 0 <= v < float("inf") and
                    (count == 192 or (m in BRANCH and count == best+50)), (m, i, "stopping"))
            paths.append(dict(model=m, path=i+1, evaluated=count, best=best, min_loss=v, rounds=n, weight=w,
                              initial_rounds=before["rounds"][i], initial_weight=before["weights"][i]))
        data[m] = dict(model=m, prior_loss=before["logloss"], change=r["logloss"]-before["logloss"],
                       evaluated=sum(r["evaluated"]), steps=sum(r["rounds"]), at_cap=r["rounds"].count(192),
                       fit_cpu=r["cpu"], predict_cpu=r["predict"], peak_mib=r["rss"], **{k: r[k] for k in PRED})
    for field, key in (("prior_loss", "prior_rank"), ("logloss", "rank")):
        for i, m in enumerate(sorted(data, key=lambda a: data[a][field]), 1):
            data[m][key] = i
    require(data["shared"]["prior_rank"] == data["xgboost"]["rank"] == 1, "158 budget reversal")
    effects = []
    for m, v in product(BRANCH, models):
        if m != v:
            prior = data[m]["prior_loss"]-data[v]["prior_loss"]
            diff = data[m]["logloss"]-data[v]["logloss"]
            effects.append(dict(model=m, reference=v, prior_delta=prior, delta=diff, shift=diff-prior))
    _table(158, "means", "model", list(data.values()))
    _table(158, "effects", "model reference", effects)
    _table(158, "geometry", "model", geometry)
    _table(158, "paths", "model path", paths)
    print("158 verified 30 matched prefixes and the reversal between shared and XGBoost.")


def _simulation_protocol(tag):
    p = _json(tag)
    for path, digest in p["sources"].items():
        blob = (ROOT/path).read_bytes()
        if path.endswith((".py", ".md")):
            blob = blob.replace(b"\r\n", b"\n")
        require(sha256(blob).hexdigest() == digest, (tag, path))
    return p


@lru_cache(None)
def _certificate(law):
    """The chain loses exactly its last term under the constrained optimum.

    Products u2,...,u5 are independent. Dropping .19*u5 therefore gives an
    admissible logit. Its risk gradient is -.19*u5, certifying optimality.
    Independent nuisance signs leave the certificate unchanged.
    """
    slope = -.19 if law == "chain" else 0.
    entropy, cross, orthogonal = [], [], []
    for x in product((-1, 1), repeat=5):
        u2, u3, u4, u5 = (prod(x[:i]) for i in range(2, 6))
        if law == "chain":
            p = (100+32*u2+14*u3+11*u4+38*u5)/200
        elif law == "xor":
            p = .15 if u2 == 1 else .85
        else:
            p = 1/(1+exp(-sum(a*b for a, b in zip(x, (5, 4, -3, 2, 1)))/5))
        q = p+slope*u5
        entropy.append(-p*log(p)-(1-p)*log(1-p))
        cross.append(-p*log(q)-(1-p)*log(1-q))
        orthogonal.append(u5*log(q/(1-q)))
    require(abs(mean(orthogonal)) < 1e-14, (law, "orthogonality"))
    return mean(entropy), mean(cross), slope


def _risk(r):
    bayes, bound, slope = _certificate(r["law"])
    # Convexity yields this tangent bound even for methods with a nonzero fifth coefficient.
    require(isfinite(r["logloss"]) and isfinite(r["coefficient"]) and
            r["logloss"]+1e-12 >= max(bayes, bound+slope*r["coefficient"]) and
            0 <= r["cpu"] < float("inf"), (r["model"], r["seed"], "population bound"))
    return bayes, bound


def _pilot():
    p = _simulation_protocol(159)
    require((p["n"], p["limit"]) == (8192, 32) and p["widths"] == list(WIDTHS) and
            p["laws"] == list(LAWS) and p["seeds"] == list(SEEDS) and set(p["methods"]) == set(DUO)
            and all(p["methods"][m] == dict(_json(157)["params"], mode=m, n_estimators=32)
                    for m in DUO), "159 protocol")
    records, designs = {}, {}
    for key, r in zip(product(WIDTHS, LAWS, SEEDS, DUO), archive(159, 864), strict=True):
        w, law, seed, m = key
        _hashes(r, "raw design terms")
        bayes, bound = _risk(r)
        require(key == (r["width"], r["law"], r["seed"], r["model"]) and
                designs.setdefault(key[:3], r["design"]) == r["design"] and
                abs(r["bayes"]-bayes) < 1e-13 and abs(r["floor"]-bound) < 1e-13 and
                0 <= r["error"] < 1e-10 and 0 <= r["support"] <= (4 if m == "duo" else 5) and
                0 <= r["hits"] <= 64 and 0 <= r["weighted"] <= min(32, r["hits"])+1e-12 and
                (r["support"] == 5 if r["hits"] else abs(r["coefficient"]) <= 1e-12) and
                (w != 5 or bool(r["hits"]) == (r["support"] == 5)), ("159", key))
        records[key] = r
    require(len(set(designs.values())) == 288, "Repeated design")
    return records


def _interval(values):
    center = mean(values)
    radius = student(47, .975)*stdev(values)/sqrt(48)
    return dict(low=center-radius, high=center+radius)


def check159():
    records, rows = _pilot(), []
    for w, law, m in product(WIDTHS, LAWS, DUO):
        data = [records[w, law, seed, m] for seed in SEEDS]
        bayes, bound, _ = _certificate(law)
        gaps = [r["logloss"]-bound for r in data]
        rows.append(dict(width=w, law=law, model=m, bayes=bayes, floor=bound, gap=mean(gaps),
                         below=sum(v < -1e-10 for v in gaps), any_hit=sum(r["hits"] > 0 for r in data),
                         error=max(r["error"] for r in data), **_interval(gaps),
                         **{k: mean(r[k] for r in data) for k in ("logloss", "weighted", "coefficient")}))
    _csv(159, "means", "width law model", rows)
    print(f"159 verified 864 fits and 18 summaries. Closed-form chain floor {_certificate('chain')[1]:.12f}.")


def check160():
    records, p = _pilot(), _simulation_protocol(160)
    require(p["methods"] == list(EXTRA) and p["limit"] == 32, "160 protocol")
    for i, (a, b) in enumerate(zip(_json(156)["settings"], p["axis5"], strict=True)):
        shape = a[0].copy()
        if i in (2, 4, 5):
            j = max(j for j, n in enumerate(shape) if n == 4)
            shape[j:j+1] = [2, 2]
        require(b == [shape, *a[1:]] and prod(a[0]) == prod(shape), (i, "160 path capacity"))
    for key, r in zip(product(WIDTHS, LAWS, SEEDS, EXTRA), archive(160, 1152), strict=True):
        parent = records[(*key[:3], "grid")]
        _paths(r, 32)
        _hashes(r, "raw")
        _risk(r)
        require(key == (r["width"], r["law"], r["seed"], r["model"]) and
                r["design"] == parent["design"] and r["evaluated"] == [32]*6 and
                (key[-1] != "axis5" or 0 <= r["error"] < 1e-10), ("160", key))
        records[key] = r
    rows = []
    for w, law, m in product(WIDTHS, LAWS, (*DUO, *EXTRA)):
        data = [records[w, law, seed, m] for seed in SEEDS]
        delta = [records[w, law, r["seed"], "grid"]["logloss"]-r["logloss"] for r in data]
        rows.append(dict(width=w, law=law, model=m, delta=mean(delta), **_interval(delta),
                         wins=sum(d < -1e-12 for d in delta), losses=sum(d > 1e-12 for d in delta),
                         **{k: mean(r[k] for r in data) for k in ("logloss", "coefficient")}))
    _csv(160, "means", "width law model", rows)
    print("160 verified 1,152 additional fits, matched designs and 42 paired summaries.")


if __name__ == "__main__":
    check157()
    check158()
    check159()
    check160()
