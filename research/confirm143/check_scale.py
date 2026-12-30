"""Standard-library audit of compression, exact norms and scale studies 144–155."""
from collections import defaultdict
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
from math import comb, factorial, gamma, isfinite, isclose, pi, sqrt
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.joint115.verify import ROOT, RESULTS, archive, close, require, table
from research.confirm143.check_bench import LIBS, PRED, _contrast, _json, _rank, _sha


CONTROLS = ("streamed", *LIBS)
ARMS = ("mixed", "single", "pooled")


def _protocol(tag):
    p = _json(tag)
    for path, digest in p["files"].items():
        blob = (ROOT/path).read_bytes()
        if path.endswith((".py", ".md")):
            blob = blob.replace(b"\r\n", b"\n")
        require(sha256(blob).hexdigest() == digest, (tag, path))
    return p


def _table(tag, name, keys, expected):
    """These CSVs have twelve significant digits. Retain relative precision near zero."""
    def key(r):
        return tuple(float(r[k]) if k == "budget" else str(r[k]) for k in keys.split())

    data = table(tag, name, len(expected))
    actual = {key(r): r for r in data}
    require(len(actual) == len(data), (tag, name, "duplicate"))
    for row in expected:
        found = actual.pop(key(row))
        require(row.keys() == found.keys(), (tag, name, "columns"))
        for field, value in row.items():
            obs = found[field]
            if type(value) in (float, int):
                ok = bool(obs) and isfinite(value) and isclose(float(obs), value, rel_tol=8e-12)
            else:
                ok = obs == ("" if value is None else str(value))
            require(ok, (tag, name, key(row), field, obs, value))


def _reduce(rows, keys, averages="", totals="", maxima=""):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys.split())].append(row)
    result = []
    for values, group in groups.items():
        summary = dict(zip(keys.split(), values, strict=True))
        for fields, func in ((averages, mean), (totals, sum), (maxima, max)):
            for k in fields.split():
                summary[k] = func(r[k] for r in group)
        result.append(summary)
    return result


def _bound(budget, radius, score, phi, error):
    require(0 <= radius <= budget and 0 <= score <= radius+1e-9 and 0 <= phi <= 2*radius+1e-9
            and 0 <= error <= 1e-9, ("Snapshot", budget, radius, score, phi, error))


def check144():
    p = _protocol(144)
    jobs = [[m, f, s] for m in ("stream", "concentrated") for f in ("smooth", "parity", "mixed")
            for s in range(144001, 144013)]
    require(p["jobs"] == jobs and p["budgets"] == [0, 1e-6, .01, .1] and
            p["groups"] == [4, 0, 3, 0, 5, 1, 2, 1], "144 design")
    tasks = []
    for job, r in zip(jobs, archive(144, 72), strict=True):
        paths, steps = r["paths"], r["steps"]
        require(job == [r["method"], r["family"], r["seed"]] and r["probes"] == 256+8*64+32+72
                and paths == (6 if job[0] == "stream" else 18) and paths <= steps <= 64*paths, job)
        for b, a in zip(p["budgets"], r["results"], strict=True):
            _bound(b, a["radius"], a["delta"], a["delta_phi"], a["error"])
            require(a["budget"] == b and 0 <= a["delta_p"] <= a["radius"]/4+1e-9 and
                    1 <= a["paths"] <= paths and a["paths"] <= a["steps"] <= steps and
                    (b or (a["paths"], a["steps"]) == (paths, steps)), ("144 pruning", job, b))
            paths, steps = a["paths"], a["steps"]
            tasks.append(dict(method=job[0], family=job[1], seed=job[2], saved=1-steps/r["steps"],
                              **{k: v for k, v in a.items() if k != "digest"}))
    _table(144, "tasks", "method family seed budget", tasks)
    means = _reduce(tasks, "method budget", "saved paths steps", maxima="radius delta delta_p delta_phi error")
    _table(144, "means", "method budget", means)
    print(f"144: 288 snapshots, largest reconstruction error {max(r['error'] for r in means):.3g}.")


def check145():
    p, old = _protocol(145), _json(135)
    require(p["archive"] == _sha(135) and p["order"] == old["order"] and p["block"] == 32 and
            old["model"]["pairs"] == 16 and p["budget"] == 1e-6, "145 protocol")
    saved = _json(135, "checksums.json")
    require(all(_sha(135, f) == h for f, h in saved.items()), "135 historical archive")
    previous = {r["task"]: r for r in archive(135, 6)}
    tasks, storage = [], []
    for t, r in zip(p["order"], archive(145, 6), strict=True):
        ref = previous[t]
        z = r["records"]["python"]
        require(t == r["task"] and ref["protocol"] == p["archive"] and
                all(ref[k] == v for k, v in old["data"][t].items()) and ref["curves_hash"] == r["curves_hash"]
                and r["archive_hash"] == ref["raw_hash"] and r["weight_error"] == r["archive_error"] == 0 and
                all(z[k] == ref[k] for k in (*PRED, "phi_hash", "pred_hash", "raw_hash")), (t, "135 match"))
        n = ref["n_train"]-ref["n_inner"]
        total = sum(ref["evaluated"])
        require(ref["trace_bytes"] == 8*total*n and r["scores_bytes"] == 8*total*32, (t, "storage"))
        storage.append(dict(task=t, n_train=ref["n_train"], n_valid=n, old_cpu=ref["cpu"],
                            fit_cpu=r["cpu"]["fit"], old_mib=ref["fit_peak_mib"], peak_mib=r["rss"]["fit"],
                            storage_mib=8*total*32/2**20, old_storage_mib=8*total*n/2**20,
                            old_match=True, weight_error=0, logit_error=0))
        for kind in ("python", "packed", "bounded"):
            a = r["records"][kind]
            _bound(p["budget"] if kind == "bounded" else 0, a["radius"], a["difference"],
                   a["phi_difference"], a["reconstruction"])
            require(abs(a["logloss"]-z["logloss"]) <= a["difference"]+1e-9 and
                    1 <= a["paths"] <= 6 and a["paths"] <= a["steps"] <= sum(ref["rounds"]) and
                    (kind == "bounded" or (a["paths"] == 6 and a["steps"] == sum(ref["rounds"])
                                           and a["phi_hash"] == ref["phi_hash"])), (t, kind))
            tasks.append(dict(task=t, model=kind, pack_cpu=r["cpu"][kind], predict_cpu=r["predict"][kind][0],
                              predict=r["predict"][kind][1], explain_cpu=r["explain"][kind],
                              **{k: v for k, v in a.items() if not k.endswith("_hash")}))
    means = _reduce(tasks, "model", "logloss auc brier", "paths steps pack_cpu predict_cpu predict explain_cpu",
                    "radius difference phi_difference reconstruction")
    for row in means:
        row["speedup"] = means[0]["predict_cpu"]/row["predict_cpu"]
    _table(145, "tasks", "task model", tasks)
    _table(145, "storage", "task", storage)
    _table(145, "means", "model", means)
    print(f"145: six exact matches to 135, bounded prediction CPU ratio {means[-1]['speedup']:.3f}.")


def check149():
    p = _protocol(149)
    history = {r["task"]: r for r in archive(139, 40) if r["seed"] == 131011}
    require(p["previous"] == _json(139) and p["seed"] == 131011 and p["budgets"] == [1e-6, .001, .01, .1]
            and len(history) == 20 and set(history) == set(p["tasks"]), "149 protocol")
    tasks = []
    for t, r in zip(p["tasks"], archive(149, 20), strict=True):
        prev = history[t]
        model = next(a for a in prev["fits"] if a["model"] == "concentrated")
        steps = sum(sum(a["rounds"]) for a in prev["parts"])
        paths = r["paths"]
        require(paths == 18 and r["task"] == t and r["rounds"] == steps and
                3 < r["groups"] == model["explain"]["groups"] and r["logloss"] == model["logloss"] and
                r["raw_hash"] == model["raw_hash"] == model["explain"]["raw_hash"], (t, "139 match"))
        for b, a in zip(p["budgets"], r["results"], strict=True):
            _bound(b, a["radius"], a["logit_error"], a["phi_error"], a["check"])
            change = a["logloss"]-model["logloss"]
            require(a["budget"] == b and a["n"] == 128 and 0 <= a["violation"] <= 1e-9 and
                    1 <= a["paths"] <= paths and a["paths"] <= a["rounds"] <= steps and
                    0 <= a["simple"] <= a["fields"] <= a["pair"] <= a["same"] <= a["n"]
                    and abs(change) <= a["logit_error"]+1e-9, (t, b))
            paths, steps = a["paths"], a["rounds"]
            tasks.append(dict(task=t, changed=paths < 18, saved=1-steps/r["rounds"], groups=r["groups"],
                              delta=change, **{k: v for k, v in a.items() if k != "digest"}))
    _table(149, "tasks", "task budget", tasks)
    for name in ("means", "pruned"):
        subset = [r for r in tasks if name == "means" or r["changed"]]
        rows = _reduce(subset, "budget", "delta paths saved", "n simple fields pair same changed",
                       "logit_error phi_error violation check")
        for row in rows:
            row["coverage"] = row["pair"]/row["n"]
        _table(149, name, "budget", rows)
        if name == "pruned":
            require(sorted((r["budget"], r["changed"], r["n"], r["simple"], r["fields"], r["pair"], r["same"])
                           for r in rows) == [(.001, 2, 256, 256, 256, 256, 256), (.01, 6, 768, 457, 557, 569, 766),
                                        (.1, 19, 2432, 348, 783, 901, 2404)], "149 manuscript counts")
    print("149: 20 original models matched to 139 and all 80 certificate summaries verified.")


def _pair_norms(d):
    """Direct row sums over the four membership patterns and d-2 remaining players."""
    weight = [factorial(k)*factorial(d-1-k) for k in range(d)]
    difference = total = 0
    for k in range(d-1):
        copies = comb(d-2, k)
        for i in (0, 1):
            for j in (0, 1):
                a = (2*i-1)*weight[k+j]
                b = (2*j-1)*weight[k+i]
                difference += copies*abs(a-b)
                total += copies*abs(a+b)
    require(difference == 2*factorial(d) and
            Fraction(total, factorial(d)) == 3-Fraction(1, 2*((d+1)//2)-1), ("149 pair norms", d))


def _shapley_masks(d):
    """Bit masks for size-k predecessor coalitions omitting player i."""
    edges = []
    for i in range(d):
        masks = [0]*d
        for s in range(1 << d):
            if not s & (1 << i):
                masks[s.bit_count()] |= 1 << s
        edges.append([(mask, 2*factorial(k)*factorial(d-1-k)) for k, mask in enumerate(masks)])
    return edges


def _vector(pos, d, edges):
    """Compute d! * phi on a sign game by counting +/- transitions in parallel."""
    game = pos | (1 << ((1 << d)-1))
    result = []
    for i, groups in enumerate(edges):
        after = game >> (1 << i)
        result.append(sum(c*((after & mask).bit_count()-(game & mask).bit_count()) for mask, c in groups))
    return result


def check150():
    p = _protocol(150)
    norms = _json(150, "norms.json")
    blob = gzip.decompress((RESULTS/"150/games.csv.gz").read_bytes())
    require(p["dimensions"] == list(range(1, 9)) and sha256(blob).hexdigest() == norms["games_csv_sha256"],
            "150 game archive")
    groups = defaultdict(list)
    for r in csv.DictReader(blob.decode("ascii").splitlines()):
        groups[int(r["d"])].append(int(r["positive_proper_subsets_hex"], 16))
    counts = (1, 1, 2, 4, 12, 56, 576, 16640)
    squared = ("4", "4", "4", "4", "62/15", "104/25", "2236/525", "212/49")
    require(sorted(groups) == p["dimensions"], "150 dimensions")
    for d, r in zip(p["dimensions"], norms["records"], strict=True):
        unit = factorial(d)
        limits = Fraction(squared[d-1])*unit**2
        forms, edges = groups[d], _shapley_masks(d)
        require(r["d"] == d and r["scale"] == unit and r["squared"] == squared[d-1] and
                r["families"] == len(forms) == counts[d-1] and forms == sorted(set(forms)), ("150 grid", d))
        target = int(limits)
        require(target == limits, "Nonintegral maximum")
        winners = []
        for pos in forms:
            width = 1 << d
            require(0 <= pos < 1 << (width-1) and not pos & 1 and
                    pos ^ int(format(pos, f"0{width}b")[::-1], 2) == (1 << width)-2-(1 << (width-1)),
                    (d, "Complement signs"))
            phi = _vector(pos, d, edges)
            magnitude = sum(x*x for x in phi)
            require(sum(phi) == 2*unit and magnitude <= target, (d, pos, "Norm or efficiency"))
            if magnitude == target:
                winners.append((hex(pos), phi))
        require(winners and len(winners) == r["maximizers"] and
                winners[0] == (r["witness"], r["scaled_phi"]), (d, "Norm witness"))
        if d > 1:
            h = sum(1/sqrt(k*(d-k)) for k in range(1, d))
            a = gamma((d-1)/2)/(sqrt(pi)*gamma(d/2))
            require(4/d+d*(a*h)**2-1e-12 <= float(Fraction(r["squared"])) <=
                    4/d+d*h*h/(d-1)+1e-12, (d, "Spherical lower and size-level upper bounds"))
    witness = sum(1 << s for s in range(1, 255) if 3*(s >> 3).bit_count() > 5*(s & 7).bit_count())
    require(witness in groups[8] and _vector(witness, 8, _shapley_masks(8)) ==
            [factorial(8)//14*k for k in [-9]*3+[11]*5], "150 manuscript witness")
    for d in range(2, 65):
        _pair_norms(d)
    print("150: all 17,292 archived games, eight exact maxima, witnesses and pair constants through d=64.")


def _short_fit(r):
    require(r["evaluated"] == [48]*6 and len(r["weights"]) == len(r["rounds"]) == 6 and
            min(r["weights"]) >= 0 and all(1 <= n <= 48 for n in r["rounds"]) and
            0 <= r["auc"] <= 1 and 0 <= r["brier"] <= 1 and 0 <= r["logloss"] < float("inf") and
            0 <= r.get("error", 0) <= 1e-8 and all(len(bytes.fromhex(r[k])) == 32 for k in
            ("raw_hash", "pred_hash", "curves_hash")), ("Short fit", r["model"]))
    close(sum(r["weights"]), 1.)
    return {k: r[k] for k in PRED}


def _million():
    p = _protocol(151)
    data = p["data"]
    require(p["limit"] == 48 and p["methods"] == list(CONTROLS) and
            (data["inner"], data["valid"], data["test"]) == (885320, 211089, 203591) and
            len(data["columns"]) == 16 and data["seed"] == 151011, "151 inputs")
    before = _json(151, "protocol-v1.json")
    path = "research/million151/run.py"
    code = (ROOT/path).read_bytes().replace(b"\r\n", b"\n").replace(b"bench.run.digest(", b"bench.digest(")
    p["files"][path] = sha256(code).hexdigest()
    require(p == before, "151 registration correction")
    result = {}
    for m, r in zip(CONTROLS, archive(151, 4), strict=True):
        require(r["model"] == m and r["weights"][-1] == 1 and r["rounds"][-1] == 48, (m, "151 last path"))
        result[m] = dict(model=m, **_short_fit(r), steps=sum(r["rounds"]), fit_cpu=r["cpu"]["fit"],
                         seconds=r["cpu"]["wall"], peak_mib=r["rss"]["fit"], predict_cpu=r["predict"]["cpu"],
                         compressed_cpu=r["predict"].get("compressed"))
        if m == "streamed":
            _bound(1e-6, r["radius"], r["logit_error"], r["phi_error"], r["error"])
            require(r["paths"] == 1 and r["logit_error"] == 0, "151 snapshot")
    return result


def check151():
    scores = _million()
    _table(151, "means", "model", list(scores.values()))
    require(all(scores[m][k] < scores["streamed"][k] for m in LIBS for k in ("fit_cpu", "logloss")),
            "151 performance comparison")
    print("151: verified all four six-path runs, 1,096,409 training rows and the one-path snapshot.")


def check155():
    p = _protocol(155)
    models, tasks = (*ARMS, *CONTROLS), p["order"]
    require(p["early"] == _sha(135) and tasks == ["mobility", *_json(135)["order"]] and
            p["limit"] == 48 and p["methods"] == list(models) and len(p["settings"]) == 6,
            "155 grid or historical link")
    grid = [(t, m) for t in tasks for m in (ARMS if t == "mobility" else models)]
    scores, design, geometry, mass = {}, {}, [], []
    for (t, m), r in zip(grid, archive(155, 45), strict=True):
        require((t, m) == (r["task"], r["model"]) and design.setdefault(t, r["design"]) == r["design"],
                ("155 design", t, m))
        count = sum(r["rounds"])
        scores[t, m] = dict(task=t, model=m, steps=count, peak=r["rss"], fit=r["cpu"],
                            predict=r["predict"], **_short_fit(r))
        if m in ARMS:
            allowed = [i for i, cfg in enumerate(p["settings"]) if cfg[4] and m != "single"]
            require(0 <= r["continued"] <= r["joint"] <= r["nonconstant"] <= count and
                    r["joint"] <= sum(r["rounds"][i] for i in allowed) and
                    r["continued"] <= sum(r["rounds"][i] for i in allowed if p["settings"][i][1] > 2)
                    and count <= r["cells"] <= count*4096, ("155 geometry", t, m))
            fields = ("joint", "continued", "nonconstant", "cells", "error", "explain")
            geometry.append(dict(task=t, model=m, steps=count, **{k: r[k] for k in fields}))
            if m == "mixed":
                mass.append(sum(r["weights"][i] for i in allowed))
    require(len(set(design.values())) == 7, "155 missing designs")
    for m, r in _million().items():
        scores["mobility", m] = dict(task="mobility", model=m, steps=r["steps"], peak=r["peak_mib"],
                                     fit=r["fit_cpu"], predict=r["predict_cpu"], **{k: r[k] for k in PRED})
    _rank(scores, tasks, models)
    records = list(scores.values())
    means = _reduce(records, "model", "logloss brier auc rank", "fit predict", "peak")
    _table(155, "geometry", "task model", geometry)
    _table(155, "tasks", "task model", records)
    _table(155, "means", "model", means)
    loss = {m: [scores[t, m]["logloss"] for t in tasks] for m in models}
    comparisons = [dict(reference=m, **_contrast(tasks, loss["mixed"], loss[m], 1)) for m in models[1:]]
    _table(155, "contrasts", "reference", comparisons)
    print(f"155: 45 runs and four controls from 151, six paired comparisons, "
          f"max weight on paths allowing joint tests {max(mass):.6g}.")


if __name__ == "__main__":
    check144()
    check145()
    check149()
    check150()
    check151()
    check155()
