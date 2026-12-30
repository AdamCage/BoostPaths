"""Audit studies 165 through 176 from the archived journals without scientific dependencies."""
from collections import defaultdict
from hashlib import sha256
from itertools import product, combinations
import json
from math import log, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.confirm143.check_bench import LIBS, PRED, SIGNS, _csv, _rank
from research.confirm143.check_scale import _protocol
from research.joint115.verify import RESULTS, archive, close, require, student
from research.suite169.check import _pair, check169

FOLDERS = ("fork165", "compiled166", "routes167", "consensus168", "suite169", "compiled170",
           "depth171", "horizon172", "ladder173", "cat174", "anchor175", "transfer176")
MANIFEST = RESULTS/"176/manifest.json"
MODULES = ("fork_kernel", "fork_table", "consensus_fork", "calibrated_fork", "compiled_duo", "compiled_fork",
           "ladder_fork", "anchored_fork")
SEEDS = (161011, 161014)
TASKS = ("cfs2017", "beijing", "chifood", "fpafod", "gzh", "nfdb", "shuttle")
FORK = ("axis", "grid", "surface", "shared_axis", "shared_grid", "shared_surface")


def hashes():
    paths = {ROOT/f"src/boostpaths/{m}.py" for m in MODULES}
    paths.add(RESULTS/"164/manifest.json")
    for n, folder in enumerate(FOLDERS, 165):
        paths.add(ROOT/f"research/{n}.md")
        paths.update(p for p in (ROOT/"research"/folder).iterdir() if p.suffix in (".md", ".py"))
        paths.update((ROOT/"tests").glob(f"test_*{n}*.py"))
        paths.update(p for p in (RESULTS/str(n)).rglob("*") if p != MANIFEST and
                     p.suffix in (".json", ".jsonl", ".csv", ".html", ".gz"))
    checksums = {}
    for p in sorted(paths):
        body = p.read_bytes()
        if p.suffix in (".py", ".md", ".html", ".jsonl"):
            body = body.replace(b"\r\n", b"\n")
        checksums[p.relative_to(ROOT).as_posix()] = sha256(body).hexdigest()
    return checksums


def entropy(p):
    return -p*log(p)-(1-p)*log(1-p)


def interval(values, q=.975):
    m = mean(values)
    d = student(len(values)-1, q)*stdev(values)/sqrt(len(values))
    return dict(gap=m, low=m-d, high=m+d)


def check165():
    cfg = _protocol(165)
    expected = list(product((2, 3, 4), range(165001, 165129)))
    require(cfg["n"] == 4096 and cfg["modes"] == ["one", "tight", "two"], "165 design")
    opt = (entropy(.125)+entropy(.625))/2
    floor = (opt+entropy(.625))/2
    groups = defaultdict(list)
    for (k, seed), r in zip(expected, archive(165, 384), strict=True):
        close(r["bayes"], opt)
        close(r["floor"], floor)
        require((k, seed) == (r["k"], r["seed"]), "165 keys")
        fields = range(1, 2*k+1)
        cols = [(i,) for i in fields]+list(combinations(fields, k))
        require(set().union(*(cols[j] for j in r["truth"])) == set(fields), "165 target")
        for mode in cfg["modes"]:
            item = r["variants"][mode]
            ids = item["proposed"]
            found = sum(a == b for a, b in zip(ids, r["truth"], strict=True))
            used = set().union(*(cols[j] for j in ids if j >= 0))
            require(found == item["found"] and item["fields"] == 1+len(used) <= 2*k+(mode != "tight")
                    and (mode != "one" or len(set(ids)-{-1}) <= 1)
                    and item["logloss"] >= (opt if found == 2 else floor)-1e-12
                    and item["gain"] <= r["variants"]["two"]["gain"]+1e-10, "165 bound")
            groups[k, mode].append(item)
    reports = []
    for (k, mode), block in groups.items():
        d = [v["logloss"]-floor for v in block]
        reports.append(dict(k=k, mode=mode, logloss=floor+mean(d), **interval(d),
                            below=sum(x < -1e-10 for x in d), both=sum(v["found"] == 2 for v in block),
                            gain=mean(v["gain"] for v in block)))
    _csv(165, "means", "k mode", reports)


def check171():
    cfg = _protocol(171)
    opt = (entropy(.08)+entropy(.56))/2
    floor = min((opt+entropy(.32))/2, (entropy(.5)+entropy(.74))/2)
    eps = .01
    robust = .5*(floor-opt-2*eps*log((.92+eps)/(.08-eps)))-eps**2/(.08*.92)
    require(robust > .0089, "171 perturbation bound")
    require(cfg["repeat"] == 8 and cfg["modes"] == ["one", "small", "two", "complete", "axis"], "171 design")
    groups = defaultdict(list)
    for seed, r in zip(range(171001, 171257), archive(171, 256), strict=True):
        close(r["bayes"], opt)
        close(r["floor"], floor)
        require(r["seed"] == seed, "171 key")
        for mode in cfg["modes"]:
            v = r["results"][mode]
            z = v["covered"]
            require(v["second"] <= 2-(mode == "one") and v["fields"] <= 5-(mode == "small")
                    and z in (0, 1, 2) and (mode != "complete" or z == 2)
                    and (mode not in ("one", "small") or z == r["results"]["two"]["covered"])
                    and v["logloss"] >= (opt if v["second"] == 2 and v["fields"] == 5 else floor)-1e-12,
                    ("171 bound", seed))
            groups[mode, None].append(v)
            groups[mode, z].append(v)
    total, detail = [], []
    for (mode, z), block in groups.items():
        d = [v["logloss"]-floor for v in block]
        point = dict(mode=mode, n=len(d), logloss=floor+mean(d), **interval(d),
                     below=sum(x < -1e-10 for x in d), switched=sum(v["second"] == 2 for v in block))
        if z is None:
            total.append(point)
        else:
            detail.append(dict(point, covered=z))
    _csv(171, "means", "mode", total)
    _csv(171, "coverage", "mode covered", detail)


def inference(tag):
    cfg = _protocol(tag)
    modes = ("python", "compiled")
    source = 161 if tag == 166 else 167
    model = "grid" if tag == 166 else "surface"
    past = {r["task"]: r for r in archive(source, 84) if r["seed"] == 161011 and r["model"] == model}
    times, tasks, totals = [], [], []
    for r in archive(tag, 7):
        task = r["task"]
        ref = past[task]
        require(all(r[k] == ref[k] for k in ("seed", "model", "curves_hash", "rounds", "weights",
                                              "evaluated", "pred_hash", *PRED))
                and all(r[k] == ref["attribution"][k] for k in ("raw_hash", "scores_hash", "mask_hash", "exact_hash"))
                and 0 <= r["error"] < 1e-8, (tag, task))

        def summary(key, engine, unit="cpu"):
            blocks = r["cpu"][key][engine]
            require(len(blocks) == 5 and all(b["cpu"]*b["repeats"] >= .125-1e-10
                                             and b["wall"] > 0 for b in blocks), "timings")
            return median(v[unit] for v in blocks)

        pack = summary("pack", "capture")
        data = dict(task=task, steps=sum(ref["rounds"]), n_test=ref["n_test"], error=r["error"],
                    train_cpu=r["cpu"]["train"]["cpu"], warm_cpu=r["cpu"]["warm"]["cpu"],
                    pack_cpu=pack, pack_wall=summary("pack", "capture", "wall"), fit_mib=r["rss"]["after_fit"],
                    peak_mib=r["rss"]["peak"], pack_temp=r["rss"]["pack"]["capture"],
                    **{k: ref[k] for k in PRED},
                    **{a+"_"+b: r[a][b] for a, b in product(("storage", "pickle"), modes)})
        if tag == 170:
            data["descriptors"] = r["descriptors"]
        tasks.append(data)
        for call in cfg["calls"]:
            a, b = [summary(call, m) for m in modes]
            times.append(dict(task=task, call=call, original=a, compiled=b, pack=pack, speedup=a/b, once=a/(b+pack),
                              original_wall=summary(call, "python", "wall"),
                              compiled_wall=summary(call, "compiled", "wall"),
                              original_temp=r["rss"][call]["python"], compiled_temp=r["rss"][call]["compiled"]))
    for call in cfg["calls"]:
        block = [v for v in times if v["call"] == call]
        a, b, p = [sum(v[k] for v in block) for k in ("original", "compiled", "pack")]
        totals.append(dict(call=call, original=a, compiled=b, pack=p, speedup=a/b, once=a/(b+p),
                           wins=sum(v["speedup"] > 1 for v in block), wins_once=sum(v["once"] > 1 for v in block),
                           min_speedup=min(v["speedup"] for v in block)))
    _csv(tag, "tasks", "task", tasks)
    _csv(tag, "timing", "task call", times)
    _csv(tag, "means", "call", totals)

def paired(tag, by_key, models, comparisons):
    data = {}
    for task, model in product(TASKS, models):
        a, b = [by_key[task, seed, model] for seed in SEEDS]
        score = _pair(a, b)
        del score["predict"], score["explain"]
        if tag == 168:
            score["utility"] = score["top3"]+score["mask_win"]-score["fraction90"]
        data[task, model] = score
    if tag == 167:
        _rank(data, TASKS, models)
    _csv(tag, "tasks", "task model", list(data.values()))
    effects = []
    for panel in (("all", "without_fires") if tag == 167 else ("all",)):
        names = [t for t in TASKS if panel == "all" or t not in ("nfdb", "fpafod")]
        means = []
        for m in models:
            block = [data[t, m] for t in names]
            record = {"model": m}
            for k in set(block[0])-{"model", "task"}:
                vals = [float(r[k]) for r in block if r[k] is not None]
                record[k] = mean(vals) if vals else None
            means.append(record)
        if tag == 168:
            limit = means[0]["logloss"]+.0005
            best = max((v for v in means if v["logloss"] <= limit), key=lambda v: v["utility"])
            for v in means:
                v.update(admissible=v["logloss"] <= limit, selected=best is v)
        _csv(tag, "means" if panel == "all" else panel, "model", means)
        for m, rival in comparisons:
            for k, sign in {"logloss": 1, **SIGNS}.items():
                vals = [sign*(data[t, m][k]-data[t, rival][k]) for t in names]
                pred = k == "logloss"
                ci = interval(vals, 1-.025/3 if pred else 1-.05/9)
                effects.append(dict(panel=panel, metric=k, model=m, rival=rival, delta=mean(vals),
                                    low=ci["low"] if pred else None, high=ci["high"],
                                    passed=ci["high"] < (0 if pred else .03),
                                    wins=sum(d < -1e-12 for d in vals), losses=sum(d > 1e-12 for d in vals)))
    _csv(tag, "effects", "panel metric model rival", effects)


def check167():
    cfg = _protocol(167)
    require(set(cfg["methods"]) == set(FORK) and cfg["seeds"] == list(SEEDS), "167 design")
    past = {(r["task"], r["seed"], r["model"]): r for r in archive(161, 84)}
    records = {}
    for r in archive(163, 14):
        t, s = r["task"], r["seed"]
        for m in ("entropy", "stable"):
            records[t, s, m] = {**past[t, s, "grid"], **r["updated"][m], "model": m,
                                "cpu": r["cpu"]["training"]+r["cpu"][m]}
    for r in archive(164, 42):
        key = r["task"], r["seed"], r["model"]
        records[key] = {**past[key], **r}
    routes = []
    for r in archive(167, 84):
        t, s, m = key = r["task"], r["seed"], r["model"]
        ref = past[t, s, "grid"]
        require(key not in records and m in FORK and all(r[k] == ref[k] for k in
                ("design_hash", "data_hash", "split_hash", "groups_hash"))
                and r["attribution"]["group_error"] < 1e-8, ("167 profile", key))
        close(sum(r["weights"]), 1.)
        p = r["geometry"]["paths"]
        for j, (v, n) in enumerate(zip(p, r["rounds"], strict=True)):
            require(1 <= n == v["trees"] <= 96 and v["fields"] <= 5*n
                    and 0 <= v["uses_two"] <= min(v["mixed"], n) and v["mixed"] <= v["levels"] <= 4*n
                    and (not m.startswith("shared") or v["mixed"] == 0)
                    and 0 <= v["continued"] <= v["joint"] <= n
                    and (j in (1, 3, 5) and not m.endswith("axis") or v["joint"] == 0)
                    and (m.endswith("surface") or not any(v[k] for k in
                        ("three", "four", "sum", "difference", "product", "radius"))), ("167 tree", key))
        point = dict(task=t, seed=s, model=m)
        for k in p[0]:
            point[k] = sum(v[k]*w/v["trees"] for v, w in zip(p, r["weights"], strict=True))
            close(point[k], r["geometry"][k])
        routes.append(point)
        records[key] = r
    _csv(167, "routes", "task seed model", routes)
    models = (*FORK, "entropy", "stable", *LIBS)
    pairs = [("surface", m) for m in models if m != "surface"]+[
        ("grid", "shared_grid"), ("axis", "shared_axis"), ("shared_surface", "shared_axis"),
        ("shared_surface", "shared_grid")]
    paired(167, records, models, pairs)
    return records


def check168(records):
    cfg = _protocol(168)
    require(cfg["arms"] == {"amplitude": [0., .65], "consensus": [1., 0.], "both": [1., .65]}, "168 design")
    stats = []
    for r in archive(168, 14):
        t, s = r["task"], r["seed"]
        ref = records[t, s, "surface"]
        require(ref["attribution"]["raw_hash"] == r["original"], "168 reference")
        for m, (strength, threshold) in cfg["arms"].items():
            v = r["updated"][m]
            signal, variance = v["signal"], v["scatter"]
            scale = sqrt(mean(signal))
            require(abs(v["drift"]) < 1e-10 and v["rms"] >= 0 and len(signal) == ref["groups"]
                    and v["attribution"]["group_error"] < 1e-8, "168 correction")
            for a, b, x in zip(signal, variance, v["retention"], strict=True):
                denominator = a+strength*b
                val = a/denominator if denominator > 0 else 1.
                if scale > 1e-14 and threshold:
                    val *= min(1., sqrt(a)/(scale*threshold))
                close(val, x)
            stats.append(dict(task=t, seed=s, model=m, retained=mean(v["retention"]), drift=v["drift"],
                              rms=v["rms"], extra_cpu=r["cpu"][m]))
            records[t, s, m] = {**ref, **v, "model": m, "cpu": ref["cpu"]+r["cpu"][m]}
    _csv(168, "projections", "task seed model", stats)
    paired(168, records, ("surface", *cfg["arms"]), [(m, "surface") for m in cfg["arms"]])


def main():
    from research.horizon172.check import check172
    from research.anchor175.check import check173, check175
    from research.cat174.check import check174
    from research.ladder173.sensitivity import check as cross_check
    from research.transfer176.check import check176
    check165()
    inference(166)
    check168(check167())
    check169()
    inference(170)
    check171()
    check172()
    check173()
    check174()
    cross_check()
    check175()
    check176()
    actual = hashes()
    if sys.argv[1:] == ["--seal"]:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(actual, indent=2, sort_keys=True)+"\n")
    else:
        require(not sys.argv[1:], "Expected no arguments or --seal")
    require(actual == json.loads(MANIFEST.read_bytes()), "Changed sources or artifacts")
    print(f"165-176 journals, tables and {len(actual)} hashes verified.")


if __name__ == "__main__":
    main()
