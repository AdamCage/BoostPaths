"""Standard-library checks of 204 and 205 against frozen journals.

Raw snapshot equality, category membership in the original arrays and the
first-appearance order within each block require the separate full replay.
"""
from hashlib import sha256
from math import isfinite, sqrt
from statistics import median

from research.confirm143.check_bench import LIBS, _csv, _rank
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import RESULTS, archive, close, require, table
from research.ratio188.verify import validate
from research.subtree177.verify import contrast, pooled
from research.suite169.check import _hashes, _pair


# The source-based eligibility screen for 205 cannot be rerun without its data.
_PROTOCOLS = {
    204: "6ced41ab9952ef33c6e98620abd9bfb0170dd03449a9e5d784795d2500993bdf",
    205: "7b22fb2c772f780fad33d3f8a22ea52e87febf1cad83a321b0031e8d1cccb4da",
}


def _frozen(tag):
    body = (RESULTS / str(tag) / "protocol.json").read_bytes()
    require(sha256(body).hexdigest() == _PROTOCOLS[tag], (tag, "protocol"))
    return _protocol(tag)


def check204():
    cfg = _frozen(204)
    pilot, simulated, scale = _protocol(202), _protocol(199), _protocol(195)
    cases = simulated["order"]
    order = ["mobility", *pilot["order"], *cases]
    require(order == cfg["order"] and cfg["repeats"] == dict(batch=1, explain=2, single=8),
            "204 task list or repetition schedule")
    originals = {r["case"]: r for r in archive(199, 288)
                 if r["seed"] == simulated["seeds"][0] and r["model"] == "refine"}
    require(set(originals) == set(cases), "199 reference coverage")
    records = []
    for t, r in zip(order, archive(204, len(order)), strict=True):
        if t == "mobility":
            data = scale["data"]
            width = len(data["columns"])
            setup = (scale["seed"], scale["cap"], data["inner"] + data["valid"],
                     data["test"], width, width)
        elif t in pilot["order"]:
            data = pilot["data"][t]
            setup = (pilot["seeds"][0], 192, data["n_train"], data["n_test"],
                     data["features"], data["groups"])
        else:
            prev = originals[t]
            setup = (prev["seed"], simulated["cap"], 5120, 4096, 24, 24)
            require(r["raw"] == prev["pred"] and r["trees"] == sum(prev["rounds"])
                    and r["modified"] == sum(prev["aligned"]), (204, t, "199 predictions"))
            close(r["logloss"], prev["observed"])
        require(t == r["task"] and setup == tuple(r[k] for k in
                ("seed", "cap", "n_train", "n_test", "width", "groups")), (204, t, "design"))
        require(all(type(r[k]) is int for k in
                    ("trees", "extra", "modified", "direct_bytes", "snapshot_bytes", "buffers"))
                and 6 <= r["trees"] <= 6*r["cap"] and 0 <= r["modified"] <= 2*((r["cap"] + 3)//4)
                and 0 <= r["extra"] <= 5*r["modified"] and r["direct_bytes"] > 0
                and 0 < r["buffers"] < r["snapshot_bytes"], (204, t, "snapshot sizes"))
        _hashes(r, "raw pred_hash", (204, t))
        require(len(r["checks"]) == 8 and 0 <= r["error"] <= 1e-9
                and 0 <= r["logloss"] < float("inf") and 0 <= r["auc"] <= 1
                and 0 <= r["brier"] <= 1, (204, t, "predictions and reference games"))
        for digest in r["checks"]:
            _hashes({"game": digest}, "game", (204, t))

        cpu = r["cpu"]
        require(set(cpu) == {"fit_ns", "capture_ns", "spans"}
                and set(cpu["spans"]) == set(cfg["repeats"])
                and all(type(cpu[k]) is int and cpu[k] > 0 for k in ("fit_ns", "capture_ns")),
                (204, t, "timing protocol"))
        row = {k: v for k, v in r.items() if k not in ("raw", "checks", "cpu")}
        row.update(fit_s=cpu["fit_ns"] / 1e9, capture_ms=cpu["capture_ns"] / 1e6)
        for key, reps in cfg["repeats"].items():
            pair = cpu["spans"][key]
            require(len(pair) == 2 and all(len(times) == 5 for times in pair)
                    and all(isfinite(x) and x > 0 and x*reps == int(x*reps)
                            for times in pair for x in times), (204, t, key, "paired timings"))
            direct, fast = map(median, pair)
            row[key + "_ms"] = direct / 1e6
            row[key + "_fast_ms"] = fast / 1e6
            row[key + "_speedup"] = direct / fast
        records.append(row)
    _table(204, "tasks", "task", records)
    # The historical filename means.csv holds medians, including medians of speed ratios.
    summary = {k: median(r[k] for r in records) for k, v in records[0].items()
               if type(v) in (float, int)}
    _table(204, "means", "", [summary])
    print("204 verified 8 snapshots, 64 game digests, 120 timing pairs and task medians.")


_MODES = ("compact", "pilot", "separate")
_FIELDS = ("logloss", "auc", "brier", "cpu", "fraction90", "top3", "mask_win")
_DESIGN = ("task", "seed", "data_hash", "split_hash", "design_hash", "groups_hash",
           "training_hash", "n_train", "n_test", "n_inner", "n_valid", "n", "eligible",
           "features", "groups", "slack", "cutoff", "retained", "positives", "test_positives")


def _structure(row, key, width):
    structure = row["structure"]
    paths = structure["paths"]
    kinds = ("axis", "grid", "three", "four", "sum", "difference", "product", "radius")
    stats = {*kinds, "mixed", "uses_two", "levels", "fields", "continued", "joint", "trees"}
    # Maximum depths and internal node counts for the six ladder recipes.
    limits = ((3, 21), (4, 85), (2, 3), (2, 5), (3, 21), (4, 169))
    require(row["geometry"] is None and set(structure) == stats | {"paths"}, (key, "fields"))
    for j, (part, trees, (depth, count)) in enumerate(zip(paths, row["rounds"], limits, strict=True)):
        joint = sum(part[k] for k in kinds[1:])
        require(set(part) == stats and all(type(v) is int and v >= 0 for v in part.values())
                and part["trees"] == trees and part["fields"] <= min(5, width)*trees
                and part["uses_two"] == part["mixed"] == 0
                and part["levels"] <= depth*trees
                and part["levels"] <= part["axis"] + joint <= count*trees
                and part["continued"] <= part["joint"] <= min(trees, joint)
                and bool(joint) == bool(part["joint"]) and (not joint or j in (1, 3, 5)),
                (key, "nominal routing", j))
    for k in stats:
        close(structure[k], sum(w*p[k]/p["trees"] for w, p in zip(row["weights"], paths, strict=True)))


def _records(cfg, old):
    jobs = [(t, s, m) for t, s in old if t in cfg["data"] for m in _MODES]
    require(len(jobs) == 264, "205 paired grid")
    records, orders, membership = {}, {}, {}
    for key, row in zip(jobs, archive(205, len(jobs)), strict=True):
        t, s, m = key
        prev, defn = old[t, s], cfg["data"][t]
        validate(row, key)
        _hashes(row, "data_hash split_hash design_hash groups_hash training_hash curves_hash pred_hash", key)
        require(key not in records and all(row.get(k) == prev.get(k) and (k in row) == (k in prev)
                                           for k in _DESIGN), (key, "200 training and game"))
        require(row["n"] == 32 and row["eligible"] and row["n_inner"] + row["n_valid"] == row["n_train"]
                and row["n_valid"] < row["retained"] <= row["n_train"] and 0 <= row["shift"] < float("inf")
                and all(0 <= v < float("inf") for v in (row["cpu"], row["predict"], row["explain"]["seconds"]))
                and all(len(row[k]) == 6 for k in ("path_losses", "rounds", "evaluated"))
                and all(0 <= v < float("inf") for v in row["path_losses"])
                and all(0 <= w <= 1 for w in row["weights"]), (key, "trajectory"))
        close(sum(row["weights"]), 1.)
        close(row["cutoff"], .65*min(1., sqrt(1500/row["retained"])))
        for unit in ("groups", "columns"):
            oracle = row["attribution"]["oracle"][unit]
            require(oracle["changed"] == prev["attribution"]["oracle"][unit]["changed"],
                    (key, unit, "changed support"))
        parts = row["bodies"]
        # Perturbation can change first-appearance order, never block membership.
        require(row["groups"] <= len(parts) == defn["features"] < defn["original"] == row["features"]
                and all(1 <= len(p) <= 95 and all(type(j) is int for j in p) for p in parts)
                and [len(p) for p in parts if len(p) > 1] == defn["widths"]
                and sorted(j for p in parts for j in p) == list(range(row["features"]))
                and [min(p) for p in parts] == sorted(min(p) for p in parts), (key, "body partition"))
        fixed = [sorted(p) for p in parts]
        require(parts == orders.setdefault((t, s), parts) and fixed == membership.setdefault(t, fixed),
                (key, "inconsistent contraction"))
        _structure(row, key, len(parts))
        records[key] = row
    return records


def check205():
    cfg, prior = _frozen(205), _protocol(200)
    tasks = cfg["order"]
    rows = archive(200, 166)
    old = {(r["task"], r["seed"]): r for r in rows}
    require(len(old) == 166 and tuple(cfg["models"]) == _MODES
            and len(tasks) == len(cfg["data"]) == 44
            and tasks == list(dict.fromkeys(t for t, _ in old if t in cfg["data"])), "205 scope")
    # Seeds depend on the source panel of 200, not on the width strata of 205.
    panels = {t: p for p, members in prior["order"].items() for t in members}
    seeds = {"wide": (194011, 194014), "field": (182011, 182014), "small": (143011, 143014)}
    require(set(old) == {(t, s) for t in panels for s in seeds[panels[t]]}, "200 seed grid")
    for t in tasks:
        for s in seeds[panels[t]]:
            validate(old[t, s], (t, s, "aligned"))
    measured = _records(cfg, old)
    strata = {t: "large" if max(cfg["data"][t]["widths"]) >= 12 else "small" for t in tasks}
    require(sum(v == "large" for v in strata.values()) == 18, "205 width strata")
    points = {}
    controls = ("aligned", *LIBS)
    models = (*controls, *_MODES)
    for row in table(200, "tasks", 415):
        t, m = row["task"], row["model"]
        if t in strata and m in controls:
            require((t, m) not in points and row["panel"] == panels[t], (t, m, "200 control"))
            points[t, m] = dict(task=t, model=m, panel=strata[t], **{k: float(row[k]) for k in _FIELDS})
    require(len(points) == len(tasks)*len(controls), "205 control coverage")
    for t in tasks:
        for m in ("aligned", *_MODES):
            group = [old[t, s] if m == "aligned" else measured[t, s, m] for s in seeds[panels[t]]]
            a = _pair(*group)
            if m == "aligned":
                # The comparison uses the rounded published values from 200.
                for k in _FIELDS:
                    close(a[k], points[t, m][k])
            else:
                points[t, m] = dict(task=t, model=m, panel=strata[t], **{k: a[k] for k in _FIELDS})
    _rank(points, tasks, models)
    _csv(205, "tasks", "task model", list(points.values()))
    pairs = [("separate", "compact"), ("separate", "pilot"),
             *((m, "aligned") for m in _MODES), *(("separate", m) for m in LIBS)]
    means, effects = [], []
    for group in ("all", "large", "small"):
        subset = [t for t in tasks if group == "all" or strata[t] == group]
        means.extend(pooled([points[t, m] for t in subset], panel=group, model=m) for m in models)
        effects.extend(contrast(points, subset, pairs, group))
    _csv(205, "means", "panel model", means)
    _csv(205, "effects", "panel model rival metric", effects)
    print("205 verified 264 nominal fits paired with 200, 308 task scores and 96 contrasts.")
