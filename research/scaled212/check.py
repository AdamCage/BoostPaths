"""Audit 212 from its journal with Python -BS.

Validation logits are stored as digests. This checks pairing and necessary
loss inequalities. Reconstructing the logits or refitting needs full replay.
"""
from itertools import product
from math import fsum, log, sqrt
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _csv, _rank, _sha
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, close, require, table
from research.ratio188.verify import validate
from research.subtree177.verify import contrast, pooled
from research.suite169.check import _hashes, _pair


PROFILES = ("aligned", "weights", "scaled", "joint", "extra", "combined")
MODELS = (*PROFILES, *LIBS)
PAIRS = (("scaled", "aligned"), ("joint", "weights"), ("extra", "scaled"),
         ("combined", "joint"), ("weights", "aligned"), ("joint", "scaled"),
         ("combined", "extra"), ("joint", "aligned"), ("extra", "aligned"),
         ("combined", "aligned"), *product(PROFILES[1:], LIBS))
SEEDS = {"wide": (194011, 194014), "field": (182011, 182014), "small": (143011, 143014)}
FIELDS = ("logloss", "auc", "brier", "cpu", "fraction90", "top3", "mask_win")
DESIGN = ("task", "seed", "data_hash", "split_hash", "design_hash", "groups_hash",
          "training_hash", "n_train", "n_test", "n_inner", "n_valid", "n", "eligible",
          "features", "groups", "slack", "cutoff", "retained", "positives", "test_positives",
          "outer", "native_hash", "rows_hash", "part", "categorical")
PATH = ("rounds", "evaluated", "aligned", "path_losses", "gates")


def _registry():
    require(_sha(212) == "6e521d87e90c6e654fbba1ec1d484714944103700ae8ef407e0830c2876565af",
            "212 frozen protocol")
    cfg, old, pilot = _protocol(212), _protocol(200), _protocol(211)
    panels = dict(**_protocol(192)["order"], wide=_protocol(194)["order"])
    require(panels == old["order"] == cfg["order"] and
            {k: len(v) for k, v in panels.items()} == {"field": 25, "small": 34, "wide": 24}
            and len(set().union(*panels.values())) == 83, "212 sources")
    require(tuple(old["models"]) == ("aligned", "shared", *LIBS)
            and tuple(cfg["models"]) == PROFILES and tuple(cfg["libraries"]) == LIBS
            and tuple(map(tuple, cfg["pairs"])) == PAIRS and set(cfg["paths"]) == set(PROFILES),
            "212 models and comparisons")
    for j, m in enumerate(PROFILES):
        recipes = []
        for i in range(6):
            full = i == 4 and j >= 4
            recipes.append(dict(slot=1 if full else i, scale=full or (j >= 2 and i in (1, 5)),
                                draws=1. if full else .5, bins=96, power=.5, nested=True,
                                penalty=None, prior=None, rate=None))
        require(cfg["paths"][m] == dict(strength=4. if j % 2 else None, recipes=recipes),
                (m, "212 recipes"))
        require(pilot["models"]["control" if j < 2 else "scale"] == recipes[1],
                (m, "211 trajectory"))
    return panels, pilot


def _losses(r, key):
    pi, w, n = r["initial"], r["weights"], r["n_valid"]
    prior, fitted = r["joint_prior"], r["joint_loss"]
    for weights, score in ((pi, prior), (w, fitted)):
        require(len(weights) == 6 and all(0 <= v <= 1 for v in weights), (key, "simplex"))
        close(fsum(weights), 1.)
        bound = fsum(a*b for a, b in zip(weights, r["path_losses"], strict=True))
        require(0 <= score <= bound + 1e-10, (key, "convexity of validation loss"))
    if key[2] in PROFILES[::2]:
        require(w == pi and fitted == prior, (key, "entropy-only profile"))
        return

    # Compare against the feasible initial weights, both with and without KL.
    mass = fsum(pi)
    base = [.95*a/mass + .05/6 for a in pi]

    def kl(weights):
        return fsum(a*(log(a)-log(b)) for a, b in zip(weights, base) if a)

    penalty = kl(w)
    require(fitted <= prior + 4*log(1/.95)/n + 1e-10
            and fitted + 4*penalty/n <= prior + 4*kl(pi)/n + 1e-10,
            (key, "joint validation objective"))
    # KKT gives the loss gradient in each direction e_i-w. Its tangent
    # must lie below the observed single-path loss at that vertex.
    for i, (a, b, loss) in enumerate(zip(w, base, r["path_losses"], strict=True)):
        if a >= sys.float_info.min:
            tangent = fitted + 4*(penalty - log(a/b))/n
            require(tangent <= loss + 1e-10, (key, i, "validation tangent"))


def _record(key, r, ref):
    validate(dict(r, weights=r["initial"]), key)
    _hashes(r, "data_hash split_hash design_hash groups_hash training_hash curves_hash pred_hash margins", key)
    require(all(r.get(k) == ref.get(k) and (k in r) == (k in ref) for k in DESIGN)
            and all(r["attribution"]["oracle"][k]["changed"] == ref["attribution"]["oracle"][k]["changed"]
                    for k in ("groups", "columns")), (key, "unpaired design"))
    require(r["eligible"] and r["n"] == 32 and 4 <= r["groups"] <= r["features"]
            and r["n_inner"] + r["n_valid"] == r["n_train"]
            and 0 < r["n_valid"] < r["retained"] <= r["n_train"] and r["geometry"] is None
            and all(0 <= v < float("inf") for v in (r["shift"], r["cpu"], r["predict"],
                                                    r["explain"]["seconds"], *r["path_losses"])),
            (key, "sizes or timings"))
    close(r["cutoff"], .65*min(1., sqrt(1500/r["retained"])))
    slots = (1, 4, 5) if key[2] in ("extra", "combined") else (1, 5)
    require(all(len(r[k]) == 6 for k in PATH) and
            all(type(n) is type(k) is type(c) is int and k >= 51 and
                0 <= c <= ((n+3)//4 if i in slots else 0)
                for i, (n, k, c) in enumerate(zip(r["rounds"], r["evaluated"], r["aligned"]))),
            (key, "path lengths and alignment counts"))
    _losses(r, key)


def _job(v, ref):
    task, seed = job = ref["task"], ref["seed"]
    validate(ref, (*job, "aligned"))
    require((v["task"], v["seed"]) == job and set(v["records"]) == set(v["cpu"]) == set(PROFILES),
            (job, "212 job grid"))
    rows = {}
    for m in PROFILES:
        clocks = v["cpu"][m]
        require(set(clocks) == {"cpu", "explain", "predict"} and set(clocks["explain"]) == {"seconds"},
                (job, m, "timing fields"))
        r = rows[m] = dict(**v["records"][m], **clocks)
        _record((task, seed, m), r, ref)
    a = rows["aligned"]
    require(all(a[k] == ref[k] for k in (*PATH, "weights", "pred_hash", "curves_hash", "drift",
                                          "shift", "logloss", "auc", "brier", "attribution")),
            (job, "200 baseline"))
    for left, right in zip(PROFILES[::2], PROFILES[1::2]):
        require(all(rows[left][k] == rows[right][k]
                    for k in (*PATH, "initial", "margins", "curves_hash", "joint_prior")),
                (job, left, right, "matched validation paths"))
    for left, right, changed in (("aligned", "scaled", (1, 5)), ("scaled", "extra", (4,))):
        require(all(rows[left][k][i] == rows[right][k][i] for k in PATH
                    for i in range(6) if i not in changed), (job, left, right, "fixed paths"))
    return rows


def _points(panels, pilot):
    panel = {t: p for p, tasks in panels.items() for t in tasks}
    old, jobs = {}, {}
    for ref, row in zip(archive(200, 166), archive(212, 166), strict=True):
        job = ref["task"], ref["seed"]
        require(job not in jobs, (job, "duplicate"))
        old[job], jobs[job] = ref, _job(row, ref)
    require(set(jobs) == {(t, s) for t, p in panel.items() for s in SEEDS[p]} and
            list(dict.fromkeys(t for t, _ in jobs)) == pilot["order"], "212 seeds and order")

    # The split at half of the two fits' total weight uses only the 200 journal.
    limits = {}
    for t, p in panel.items():
        a, b = [old[t, s] for s in SEEDS[p]]
        require(all(a[k] == b[k] for k in ("design_hash", "data_hash", "groups_hash")),
                (t, "different evaluation samples"))
        mass = sum(w for r in (a, b) for w, n in zip(r["weights"], r["evaluated"]) if n == 768)
        limits[t] = "cap" if mass > 1. else "rest"
    require(limits == pilot["panel"] and list(limits.values()).count("cap") == 18, "211 strata")

    # The pilot ran path 1 with the first seed, both with and without scales.
    seen = set()
    for r in archive(211, 664):
        if r["model"] in ("control", "scale"):
            t, s = key = r["task"], r["seed"]
            m = "aligned" if r["model"] == "control" else "scaled"
            path = jobs[key][m]
            active, total = path["gates"][1][:2]
            require((t, m) not in seen and s == SEEDS[panel[t]][0]
                    and all(path[k][1] == r[k] for k in ("rounds", "evaluated", "aligned"))
                    and path["path_losses"][1] == r["valid"] and r["active"] == active
                    and r["gate"] == total/max(1., active), (key, m, "211 pilot"))
            seen.add((t, m))
    require(len(seen) == 166, "211 incomplete path controls")

    points = {}
    for v in table(200, "tasks", 415):
        t, m = v["task"], v["model"]
        if m in LIBS:
            require(v["panel"] == panel[t] and (t, m) not in points, (t, m, "200 control"))
            points[t, m] = dict(task=t, model=m, panel=panel[t], limit=limits[t],
                                **{k: float(v[k]) for k in FIELDS})
    require(set(points) == set(product(panel, LIBS)), "200 control coverage")
    for t, p in panel.items():
        for m in PROFILES:
            pair = _pair(*(jobs[t, s][m] for s in SEEDS[p]))
            points[t, m] = dict(task=t, model=m, panel=p, limit=limits[t],
                                **{k: pair[k] for k in FIELDS})
    _rank(points, panel, MODELS)
    return points, limits


def check212():
    panels, pilot = _registry()
    points, limits = _points(panels, pilot)
    _csv(212, "tasks", "task model", list(points.values()))
    groups = dict(**panels, all=list(limits))
    for label in ("cap", "rest"):
        groups[label] = [t for t, k in limits.items() if k == label]
    means, effects = [], []
    for p, tasks in groups.items():
        for m in MODELS:
            rows = [{k: v for k, v in points[t, m].items() if k != "limit"} for t in tasks]
            means.append(pooled(rows, panel=p, model=m))
        effects.extend(contrast(points, tasks, PAIRS, p))
    _csv(212, "means", "panel model", means)
    _csv(212, "effects", "panel model metric rival", effects)
    print("212 verified 166 jobs, 996 profiles, 747 points, 54 means and 600 contrasts.")


if __name__ == "__main__":
    check212()
