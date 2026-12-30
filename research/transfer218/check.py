"""Audit 218 and its 203 reference journal, using the Python standard library.

The records fingerprint the permuted samples, validation trajectories and
explanation game. Exact reconstruction of vectors from these hashes, or
optimizing the joint weights again, requires the full training replay.
"""
from itertools import product
from math import ceil, fsum, isfinite, sqrt
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, SIGNS, _csv, _rank, _sha
from research.confirm143.check_scale import _protocol
from research.cpu202 import check as old
from research.joint115.verify import archive, close, require, table
from research.ratio188.verify import validate
from research.scaled212 import check as prior
from research.seal201.extra import _structure
from research.subtree177.verify import contrast, pooled
from research.suite169.check import _hashes, _pair


OWN = ("aligned", "scaled", "joint", "projected", "double")
MODELS = (*OWN, *LIBS)
PAIRS = tuple((m, rival) for m in OWN[1:] for rival in ("aligned", "scaled", *LIBS) if rival != m)
SHARED = {"projected": (1,), "double": (1, 5)}
FIELDS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win", "cpu")


def _registered():
    require(_sha(218) == "f5a6c0474412a4c962a87f9c36443ddd2f8c49f803fbb7408637e8937053c971",
            "218 frozen protocol")
    cfg = _protocol(218)
    panels, _ = prior._registry()
    # Independently audit both 203 library selections, including the CPU
    # ledger, group and column games, permutation metrics and signed triples.
    origin, _, _ = old.audit(203)
    tasks = cfg["order"]
    require(tasks == origin["order"] and len(tasks) == len(set(tasks)) == 25
            and set(tasks).isdisjoint(set().union(*panels.values()))
            and cfg["cap"] == origin["cap"] == 768 and cfg["seeds"] == origin["seeds"]
            and tuple(cfg["seeds"]) == old.SEEDS and tuple(cfg["models"]) == OWN
            and tuple(map(tuple, cfg["comparisons"])) == PAIRS, "218 task or comparison grid")
    groups = origin["panels"]
    require({k: len(v) for k, v in groups.items()} ==
            {"all": 25, "catalog": 9, "markets": 8, "measure": 8}
            and len({v["data_hash"] for v in origin["data"].values()}) == 25,
            "203 source panels")
    refs = {}
    for key, block in zip(product(tasks, old.SEEDS), archive(203, 50), strict=True):
        t, s = key
        require((block["task"], block["seed"]) == key, (key, "203 job order"))
        ref = refs[key] = block["records"]["aligned"]
        require(all(ref[k] == v for k, v in origin["data"][t].items())
                and all(ref[k] == v for k, v in origin["train"][t][str(s)].items()),
                (key, "203 data, split or game"))
    return tasks, refs


def _fit(r, key, ref):
    t, s, m = key
    require(set(r) == set(ref) | {"initial", "common", "cpu", "predict", "explain"},
            (key, "218 schema"))
    if m == "aligned":
        # All original record fields, including exact and permutation games.
        for k, v in ref.items():
            require(r[k] == v, (key, "218 does not reproduce 203", k))
    validate(dict(r, weights=r["initial"]), key)
    _hashes(r, "data_hash split_hash design_hash groups_hash training_hash curves_hash pred_hash", key)
    require(all(r[k] == ref[k] for k in prior.DESIGN if k in ref)
            and all(r["attribution"]["oracle"][unit]["changed"] ==
                    ref["attribution"]["oracle"][unit]["changed"] for unit in ("groups", "columns")),
            ((t, s, m), "218 unpaired inputs or reference objects"))
    require(r["eligible"] and r["n"] == 32 and 5 <= r["groups"] <= r["features"]
            and r["n_inner"] + r["n_valid"] == r["n_train"]
            and 0 < r["n_valid"] < r["retained"] <= r["n_train"]
            and all(0 <= v < float("inf") for v in (r["shift"], r["cpu"], r["predict"],
                                                    r["explain"]["seconds"], *r["path_losses"])),
            (key, "218 sample or time bounds"))
    close(r["cutoff"], .65*min(1., sqrt(1500/r["retained"])))
    for weights in (r["initial"], r["weights"]):
        require(len(weights) == 6 and all(0 <= v <= 1 for v in weights), (key, "218 weights"))
        close(fsum(weights), 1.)
    require(m == "joint" or r["initial"] == r["weights"], (key, "218 entropy rule"))
    require(all(len(r[k]) == 6 for k in (*prior.PATH, "common")), (key, "218 path count"))
    _structure(r, key, r["features"])
    for i, (n, end, c, probs, path) in enumerate(zip(r["rounds"], r["evaluated"], r["aligned"],
                                                   r["common"], r["structure"]["paths"], strict=True)):
        require(type(n) is type(end) is type(c) is int and end >= 51 and
                0 <= c <= ((n+3)//4 if i in (1, 5) else 0), (key, i, "218 trajectory"))
        require(len(probs) == 4 and all(isfinite(x) and 0 <= x <= 1+1e-10 for x in probs)
                and (i in SHARED.get(m, ()) or not any(probs)), (key, i, "218 common effects"))
        # Deeper levels can occur only in a subset of the trees reaching
        # each earlier level, even when common/local assignments are free.
        needed = [ceil(n*max(probs[j:])-1e-9) for j in range(4)]
        needed[0] = max(needed[0], path["joint"])
        require(sum(needed) <= path["levels"], (key, i, "218 impossible common probabilities"))


def _aligned(block, job):
    """Match every path record shared by two or more profiles."""
    for left, right, same in (("aligned", "scaled", (0, 2, 3, 4)),
                              ("scaled", "joint", range(6)),
                              ("scaled", "projected", (0, 2, 3, 4, 5)),
                              ("projected", "double", (0, 1, 2, 3, 4))):
        x, y = block[left], block[right]
        for j in same:
            require(all(x[k][j] == y[k][j] for k in (*prior.PATH, "common"))
                    and x["structure"]["paths"][j] == y["structure"]["paths"][j],
                    (job, left, right, j, "218 unchanged path"))
    require(all(block["scaled"][k] == block["joint"][k] for k in ("curves_hash", "initial")),
            (job, "218 joint and scaled path bank"))


def _rebuild():
    tasks, refs = _registered()
    records = {}
    for key, r in zip(product(tasks, old.SEEDS, OWN), archive(218, 250), strict=True):
        t, s, m = key
        _fit(r, key, refs[t, s])
        records.setdefault((t, s), {})[m] = r
    for job, block in records.items():
        _aligned(block, job)
    ours = {}
    for t, m in product(tasks, OWN):
        p = _pair(*(records[t, s][m] for s in old.SEEDS))
        ours[t, m] = dict(task=t, model=m, **{k: p[k] for k in FIELDS})

    # Library controls in 218 were read at published CSV precision. The
    # 203 audit above has matched those cells against their raw journals.
    controls = {(r["phase"], r["task"], r["model"]): r for r in table(203, "tasks", 200)}
    phases, points, means, effects = {}, [], [], []
    for phase in old.PHASES:
        values = {k: dict(v) for k, v in ours.items()}
        for t in tasks:
            for k in FIELDS:
                if k != "cpu":
                    close(values[t, "aligned"][k], controls[phase, t, "aligned"][k])
            for m in LIBS:
                row = controls[phase, t, m]
                values[t, m] = dict(task=t, model=m, **{k: float(row[k]) for k in FIELDS})
        _rank(values, tasks, MODELS)
        phases[phase] = values
        points.extend(dict(r, phase=phase) for r in values.values())
        means.extend(pooled([values[t, m] for t in tasks], model=m, phase=phase) for m in MODELS)
        effects.extend(contrast(values, tasks, PAIRS, phase))
    _csv(218, "tasks", "phase task model", points)
    _csv(218, "means", "phase model", means)
    _csv(218, "effects", "panel model metric rival", effects)
    return tasks, phases


def combined():
    """Exploratory equal-task summaries of 83+25 sources, six library settings.

    No files are created. Report raw means separately, and orient the three
    explanation differences so a positive value always means deterioration.
    The original library and estimator clocks were collected in separate runs.
    """
    tasks, phases = _rebuild()
    previous, limits = prior._points(*prior._registry())
    _csv(212, "tasks", "task model", list(previous.values()))
    order = [*limits, *tasks]
    require(len(order) == len(set(order)) == 108, "combined source identifiers")
    scores = {**previous, **phases["fixed"]}
    out = []
    for m, rival in product(("scaled", "joint"), ("aligned", *LIBS)):
        x, y = ({k: mean(scores[t, name][k] for t in order) for k in FIELDS}
                for name in (m, rival))
        diffs = [scores[t, m]["logloss"] - scores[t, rival]["logloss"] for t in order]
        wins, losses = sum(v < -1e-12 for v in diffs), sum(v > 1e-12 for v in diffs)
        harm = {k: direction*(x[k]-y[k]) for k, direction in SIGNS.items()}
        out.append(dict(model=m, rival=rival, n=len(order), logloss=x["logloss"],
                        other_logloss=y["logloss"], delta=mean(diffs), wins=wins,
                        ties=len(order)-wins-losses, losses=losses,
                        means=x, other_means=y, harm=harm))
    return out


def check218():
    _rebuild()
    print("218 verified 50 exact 203 controls, 250 fits, 400 points, 16 means and 152 contrasts.")


if __name__ == "__main__":
    check218()
