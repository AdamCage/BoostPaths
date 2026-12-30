"""Independent, standard-library audit of the single-trajectory pilot in 211."""
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.confirm143.check_bench import _csv
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, require
from research.suite169.check import _hashes


BASE = dict(slot=1, power=.5, scale=False, nested=True, bins=96, prior=None, rate=None,
            draws=.5, penalty=None)
CHANGES = dict(control={}, power={"power": 1.}, scale={"scale": True},
               both={"power": 1., "scale": True}, independent={"nested": False},
               fine={"bins": 240}, open={"prior": .95}, full={"draws": 1.})
SEEDS = {"wide": 194011, "field": 182011, "small": 143011}
VALUES = ("logloss", "auc", "cpu", "valid", "rounds", "evaluated", "gate", "active", "aligned", "slope")
HASHES = "curve pred inputs"


def _registered():
    cfg, old = _protocol(211), _protocol(200)
    require(set(cfg["files"]) == {"research/nominal205/run.py", "research/pilot211/run.py",
            "research/pilot211/plan.md", "results/209/manifest.json", "results/200/runs.jsonl",
            "src/boostpaths/scale_paths/kernel.py", "src/boostpaths/scale_paths/trajectory.py"}
            and cfg["models"] == {m: BASE | changes for m, changes in CHANGES.items()},
            "211 registered files and ablations")
    seeds = {task: SEEDS[p] for p, tasks in old["order"].items() for task in tasks}
    refs = {}
    for r in archive(200, 166):
        task = r["task"]
        require(r["model"] == "aligned" and task in seeds and len(r["weights"]) == 6
                and all(0 <= w <= 1 for w in r["weights"]) and abs(sum(r["weights"])-1) < 1e-12
                and len(r["evaluated"]) == 6 and all(51 <= v <= 768 for v in r["evaluated"]),
                (task, "200 control"))
        refs.setdefault(task, []).append(r)
    require(len(seeds) == 83 and refs.keys() == seeds.keys() and list(refs) == cfg["order"],
            "211 prior task coverage and order")
    panel = {}
    for task, pair in refs.items():
        s = seeds[task]
        require([r["seed"] for r in pair] == [s, s+3]
                and pair[0]["data_hash"] == pair[1]["data_hash"], (task, "200 pair"))
        mass = mean(sum(w for w, length in zip(r["weights"], r["evaluated"], strict=True)
                        if length == 768) for r in pair)
        panel[task] = "cap" if mass > .5 else "rest"
    require(panel == cfg["panel"] and list(panel.values()).count("cap") == 18, "211 cap assignment")
    return panel, {t: v[0] for t, v in refs.items()}


def _fit(r, key, ref):
    require(set(r) == set(VALUES) | set(HASHES.split()) | {"task", "seed", "model"}
            and (r["task"], r["seed"], r["model"]) == key, (key, "211 job or schema"))
    _hashes(r, HASHES, key)
    n, end, changed = r["rounds"], r["evaluated"], r["aligned"]
    require(all(type(r[k]) in (float, int) and isfinite(r[k]) for k in VALUES)
            and all(r[k] >= 0 for k in ("cpu", "valid", "logloss"))
            and 0 <= r["auc"] <= 1 and 0 <= r["gate"] <= 1
            and type(n) is type(end) is type(changed) is int
            and 1 <= n <= end <= 768 and end >= 51 and 0 <= changed <= (n+3)//4,
            (key, "211 trajectory bounds"))
    # Path 1 has at most 1 + 4 + 16 + 64 active parents per update.
    # An early stop requires 50 iterations since the last strict minimum.
    require(0 <= r["active"] <= 85*n and r["active"] == int(r["active"])
            and (r["active"] or not r["gate"]) and (end == 768 or r["slope"] >= 0),
            (key, "211 node counts or early stop"))
    if r["model"] == "control":
        count, total, _, _ = ref["gates"][1]
        require((r["valid"], n, end, changed, r["active"], r["gate"]) ==
                (ref["path_losses"][1], ref["rounds"][1], ref["evaluated"][1],
                 ref["aligned"][1], count, total/max(1., count)), (key, "211 did not reproduce path 1"))


def _points(panel, refs, journal):
    jobs = ((t, refs[t]["seed"], m) for t in refs for m in CHANGES)
    out, inputs, preds, curves = {}, set(), {}, {}
    for key, r in zip(jobs, journal, strict=True):
        task, _, m = key
        _fit(r, key, refs[task])
        if m == "control":
            require(r["inputs"] not in inputs, (key, "211 repeated source"))
            inputs.add(r["inputs"])
            control = r
        require(r["inputs"] == control["inputs"], (key, "211 unmatched ablation inputs"))
        for index, digest, fields in ((preds, "pred", ("auc", "logloss")),
                                      (curves, "curve", ("valid", "evaluated", "rounds", "slope"))):
            values = tuple(r[k] for k in fields)
            require(index.setdefault((task, r[digest]), values) == values,
                    (key, "211 inconsistent matching hashes"))
        delta = r["logloss"] - control["logloss"]
        out[task, m] = dict(r, panel=panel[task], delta=delta, gain=r["auc"]-control["auc"],
                            win=int(delta < -1e-12), loss=int(delta > 1e-12))
    require(len(out) == 664 and len(inputs) == 83, "211 source or fit count")
    return out


def check211():
    panel, refs = _registered()
    points = _points(panel, refs, archive(211, 664))
    _csv(211, "tasks", "task model", list(points.values()))
    means = []
    for p in ("cap", "rest", "all"):
        tasks = [t for t in panel if p == "all" or panel[t] == p]
        for m in CHANGES:
            metrics = {k: mean(points[t, m][k] for t in tasks)
                       for k in (*VALUES, "delta", "gain", "win", "loss")}
            means.append(dict(panel=p, model=m, **metrics))
    _csv(211, "means", "panel model", means)
    print("211 verified 664 trajectories, 83 matched path-1 controls, 18/65 groups and 24 means.")


if __name__ == "__main__":
    check211()
