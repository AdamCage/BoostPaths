"""105. Retrospective comparisons from aggregate tables, without data or training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t, trim_mean


ROOT = Path("results")
OUT = ROOT / "105"
LIBS = ("catboost", "lightgbm", "xgboost")
COMPACT = "compact_six"
NATIVE = "catboost_native"
THRESHOLD = 2000
ALL_ROWS = 52
SIGN_ROWS = 40
PANEL = {"090": 30, "100": 26, "102": 6}
POOLS = {"panel090": ("090",), "panel100": ("100",), "panel102": ("102",),
         "pool56": ("090", "100"), "pool62": ("090", "100", "102")}


def sources():
    """Verify inputs and shared implementation. Read no run logs or original features."""
    tables, protocols, manifests, files = {}, {}, {}, {}
    for panel in ("088", *PANEL):
        folder = ROOT / panel
        manifest = json.loads((folder / "checksums.json").read_bytes())
        manifests[panel] = manifest
        for name in ("tasks.csv", "protocol.json"):
            path = folder / name
            checksum = sha256(path.read_bytes()).hexdigest()
            if checksum != manifest[name]:
                raise ValueError(f"Different table or protocol for {path}")
            files[path.as_posix()] = checksum
        protocols[panel] = json.loads((folder / "protocol.json").read_bytes())
        tables[panel] = pd.read_csv(folder / "tasks.csv")

    p88, p90, p100, p102 = (protocols[s] for s in ("088", "090", "100", "102"))
    if (p90["prior"] != manifests["088"]["protocol.json"]
            or p90["archive"] != manifests["088"]["runs.jsonl.gz"]
            or p102["setup"]["protocol100"] != manifests["100"]["protocol.json"]
            or p88["tasks"] != p90["tasks"] or p88["seeds"] != p90["seeds"]
            or p90["seeds"] != [88011, 88012, 88013] or p100["seeds"] != [100011, 100012, 100013]
            or p102["setup"]["seed"] != 102011 or p102["setup"]["methods"] != p100["methods"]
            or p88["environment"] != p100["environment"]
            or p100["size"] != THRESHOLD or p88["size"] != THRESHOLD):
        raise ValueError("Incompatible panel protocols")
    shared = p88["files"] | p90["sources"]
    required = ("research/hybrid071/baselines.py", "research/search083/run.py",
                "research/sparse072/controls.py", "research/validation078/bench.py",
                "research/time073/budget.py", "src/boostpaths/compact.py",
                "src/boostpaths/compact_kernel.py", "src/boostpaths/pathcontrast.py")
    if any(k not in shared or k not in p100["files"] for k in required):
        raise ValueError("Missing implementation source")
    for name in shared.keys() & p100["files"].keys():
        if shared[name] != p100["files"][name]:
            raise ValueError(f"Changed shared implementation {name}")
    for name, expected in (shared | p100["files"] | p102["setup"]["files"]).items():
        actual = sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if expected != actual:
            raise ValueError(f"Changed source {name}")
        files[name] = actual
    from boostpaths.compact_six import CompactBoostSix

    model = CompactBoostSix()
    if (model.get_params() != p100["defaults"][COMPACT]
            or model.n_estimators != 768 or model.patience != 50
            or p90["compact"] != [model._path(i, 768).get_params() for i in range(6)]):
        raise ValueError("Different six-path settings")
    for f in ("research/pool105/run.py", "research/pool105/plan.md"):
        files[f] = sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return tables, protocols, pd.DataFrame(sorted(files.items()), columns=["input", "sha256"])


def indexed(frame, tasks, models):
    part = frame.loc[frame.model.isin(models)].set_index(["task", "model"])
    target = pd.MultiIndex.from_product([tasks, models], names=["task", "model"])
    if not part.index.is_unique or len(part) != len(target) or not part.index.isin(target).all():
        raise ValueError("Missing or unexpected task/model")
    return part.loc[target]


def sizes(frame):
    if (not np.isfinite(frame.n_train).all() or (frame.n_train <= 0).any()
            or not (frame.groupby(level="task").n_train.nunique() == 1).all()
            or ("splits" in frame and not (frame.splits == 3).all())):
        raise ValueError("Inconsistent training sizes or split counts")
    return frame.groupby(level="task").n_train.first()


def collect(tables, protocols):
    """Use only the six-path losses and take the 090 training sizes from 088."""
    output = []
    seen = set()
    for name, n in PANEL.items():
        p = protocols[name]
        tasks = p["setup"]["tasks"] if name == "102" else p["tasks"]
        if n != len(tasks) or n != len(set(tasks)) or seen.intersection(tasks):
            raise ValueError("Incorrect task count or duplicate task")
        seen.update(tasks)
        key = "compact" if name == "090" else COMPACT
        methods = (key, *LIBS)
        group = indexed(tables[name], tasks, methods)
        if name == "090":
            prior = tables["088"]
            frame = indexed(prior.loc[prior.stage == "first"], tasks, methods)
            train = sizes(frame)
            loss = group.six
        else:
            train = sizes(group)
            loss = group.logloss
        if not np.isfinite(loss).all() or (loss < 0).any():
            raise ValueError("Invalid six-path Log Loss")
        part = loss.unstack("model").rename(columns={key: COMPACT}).loc[:, [COMPACT, *LIBS]]
        if name == "100":
            cats = p["categorical_tasks"]
            if len(set(cats)) != 23 or len(cats) != 23 or not set(cats) <= set(tasks):
                raise ValueError("Native registry mismatch")
            native = indexed(tables[name], cats, [NATIVE])
            if (not sizes(native).equals(train.loc[sorted(cats)])
                    or not np.isfinite(native.logloss).all() or (native.logloss < 0).any()
                    or set(group[group.categorical > 0].index.get_level_values(0)) != set(cats)):
                raise ValueError("Native sample mismatch")
            part[NATIVE] = native.logloss.droplevel("model")
        if name == "102":
            if (set(p["data"]) != set(tasks) or any(
                    train[k] != p["data"][k]["n_train"] or p["data"][k]["n_inner"] <= 16384
                    for k in tasks)):
                raise ValueError("Incorrect large-panel sizes")
        part.insert(0, "group", np.where(train.loc[part.index] <= THRESHOLD, "small", "large"))
        part.insert(0, "n_train", train)
        part.insert(0, "splits", 1 if name == "102" else 3)
        part.insert(0, "panel", name)
        output.append(part)
    tasks = pd.concat(output, verify_integrity=True).rename_axis("task")
    for model in (*LIBS, NATIVE):
        tasks["delta_"+model] = tasks[COMPACT]-tasks[model]
    return tasks


def inference(delta, error, df, comparisons):
    level = 1 - .05/comparisons
    if error > 0:
        p = 2*t.sf(abs(delta)/error, df)
    else:
        p = float(delta == 0.)
    width = t.ppf((1+level)/2, df)*error
    global_width = t.ppf(1-.025/ALL_ROWS, df)*error
    return dict(level=level, low=delta-width, high=delta+width, t_p=p,
                t_bonf=min(1., p*comparisons), low52=delta-global_width,
                high52=delta+global_width, t_bonf52=min(1., p*ALL_ROWS))


def leave_one_out(values):
    return (values.sum()-values)/(len(values)-1)


def effect(data, rival, total):
    d = data["delta_"+rival]
    if len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("Invalid paired sample")
    delta = d.mean()
    wins, losses = int((d < -1e-12).sum()), int((d > 1e-12).sum())
    sign = binomtest(wins, wins+losses, p=.5).pvalue if wins+losses else 1.
    loo = leave_one_out(d)
    share = len(d)/total
    reference = data[rival].mean()
    return dict(reference=rival, tasks=len(d), share=share, compact=data[COMPACT].mean(),
                rival=reference, delta=delta, contribution=share*delta,
                reduction=-delta/reference if reference > 0 else np.nan,
                median=d.median(), trimmed20=trim_mean(d, .2), wins=wins, losses=losses,
                ties=len(d)-wins-losses, harm_01=(d > .01).sum(), sign_p=sign,
                sign_bonf40=min(1., sign*SIGN_ROWS), loo_low=loo.min(), loo_high=loo.max(),
                worst=d.idxmax(), worst_delta=d.max(), best=d.idxmin(), best_delta=d.min(),
                **inference(delta, d.sem(), len(d)-1, 1 if rival == NATIVE else 3))


def contrast(small, large, rival):
    a, b = (s["delta_"+rival] for s in (small, large))
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Need two nondegenerate strata")
    va, vb = a.var()/len(a), b.var()/len(b)
    df = ((va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
          if va+vb else len(a)+len(b)-2)
    delta = a.mean()-b.mean()
    loo = pd.concat([leave_one_out(a)-b.mean(), a.mean()-leave_one_out(b)])
    return dict(reference=rival, n_small=len(a), n_large=len(b), small=a.mean(), large=b.mean(),
                delta=delta, df=df, loo_low=loo.min(), loo_high=loo.max(),
                **inference(delta, np.sqrt(va+vb), df, 3))


def summarize(tasks):
    effects, contrasts = [], []
    for label, panels in POOLS.items():
        sample = tasks[tasks.panel.isin(panels)]
        if len(sample) != sum(PANEL[p] for p in panels):
            raise ValueError("Incomplete panel")
        groups = dict(all=sample)
        if label != "panel102":
            groups.update(small=sample[sample.group == "small"], large=sample[sample.group == "large"])
            if len(groups["small"])+len(groups["large"]) != len(sample):
                raise ValueError("Invalid group")
            for rival in LIBS:
                contrasts.append(dict(panel=label, **contrast(groups["small"], groups["large"], rival)))
        for group, part in groups.items():
            for rival in LIBS:
                effects.append(dict(panel=label, group=group, **effect(part, rival, len(sample))))
    cats = tasks[tasks[NATIVE].notna()]
    if len(cats) != 23 or not (cats.panel == "100").all():
        raise ValueError("Incomplete native control")
    effects.append(dict(panel="panel100", group="categorical", **effect(cats, NATIVE, len(cats))))
    if len(effects) != SIGN_ROWS or len(effects)+len(contrasts) != ALL_ROWS:
        raise ValueError("Changed multiplicity")
    return dict(tasks=tasks.reset_index(), effects=pd.DataFrame(effects),
                contrasts=pd.DataFrame(contrasts))


def report(build):
    frames, protocols, inputs = sources()
    tables = summarize(collect(frames, protocols))
    tables["inputs"] = inputs
    if build:
        OUT.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        path = OUT / (name+".csv")
        if build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError(f"Different table {path}")
    cols = ["panel", "group", "reference", "tasks", "delta", "low", "high", "high52",
            "wins", "losses", "ties", "sign_p", "loo_high"]
    print(tables["effects"][cols].round(6).to_string(index=False))
    print(tables["contrasts"].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    report(parser.parse_args().build)
