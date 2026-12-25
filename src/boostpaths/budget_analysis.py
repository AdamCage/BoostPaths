"""054. Recompute the analytic tables from per-prefix scores, without native models."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

from . import label_budget as b
from .budget_variance import variance_tables

CFG = b.CONFIG
TASKS = CFG["variance_tasks"]
PAIRS = CFG["contrasts"]
ROOT = Path("results/054")
METRICS = ["logloss", "brier", "auc", "constant"]
RAW = "prefixes.jsonl.gz"
SUPPLEMENT = ("diagnostics.json", "comparison.png", "logit.json")


def encode_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def check_block(rows, name, repeat):
    expected = [
        (d, m) for d in range(5 if name in TASKS else 1) for m in (b.RANDOM if d else b.METHODS)
    ]
    if [(r["draw"], r["method"]) for r in rows] != expected:
        raise ValueError(f"Unpaired rows for {name} {repeat}")
    keys = ["panel", "n_eval", "n_positive", "train_hash", "n_independent_groups"]
    if len({tuple(r[k] for k in keys) for r in rows}) != 1:
        raise ValueError("Mismatched training data")
    for r in rows:
        m = r["method"]
        if (
            r["task"] != name
            or r["repeat"] != repeat
            or r["train_n"] != 128
            or r["label_budget"] != 128
            or r["panel"] != (28 if name in b.MODULES[28].TASKS else 33)
            or r["model_seed"] != b.model_seed(b.NAMES.index(name), repeat, r["draw"], 3)
            or r["n_eval"] <= 0
            or not 3 <= r["n_positive"] <= 125
            or len(r["train_hash"]) != 64
        ):
            raise ValueError("Invalid metadata")
        width = len(b.STEPS) if m in CFG["engines"] else 5 if m == "logit" else 1
        if (
            len(r["cv"]) != (width if width > 1 else 0)
            or any(len(r[k]) != width for k in METRICS)
            or any(
                not np.isfinite(r[k]).all() or min(r[k], default=0) < 0 for k in ["cv", *METRICS]
            )
            or any(max(r[k]) > 1 for k in METRICS[1:])
            or not set(r["constant"]) <= {0, 1}
        ):
            raise ValueError("Invalid metric array")
        if m in CFG["engines"] and not 1 <= r["tree_count"] <= max(b.STEPS):
            raise ValueError("Invalid length")


def choose(r, cap):
    m = r["method"]
    if m in CFG["engines"]:
        i = int(np.argmin(r["cv"][: b.STEPS.index(cap) + 1]))
        param = b.STEPS[i]
        actual = min(r["tree_count"], param)
    elif m == "logit":
        i = int(np.argmin(r["cv"]))
        param = CFG["logit_C"][i]
        actual = 0
    else:
        i = 0
        actual = param = r["tree_count"]
    return dict(
        method=m,
        fitted=m,
        param=param,
        actual=actual,
        cv=r["cv"][i] if r["cv"] else None,
        **{k: r[k][i] for k in METRICS},
    )


def decisions(rows):
    base = {}
    for draw in range(5 if rows[0]["task"] in TASKS else 1):
        block = {r["method"]: r for r in rows if r["draw"] == draw}
        base.update(block)
        for cap in CFG["caps"] if not draw else [640]:
            chosen = {m: choose(base[m], cap) for m in b.METHODS}
            best = min(CFG["portfolio"], key=lambda m: chosen[m]["cv"])
            chosen["portfolio"] = {**chosen[best], "method": "portfolio"}
            for c in chosen.values():
                yield dict(
                    task=rows[0]["task"],
                    panel=rows[0]["panel"],
                    repeat=rows[0]["repeat"],
                    draw=draw,
                    cap=cap,
                    reused=int(c["fitted"] not in block),
                    **c,
                )


def analyze(blocks):
    selected, curve, split = [], [], []
    if len(blocks) != len(b.NAMES) * 8:
        raise ValueError("Wrong number of splits")
    for j, rows in enumerate(blocks):
        check_block(rows, b.NAMES[j // 8], j % 8)
        selected.extend(decisions(rows))
        split.append(
            {
                k: rows[0][k]
                for k in [
                    "panel",
                    "task",
                    "repeat",
                    "label_budget",
                    "train_n",
                    "n_positive",
                    "n_eval",
                    "n_independent_groups",
                    "train_hash",
                ]
            }
        )
        curve.extend(r for r in rows if r["draw"] == 0 and r["method"] in CFG["engines"])
    if len({(r["task"], r["train_hash"]) for r in split}) != len(split):
        raise ValueError("Repeated train allocation")
    comps, designs = variance_tables(
        [r for r in selected if r["cap"] == 640 and r["task"] in TASKS], TASKS, PAIRS
    )
    groups = {}
    for r in selected:
        if not r["draw"]:
            groups.setdefault((r["cap"], r["method"], r["task"]), []).append(r)
    tasks = []
    for (cap, m, t), rs in groups.items():
        tasks.append(
            dict(
                panel=rs[0]["panel"],
                task=t,
                cap=cap,
                method=m,
                actual=mean(r["actual"] for r in rs),
                **{k: mean(r[k] for r in rs) for k in METRICS},
            )
        )
    table = {(r["cap"], r["method"], r["task"]): r for r in tasks}
    with Path("research/development-registry.csv").open(encoding="utf-8", newline="") as stream:
        observed = {r["task"] for r in csv.DictReader(stream) if r["kind"] == "uci-observed"}
    mask = np.array([t in observed for t in b.NAMES])
    if mask.sum() != 34:
        raise ValueError("Check constructed UCI tasks")
    summary, effects, limits, curves = [], [], [], []
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    idx = np.hstack(
        [
            rng.choice(
                np.flatnonzero([t in mod.TASKS for t in b.NAMES]),
                size=(CFG["bootstrap_samples"], len(mod.TASKS)),
            )
            for mod in b.MODULES.values()
        ]
    )
    for cap in CFG["caps"]:
        for m in [*b.METHODS, "portfolio"]:
            vals = [table[cap, m, t] for t in b.NAMES]
            summary.append(
                dict(
                    cap=cap, method=m, **{k: mean(r[k] for r in vals) for k in ["actual", *METRICS]}
                )
            )
        for left, right in PAIRS:
            for field in ("logloss", "brier", "auc"):
                d = np.array(
                    [table[cap, left, t][field] - table[cap, right, t][field] for t in b.NAMES]
                )
                lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
                effects.append(
                    dict(
                        cap=cap,
                        left=left,
                        right=right,
                        metric=field,
                        mean=d.mean(),
                        median=np.median(d),
                        sd=d.std(ddof=1),
                        wins=int(sum(d > 0) if field == "auc" else sum(d < 0)),
                        ties=int(sum(d == 0)),
                        lo=lo,
                        hi=hi,
                        panel28=d[:22].mean(),
                        panel33=d[22:].mean(),
                        observed=d[mask].mean(),
                        constructed=d[~mask].mean(),
                        leave_one_min=(d.sum() - d.max()) / (len(d) - 1),
                        leave_one_max=(d.sum() - d.min()) / (len(d) - 1),
                        large_losses=int(sum(d > 0.01)) if field == "logloss" else None,
                    )
                )
    for m in CFG["engines"]:
        rs = [r for r in curve if r["method"] == m]
        for j, t in enumerate(b.STEPS):
            curves.append(
                dict(method=m, trees=t, **{k: mean(r[k][j] for r in rs) for k in ["cv", *METRICS]})
            )
        for cap, old in zip(CFG["caps"], (80, 160, 640)):
            j = b.STEPS.index(cap)
            at = [choose(r, cap) for r in rs]
            prev = [choose(r, old) for r in rs]
            edge = mean(int(r["param"] == cap) for r in at)
            endpoint = mean(r["cv"][j] - r["cv"][j - 1] for r in rs)
            limits.append(
                dict(
                    method=m,
                    cap=cap,
                    old=old,
                    edge=edge,
                    last_cv_delta=endpoint,
                    extend=int(edge >= CFG["edge_frequency"] or endpoint < 0),
                    improved_cv=mean(int(a["cv"] < p["cv"]) for a, p in zip(at, prev)),
                    cv_delta=mean(a["cv"] - p["cv"] for a, p in zip(at, prev)),
                    loss_delta=mean(a["logloss"] - p["logloss"] for a, p in zip(at, prev)),
                    actual_below=mean(int(a["actual"] < a["param"]) for a in at),
                )
            )
    tables = dict(
        splits=split,
        choices=selected,
        tasks=tasks,
        means=summary,
        effects=effects,
        limits=limits,
        curves=curves,
        components=comps,
        precision=designs,
    )
    return {f"{k}.csv": encode_csv(v) for k, v in tables.items()}


def load_checkpoints(folder):
    run = json.loads((folder / "run.json").read_bytes())
    if run["inputs"] != b.inputs():
        raise ValueError("Inputs changed")
    blocks = [
        json.loads((folder / f"{t}-{r}.json").read_bytes()) for t in b.NAMES for r in range(8)
    ]
    return run, blocks


def extra_inputs():
    return {
        str(p.as_posix()): b.digest(p)
        for p in (
            Path("src/boostpaths/budget_analysis.py"),
            Path("src/boostpaths/budget_variance.py"),
            Path("research/development-registry.csv"),
            Path("src/boostpaths/development_registry.py"),
            Path("research/diagnostics_054.py"),
            Path("research/logit_audit_054.py"),
            Path("research/figure_054.py"),
        )
    }


def export(folder, out):
    run, blocks = load_checkpoints(folder)
    files = analyze(blocks)
    files[RAW] = gzip.compress(b"".join(map(b.literal, blocks)), mtime=0)
    out.mkdir(exist_ok=True, parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    run.update(
        stage=54,
        extra=extra_inputs(),
        split_count=len(blocks),
        trajectories=sum(len(x) for x in blocks),
        artifacts={name: b.digest(out / name) for name in files},
    )
    (out / "manifest.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def seal_supplement(out):
    p = out / "manifest.json"
    info = json.loads(p.read_bytes())
    report = json.loads((out / SUPPLEMENT[0]).read_bytes())
    if report["check"] != "all" or report["splits"] != info["split_count"]:
        raise ValueError("Incomplete diagnostics")
    info["supplement"] = {name: b.digest(out / name) for name in SUPPLEMENT}
    p.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")


def verify(out, replay=None, require_supplement=True):
    info = json.loads((out / "manifest.json").read_bytes())
    if (
        info["stage"] != 54
        or info["inputs"] != b.inputs()
        or info["extra"] != extra_inputs()
        or any(b.digest(out / name) != sha for name, sha in info["artifacts"].items())
    ):
        raise ValueError("Changed files")
    if require_supplement and info.get("supplement") != {
        name: b.digest(out / name) for name in SUPPLEMENT
    }:
        raise ValueError("Changed supplement")
    with gzip.open(out / RAW, "rb") as f:
        blocks = [json.loads(line) for line in f]
    if replay:
        _, fresh = load_checkpoints(replay)
        if fresh != blocks:
            raise ValueError("Refitted values differ")
    tables = analyze(blocks)
    if (
        len(blocks) != info["split_count"]
        or sum(map(len, blocks)) != info["trajectories"]
        or set(info["artifacts"]) != set(tables) | {RAW}
    ):
        raise ValueError("Incomplete manifest")
    for name, data in tables.items():
        if data != (out / name).read_bytes():
            raise ValueError(name)
    print(
        "054 verified",
        len(blocks),
        "paired splits,",
        info["trajectories"],
        "raw rows,",
        len(tables),
        "tables",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "seal", "verify", "compare"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--from-runs", type=Path)
    args = parser.parse_args()
    if args.mode in ("export", "compare") and args.from_runs is None:
        parser.error("--from-runs required")
    if args.mode == "export":
        export(args.from_runs, args.out)
    if args.mode == "seal":
        seal_supplement(args.out)
    verify(
        args.out,
        args.from_runs if args.mode == "compare" else None,
        require_supplement=args.mode != "export",
    )
