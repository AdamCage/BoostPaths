"""220. Post-hoc interventions on fitted routing tables in the visible case of 219."""
from base64 import b64encode
from functools import lru_cache
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

from boostpaths.fork_table import ARITY
from boostpaths.partition_table import _encode
from research.conditional219 import run as old


OUT = Path("results/220")
source = old.source
SEEDS = tuple(range(219012, 219028))
MODELS = ("scaled", "hybrid")
TAGS = ("found", "below", "linked")
PAIRS = (("keep", "original"), ("drop", "original"), ("drop", "keep"))
N, TEST = 5120, 4096


def jobs():
    return [(s, m) for s in SEEDS for m in MODELS]


def signature():
    if old.signature() != json.loads((old.OUT/"protocol.json").read_bytes()):
        raise ValueError("219 changed")
    files = ("research/diagnose220/plan.md", "research/diagnose220/run.py",
             "research/conditional219/run.py", "results/219/protocol.json", "results/219/runs.jsonl",
             "research/transfer218/run.py", "research/scaled212/run.py", "research/joint115/run.py",
             "research/geometry110/run.py", "src/boostpaths/partition_table.py",
             "src/boostpaths/fork_table.py", "src/boostpaths/fork_kernel.py",
             "src/boostpaths/scale_paths/ensemble.py", "src/boostpaths/scale_paths/trajectory.py",
             "src/boostpaths/scale_paths/kernel.py", "src/boostpaths/grown_routes/model.py",
             "src/boostpaths/grown_routes/search.py")
    return dict(case="visible", seeds=list(SEEDS), models=list(MODELS), n=N, test=TEST,
                comparisons=list(map(list, PAIRS)), alpha=.05, tolerance=1.e-12, post_hoc=True,
                files={p:source.hash_file(p) for p in files})


@lru_cache(maxsize=1)
def references():
    archived = [json.loads(v) for v in (old.OUT/"runs.jsonl").read_bytes().splitlines()]
    return {(r["seed"], r["model"]): r for r in archived if r["case"] == "visible"}


def pack(a, dtype="<f8"):
    return b64encode(zlib.compress(np.asarray(a, dtype=dtype).tobytes())).decode("ascii")


def diagnose(tree, cols, train, test):
    """Use complete leaf addresses to determine every actual prefix and disjoint first hit."""
    values = tree.values
    count = np.bincount(train, minlength=len(values))
    width, offset, block = 1, 0, len(values)
    parent_mean = np.array([count @ values / len(train)])
    parent_mass = np.array([len(train)])
    marked = np.zeros(1, bool)
    keep, drop = values.copy(), values.copy()
    hit = {k:np.zeros(len(test), bool) for k in TAGS}
    stats = dict(found=0, below=0, linked=0, split=0, nodes=0, outer=0, empty_keep=0, empty_drop=0)
    regime, next_fields = set(cols[:4]), set(cols[4:6])
    for radix in tree.fanout:
        r = int(radix)
        block //= r
        nodes = tree.nodes[offset:offset+width]
        # Active columns only. Padding zeros do not refer to an input.
        fields = [set(node[1:1+ARITY[node[0]]]) for node in nodes]
        target = np.array([node[0] == 4 and f == regime for node,f in zip(nodes,fields)])
        child = test//block
        parent = child//r
        below = marked & (nodes[:, 0] > 0)
        linked = below & np.array([bool(f & next_fields) for f in fields])
        for k, flag in zip(TAGS, (target, below, linked)):
            stats[k] |= int(flag.any())
            hit[k] |= flag[parent]
        observed = np.bincount(child, minlength=width*r).reshape(width, r) > 0
        stats["split"] |= int(np.any(linked & (observed.sum(axis=1) >= 2)))
        first = target & ~marked
        stats["nodes"] += int(target.sum())
        stats["outer"] += int(first.sum())
        mass = count.reshape(-1, block).sum(axis=1)
        total = (count*values).reshape(-1, block).sum(axis=1)
        child_mean = np.divide(total, mass, out=np.repeat(parent_mean, r), where=mass > 0)
        if first.any():
            selected = first[parent]
            stats["empty_keep"] += int(np.sum(selected & (mass[child] == 0)))
            stats["empty_drop"] += int(np.sum(selected & (parent_mass[parent] == 0)))
            keep.reshape(width*r, block)[np.repeat(first,r)] = child_mean[np.repeat(first,r),None]
            drop.reshape(width, r*block)[first] = parent_mean[first,None]
        marked = np.repeat(marked | target, r)
        parent_mean, parent_mass = child_mean, mass
        offset += width
        width *= r
    shifts = np.array([keep-values, drop-values])
    if (block != 1 or offset != len(tree.nodes) or np.any(shifts[:, test[~hit["found"]]])
            or np.max(np.abs(shifts @ count)) > 1.e-12*len(train)):
        raise ValueError("Nonlocal edit or nonzero training mean")
    stats.update({k+"_rows": int(mask.sum()) for k, mask in hit.items()})
    return stats, hit, shifts[:,test], count


def score(a, b, x, y):
    d = x-y
    return dict(model_a=a, model_b=b, shift=float(d.mean()), mae=float(np.abs(d).mean()),
                rms=float(np.sqrt(d@d/len(d))), changed=float(np.mean(np.abs(d)>1.e-12)))


def fit(job):
    seed, model = job
    before = references()[job]
    data, cols, truth = old.sample("visible", seed)
    x, y, test, _, _, valid, groups = data
    data_hash = source.digest(*data, truth)
    if data_hash != before["data"] or (len(x),len(test)) != (N,TEST):
        raise ValueError((job, "219 inputs"))
    fitted = old.model(model, seed, old.ref.CAP).fit(x, y, validation_indices=valid, groups=groups)
    raw = fitted.decision_function(test)
    pred_hash = source.digest(raw)
    if (pred_hash != before["pred"] or fitted.rounds_.tolist() != before["rounds"]
            or fitted.weights_.tolist() != before["weights"]):
        raise ValueError((job, "219 fit"))
    delta = np.zeros((2, TEST))
    coverage = {k:np.zeros(TEST, bool) for k in TAGS}
    records = []
    joint = 0
    for p, (w, (_, cuts, _, trees)) in enumerate(zip(fitted.weights_, fitted.estimators_, strict=True)):
        train_bins, test_bins = _encode(x, cuts), _encode(test, cuts)
        for t, tree in enumerate(trees):
            joint += int(np.any(tree.nodes[:,0] > 1))
            if not np.any(tree.nodes[:,0] == 4):
                continue
            flags = old.continuation(tree, cols)
            if not flags[0]:
                continue
            train, ids = tree.indices(train_bins), tree.indices(test_bins)
            metrics, masks, shifts, count = diagnose(tree, cols, train, ids)
            if tuple(metrics[k] for k in TAGS) != flags:
                raise ValueError((job, p, t, "219 structural flags"))
            delta += w*shifts
            if w > 0.:
                for k, mask in masks.items():
                    coverage[k] |= mask
            records.append(dict(path=p, tree=t, weight=float(w), **metrics,
                                fan=tree.fanout.tolist(), descriptors=tree.nodes.tolist(),
                                train_counts=count.tolist(), leaves=pack(tree.values), test_ids=pack(ids, "<u2")))
    if joint != before["joint"] or any(sum(r[k] for r in records) != before[k] for k in TAGS):
        raise ValueError((job, "219 counts"))
    support = dict(joint=joint, split=sum(r["split"] for r in records if r["weight"] > 0.))
    for k in TAGS:
        positive = [r for r in records if r["weight"] > 0.]
        support[k] = int(before[k])
        support[k+"_positive"] = sum(r[k] for r in positive)
        support[k+"_reached"] = sum(r[k+"_rows"] > 0 for r in positive)
        support[k+"_coverage"] = float(coverage[k].mean())
        support[k+"_weighted"] = sum(r[k+"_rows"]*r["weight"]/TEST for r in positive)
    for k in ("nodes", "outer", "empty_keep", "empty_drop"):
        support[k] = sum(r[k] for r in records if r["weight"] > 0.)
    logits = dict(original=raw, keep=raw+delta[0], drop=raw+delta[1])
    risks = {k:float(np.mean(np.logaddexp(0., v)-expit(truth)*v)) for k,v in logits.items()}
    if risks["original"] != before["risk"]:
        raise ValueError((job, "219 risk"))
    effects = [dict(**score(a, b, logits[a], logits[b]), delta=risks[a]-risks[b]) for a,b in PAIRS]
    return dict(seed=seed, model=model, cols=cols.tolist(), data_hash=data_hash, pred_hash=pred_hash,
                rounds=fitted.rounds_.tolist(), weights=fitted.weights_.tolist(),
                truth=pack(truth), raw=pack(raw), records=records, support=support,
                risks=risks, effects=effects)


def tables(rows):
    seeds, trees, pairs = [], [], []
    for job, r in zip(jobs(), rows, strict=True):
        seed, model = job
        before = references()[job]
        if (job != (r["seed"], r["model"]) or r["data_hash"] != before["data"]
                or r["pred_hash"] != before["pred"] or r["risks"]["original"] != before["risk"]
                or any(r["support"][k] != before[k] for k in (*TAGS,"joint"))):
            raise ValueError(job)
        seeds.append(dict(seed=seed, model=model, **r["support"], **r["risks"]))
        for t in r["records"]:
            trees.append(dict(seed=seed, model=model, **{k:v for k,v in t.items()
                              if k not in ("fan","descriptors","train_counts","leaves","test_ids")}))
        for (a,b), e in zip(PAIRS, r["effects"], strict=True):
            if (e["model_a"], e["model_b"]) != (a,b) or e["delta"] != r["risks"][a]-r["risks"][b]:
                raise ValueError((job, a, b))
            pairs.append(dict(seed=seed, model=model, **e))
    df, paired = pd.DataFrame(seeds), pd.DataFrame(pairs)
    effects = []
    for (model,a,b), block in paired.groupby(["model","model_a","model_b"]):
        d = block.delta.to_numpy()
        se = d.std(ddof=1)/np.sqrt(len(d))
        half = se*student.ppf(.975,len(d)-1)
        effects.append(dict(model=model, model_a=a, model_b=b, delta=d.mean(), se=se,
                            low=d.mean()-half, high=d.mean()+half,
                            wins_a=int(sum(d < -1.e-12)), wins_b=int(sum(d > 1.e-12)),
                            **{k:block[k].mean() for k in ("shift","mae","rms","changed")}))
    return dict(trees=pd.DataFrame(trees), seeds=df, pairs=paired, effects=pd.DataFrame(effects),
                means=df.drop(columns="seed").groupby("model", as_index=False).mean())


if __name__ == "__main__":
    source.run(OUT,signature,jobs,fit,tables)
