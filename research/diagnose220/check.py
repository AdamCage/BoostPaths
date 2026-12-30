"""Independent arithmetic and routing audit of frozen-table interventions in 220.

Uses the marked tables' archived leaf sufficient statistics and the exact 219
prediction bytes. Reproducing model fitting and address assignment from the
original draws is the separate --replay operation.
"""
from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import exp, fsum, isfinite, log1p, prod, sqrt
from pathlib import Path
from statistics import mean, stdev
from struct import unpack
import sys
import zlib

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _csv, _sha
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, close, require, student


PLAN = "b27f499260058024830a059ce284ab3a7768b81d0635e338d8a574f1cfbd8545"
SEEDS = tuple(range(219012, 219028))
MODELS = ("scaled", "hybrid")
TAGS = ("found", "below", "linked")
PAIRS = (("keep", "original"), ("drop", "original"), ("drop", "keep"))
ARITY = (0, 1, 2, 3, 4, 2, 2, 2, 2)
N, TEST = 5120, 4096


def _reference():
    require(_sha(220) == PLAN, "220 protocol changed")
    p, before = _protocol(220), _protocol(219)
    require(p["post_hoc"] is True and p["case"] == "visible" == before["primary"]
            and tuple(p["seeds"]) == tuple(before["seeds"]) == SEEDS and tuple(p["models"]) == MODELS
            and p["n"] == before["n"] == N and p["test"] == before["test"] == TEST
            and p["alpha"] == .05 and p["tolerance"] == 1.e-12
            and p["comparisons"] == list(map(list,PAIRS)), "220 protocol")
    ref = {(r["seed"], r["model"]):r for r in archive(219, 384)
           if r["case"] == "visible" and r["model"] in MODELS}
    require(ref.keys() == set(product(SEEDS, MODELS)), "220 grid")
    return ref


def _unpack(value, length, kind="d", digest=None):
    raw = zlib.decompress(b64decode(value, validate=True))
    if digest is not None:
        header = str(((length,), "<f8")).encode()
        require(sha256(header+raw).hexdigest() == digest, "220 baseline predictions")
    values = unpack(f"<{length}{kind}", raw)
    require(all(map(isfinite, values)), "220 nonfinite values")
    return values


def _same(got, target, key):
    require(got.keys() == target.keys(), (key, got.keys(), target.keys()))
    for field, value in target.items():
        if isinstance(value, float):
            require(abs(got[field]-value) < 1e-11, (key, field, got[field], value))
        else:
            require(got[field] == value, (key, field, value))


def _tree(t, cols, accum, coverage):
    """Expand each leaf into a tuple of decisions. Group leaves by tuple prefixes."""
    fan = t["fan"]
    require(1 <= len(fan) <= 4 and all(b in (2,4,8) for b in fan), "220 radices")
    paths = list(product(*(range(r) for r in fan)))
    nodes = [p for d in range(len(fan)) for p in product(*(range(r) for r in fan[:d]))]
    mass = t["train_counts"]
    require(len(mass) == prod(fan) and sum(mass) == N
            and all(type(n) is int and n >= 0 for n in mass), "220 leaf masses")
    ids = _unpack(t["test_ids"], TEST, "H")
    require(max(ids) < len(paths), "220 unknown test address")
    values = _unpack(t["leaves"], len(paths))
    counts = Counter(ids)
    regime = set(cols[:4])
    leaves = defaultdict(list)
    for i, p in enumerate(paths):
        for d in range(len(p)+1):
            leaves[p[:d]].append(i)
    marked, below, linked = set(), set(), set()
    for p, node in zip(nodes, t["descriptors"], strict=True):
        require(len(node) == 5 and 0 <= node[0] < len(ARITY), "220 node descriptor")
        fields = set(node[1:1+ARITY[node[0]]])
        require(all(0 <= j < 24 for j in fields), "220 field")
        if fields and any(p[:d] in marked for d in range(len(p))):
            below.add(p)
            if fields.intersection(cols[4:]):
                linked.add(p)
        if node[0] == 4 and fields == regime:
            marked.add(p)
    require(marked, "220 unexpected tree")
    require(() in marked, "220 report on the location of matched nodes")
    outer = {p for p in marked if not any(p[:d] in marked for d in range(len(p)))}
    result = dict(nodes=len(marked), outer=len(outer), empty_drop=0, empty_keep=0)
    w = t["weight"]
    for tag, addresses in zip(TAGS, (marked, below, linked)):
        hits = {leaf for p in addresses for leaf in leaves[p]}
        result[tag] = int(bool(addresses))
        result[tag+"_rows"] = sum(counts[i] for i in hits)
        if w > 0.:
            coverage[tag].update(i for i, leaf in enumerate(ids) if leaf in hits)
    result["split"] = int(any(len({paths[i][len(p)] for i in leaves[p] if counts[i]}) >= 2
                              for p in linked))

    def replacement(p):
        while True:
            total = sum(mass[i] for i in leaves[p])
            if total:
                return fsum(values[i]*mass[i] for i in leaves[p])/total
            p = p[:-1]

    # Rebuild the collapsed predictors from independent disjoint descendant sets.
    for arm in ("drop", "keep"):
        selected = outer if arm == "drop" else {p+(b,) for p in outer for b in range(fan[len(p)])}
        shifts = [0.]*len(paths)
        for p in selected:
            if not any(mass[i] for i in leaves[p]):
                result["empty_"+arm] += sum(counts[i] for i in leaves[p])
            val = replacement(p)
            for i in leaves[p]:
                shifts[i] = val-values[i]
        require(abs(fsum(n*v for n,v in zip(mass, shifts))) <= 1e-12*N, "220 mean drift")
        for i, leaf in enumerate(ids):
            accum[arm][i] += w*shifts[leaf]
    result.update(path=t["path"], tree=t["tree"], weight=w)
    saved = {k:v for k,v in t.items() if k not in ("fan","descriptors","train_counts","leaves","test_ids")}
    _same(saved, result, (220, t["path"], t["tree"]))
    return result


def _measure(r, old):
    cols = r["cols"]
    require(len(cols) == len(set(cols)) == 6 and all(0 <= x < 24 for x in cols)
            and r["data_hash"] == old["data"] and r["pred_hash"] == old["pred"]
            and r["weights"] == old["weights"] and r["rounds"] == old["rounds"],
            (220, r["model"], r["seed"], "219 refit"))
    raw = _unpack(r["raw"], TEST, digest=old["pred"])
    truth = _unpack(r["truth"], TEST)
    require(all(abs(abs(x)-.1) < 1e-14 or abs(abs(x)-2.9) < 1e-14 for x in truth), "220 law")
    p = [1./(1.+exp(-x)) for x in truth]
    accum = {"keep":[0.]*TEST, "drop":[0.]*TEST}
    coverage = {k:set() for k in TAGS}
    picked = set()
    tables = []
    for t in r["records"]:
        i, j = key = t["path"], t["tree"]
        require(key not in picked and i in (1, 3, 5) and 0 <= j < r["rounds"][i]
                and 0. <= t["weight"] == r["weights"][i], (220, key, "table identity"))
        picked.add(key)
        tables.append(_tree(t, cols, accum, coverage))
    pos = [t for t in tables if t["weight"] > 0.]
    support = {"joint":old["joint"]}
    for k in TAGS:
        support[k] = sum(t[k] for t in tables)
        require(support[k] == old[k], (220, k, "structural count"))
        support[k+"_positive"] = sum(t[k] for t in pos)
        support[k+"_reached"] = sum(t[k+"_rows"] > 0 for t in pos)
        support[k+"_weighted"] = fsum(t["weight"]*t[k+"_rows"] for t in pos)/TEST
        support[k+"_coverage"] = len(coverage[k])/TEST
    for k in ("nodes","outer","empty_keep","empty_drop","split"):
        support[k] = sum(t[k] for t in pos)
    _same(r["support"], support, "220 visits")

    def risk(values):
        return fsum(log1p(exp(-abs(x)))+max(x,0.)-q*x for x,q in zip(values,p))/TEST

    logits = {k:[v+d for v,d in zip(raw,shift)] for k,shift in accum.items()}
    logits["original"] = raw
    risks = {k:risk(v) for k,v in logits.items()}
    close(risk(truth), old["bayes"])
    close(risks["original"], old["risk"])
    _same(r["risks"], risks, "220 risks")
    paired = []
    for (a,b), saved in zip(PAIRS, r["effects"], strict=True):
        d = [v-u for v,u in zip(logits[a],logits[b])]
        item = dict(model_a=a, model_b=b, delta=risks[a]-risks[b], shift=fsum(d)/TEST,
                    mae=fsum(map(abs,d))/TEST, rms=sqrt(fsum(v*v for v in d)/TEST),
                    changed=sum(abs(v)>1e-12 for v in d)/TEST)
        _same(saved, item, (220, a, b))
        paired.append(item)
    return support | risks, tables, paired


def check220():
    ref = _reference()
    trees, seeds, pairs, means, effects = [], [], [], [], []
    designs = {}
    for key, row in zip(product(SEEDS, MODELS), archive(220, 32), strict=True):
        seed, model = key
        require((row["seed"],row["model"]) == key, (220, key, "order"))
        identity = row["data_hash"], row["cols"], row["truth"]
        require(designs.setdefault(seed, identity) == identity, (220, key, "unpaired"))
        summary, tables, paired = _measure(row, ref[key])
        seeds.append(dict(seed=seed, model=model, **summary))
        trees.extend(dict(seed=seed, model=model, **t) for t in tables)
        pairs.extend(dict(seed=seed, model=model, **t) for t in paired)
    critical = student(len(SEEDS)-1,.975)
    for model in MODELS:
        rows = [r for r in seeds if r["model"] == model]
        means.append(dict(model=model, **{k:mean(r[k] for r in rows) for k in rows[0]
                                         if k not in ("seed","model")}))
        for a,b in PAIRS:
            group = [r for r in pairs if (r["model"],r["model_a"],r["model_b"]) == (model,a,b)]
            d = [r["delta"] for r in group]
            avg, se = mean(d), stdev(d)/sqrt(len(d))
            effects.append(dict(model=model, model_a=a, model_b=b, delta=avg, se=se,
                                low=avg-critical*se, high=avg+critical*se,
                                wins_a=sum(x < -1e-12 for x in d), wins_b=sum(x > 1e-12 for x in d),
                                **{k:mean(r[k] for r in group) for k in ("shift","mae","rms","changed")}))
    _csv(220,"trees","seed model path tree",trees)
    _csv(220,"seeds","seed model",seeds)
    _csv(220,"pairs","seed model model_a model_b",pairs)
    _csv(220,"means","model",means)
    _csv(220,"effects","model model_a model_b",effects)
    # Post-hoc statements in the note, separate from the registration checks.
    for model, found, linked, visits in (("scaled",95,91,372288), ("hybrid",114,109,446411)):
        subset = [r for r in trees if r["model"] == model]
        require(len(subset) == found and all(r["weight"] > 0. and r["nodes"] == r["outer"] == 1
                and r["found_rows"] == r["below_rows"] == TEST and not r["empty_keep"] and
                not r["empty_drop"] for r in subset), (220, model, "visitation coverage"))
        require(sum(r["linked"] for r in subset) == sum(r["split"] for r in subset) == linked
                and sum(r["linked_rows"] for r in subset) == visits, (220, model, "linked visits"))
    require(all(r["wins_b"] == len(SEEDS) and r["changed"] == 1. for r in effects),
            "220 reported risk and logit changes")
    print(f"220 verified {len(seeds)} matched predictions, {len(trees)} marked tables, "
          f"{len(pairs)} paired changes and {len(effects)} intervals.")


if __name__ == "__main__":
    check220()
