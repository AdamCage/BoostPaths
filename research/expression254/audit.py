"""Independent checks for the published 254 ledgers. Python standard library only.

No observations or models are loaded. This checks internal consistency and the
pre-test lock, not the truth of the measurements or the unrecorded proposals.
"""
from collections import Counter
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re


LOCK = "b1b6899d85a6a2a00681d6cd79a248e878f0e1abd17131c2b38a176d3fd12e55"
HISTORY = {"axis", "common", "cycle", "geometry"}
LOCAL = {"axis-local", "ratio-local", "local-2", "local-3", "local-4", "global-FE",
         "scaled-fee", "shared-pool", "oracle", "full", "forced"}
FAMILY = ("axis", "ratio", "sum", "diff", "prod", "absdiff", "radius",
          "diff_div", "sum_div", "prod_div", "diff_sum", "sum_sum")
TEMPLATE = ("{0}", "{0}/{1}", "{0}+{1}", "{0}-{1}", "{0}*{1}", "abs({0}-{1})",
            "{0}^2+{1}^2", "({0}-{1})/{2}", "({0}+{1})/{2}", "({0}*{1})/{2}",
            "({0}-{1})/({2}+{3})", "({0}+{1})/({2}+{3})")
ARITY = (1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4)
TARGETS = {"ros": (.2,), "product": (.35,), "weak": (.05,), "radial": (1.4,),
           "triple": (.65,), "quad": (.45,), "prodtriple": (.25,), "segment": (.2, .05),
           "axis": (.15,), "stress": (.2,)}
TRACES = {"ros-25401", "segment-25401"}
HEADER = "method,attempt,tree,node,path,op,a,b,c,d,cut,mr,q,jump,n,axis,gain,fee,shift"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid_hash(s):
    return bool(re.fullmatch("[0-9a-f]{64}", s))


def _natural(*values):
    return all(type(v) is int and v >= 0 for v in values)


def _finite(*values):
    return all(type(v) in (float, int) and math.isfinite(v) for v in values)


def _protocol(folder):
    p = folder / "protocol.json"
    _require(_digest(p) == LOCK, "Unexpected protocol, including code, grids or split digests")
    doc = json.loads(p.read_bytes())
    _require(doc["study"] == 254 and len(doc["cases"]) == 188, "Study inventory")
    for path, digest in doc["code"].items():
        file = folder / "pilot.json" if path == "results/254/pilot.json" else Path(path)
        actual = hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        _require(actual == digest, f"Source changed: {path}")
    return doc


def _check_key(key, mask):
    op, a, b, c, d = key
    _require(0 <= op < len(ARITY), "Unknown operator")
    k = ARITY[op]
    ids = key[1:k+1]
    _require(len(set(ids)) == k and all(0 <= j < len(mask) and (not op or mask[j]) for j in ids)
             and all(j == -1 for j in key[k+1:]), "Operands or eligibility")
    _require((op not in (2, 4, 5, 6, 8, 9, 11) or a < b) and (op < 10 or c < d),
             "Noncanonical tuple")


def _text(key):
    return TEMPLATE[key[0]].format(*(f"x[{i}]" for i in key[1:]))


def _space(case, method):
    p = sum(case["eligible"])
    limit = {"axis-local": 1, "ratio-local": 2, "local-2": 2, "local-3": 3}.get(method, 4)
    return [len(case["names"]), (1 if method == "ratio-local" else 4) * math.perm(p, 2)
            if limit >= 2 else 0, 2 * math.perm(p, 3) if limit >= 3 else 0,
            3 * math.perm(p, 4) // 4 if limit >= 4 else 0]


def _decision(s, case, doc, permutations):
    methods = case["methods"]
    _require(s["protocol"] == LOCK and sorted(s["order"]) == sorted(s["trials"]) == sorted(methods),
             "Unexpected search methods")
    permutation = tuple(methods.index(m) for m in s["order"])
    _require(permutations.setdefault((case["seed"], len(methods)), permutation) == permutation,
             "Search order changed on repeated seed and width")
    _require(_natural(s["prep"], s["selection"]), "Preparation clock")
    _, pairs, triples, quads = _space(case, "global-FE")
    _require(s["counts"] == [min(n, cap) for n, cap in
                              zip((pairs, triples//2, quads//2), doc["global_limit"])],
             "Global candidate counts")
    bank = list(map(tuple, s["bank"]))
    scores = s["scores"]
    _require(len(set(bank)) == len(bank) == len(scores) == min(doc["keep"], sum(s["counts"]))
             and _finite(*scores) and list(zip(scores, bank)) ==
             sorted(zip(scores, bank), key=lambda x: (-x[0], x[1])), "Global ranking")
    for key in bank:
        _require(key[0] != 0 and all(type(i) is int for i in key), "Global expression")
        _check_key(key, case["eligible"])
    tuned = set(methods) - HISTORY if case["real"] else set()
    cap = int(doc["cpu_factor"] * max(s["trials"][m][0]["total"] for m in tuned)) if tuned else None
    _require(s["cap"] == cap and set(s["choices"]) == tuned, "Budget definition")
    for method, trials in s["trials"].items():
        total = s["prep"] + (s["selection"] if method.endswith("-FE") else 0)
        prev_peak = 0
        for i, t in enumerate(trials):
            total += t["cpu"]
            _require(_natural(t["cpu"], t["total"], t["best"], t["attempted"], t["peak"])
                     and 0 < t["best"] <= t["attempted"] <= doc["rounds"]
                     and t["total"] == total and t["i"] == i and t["peak"] >= prev_peak
                     and t["peak"] > 0 and _valid_hash(t["digest"])
                     and _finite(t["validation"]) and t["validation"] >= 0, f"{method} trial {i}")
            prev_peak = t["peak"]
            if method in LOCAL | HISTORY:
                _require(t["attempted"] == min(doc["rounds"], t["best"] + doc["patience"]),
                         "Early stopping")
        if method not in tuned:
            _require(len(trials) == 1, "Extra fixed-only attempt")
        else:
            _require(len(trials) >= 2 and trials[-2]["total"] <= cap < total,
                     f"{method} incomplete CPU prefix")
            best = min(trials[:-1], key=lambda t: t["validation"])["i"]
            _require(s["choices"][method] == best, f"{method} validation winner")


def _recovery(rec, case):
    cuts = TARGETS.get(case["name"], ())
    _require(len(rec["recovery"]) == len(cuts), "Recovery cardinality")
    for idx, item in enumerate(rec["recovery"]):
        _require(item["target"] == idx and item["true_cut"] == cuts[idx], "Truth threshold")
        for prefix in ("", "fields_"):
            proposed, screened, won = (item[prefix + k] for k in ("proposed", "screened", "won"))
            _require(_natural(proposed, screened, won) and 0 <= won <= screened <= proposed <= 1,
                     "Recovery stages")
        for k in ("proposed", "screened", "won"):
            _require(item[k] <= item["fields_" + k], "Formula hit without field hit")
        if item["similarity"] is None:
            _require(all(item[k] is None for k in ("agreement", "coverage", "best_rule",
                                                   "best_node", "best_tree")), "Null recovery")
        else:
            _require(.5 <= item["similarity"] <= 1 and .5 <= item["agreement"] <= 1
                     and .2 <= item["coverage"] <= 1 and _natural(item["best_node"], item["best_tree"])
                     and item["best_tree"] < rec["row"]["best"], "Recovery score or tree")
        if case["name"] == "segment":
            _require(0 <= item["root_hits"] <= 1 and
                     (0 <= item["child_hits"] <= 1 if item["root_hits"]
                      else item["child_hits"] is None), "Segment root and child")
        else:
            _require(item["root_hits"] is item["child_hits"] is None, "Unexpected segment")


def _orders(rec, case):
    row = rec["row"]
    method = row["method"]
    space = _space(case, method)
    wins = [0] * 4
    for family, n in rec["families"].items():
        _require(_natural(n) and n > 0, "Invalid family frequency")
        wins[ARITY[FAMILY.index(family)]-1] += n
    _require(len(rec["orders"]) == 4, "Missing order")
    for k, item in enumerate(rec["orders"]):
        _require(_natural(*item.values()) and item["order"] == k+1 and item["available"] == space[k]
                 and item["won"] == wins[k] and wins[k] <= item["screened"]
                 and item["screened"] + item["filtered"] == item["proposed"]
                 and item["proposed"] <= item["tried_with_patience"], "Order accounting")
    axis = rec["orders"][0]
    _require(axis["filtered"] == 0, "Axis filtering")
    for count, trees in (("proposed", row["best"]), ("tried_with_patience", row["attempted"])):
        parents, rem = divmod(axis[count], space[0])
        _require(rem == 0 and parents >= trees, "Axis search count")
        offered = sum(v[count] for v in rec["orders"][1:])
        if method in ("oracle", "full", "global-FE"):
            size = {"full": sum(space[1:]), "global-FE": min(24, sum(space[1:])),
                    "oracle": sum(case["name"] != "axis" for _ in rec["recovery"])}[method]
            _require(offered == parents * size, "Frozen dictionary size")
        else:
            _require(offered <= 48 * parents, "Proposal cap")
    _require(sum(wins) <= axis["proposed"] // space[0], "More splits than searches")
    _recovery(rec, case)


def _records(s, records, case):
    seen = {}
    expected = [(m, regime) for m in case["methods"] for regime in
                (("fixed", "budget") if m in s["choices"] else ("fixed",))]
    _require(expected == [(r["row"]["method"], r["row"]["regime"]) for r in records],
             "External methods or order")
    for rec in records:
        row = rec["row"]
        method = row["method"]
        fixed = row["regime"] == "fixed"
        i = 0 if fixed else s["choices"][method]
        trials = s["trials"][method]
        last, spent = (trials[0], trials[0]) if fixed else (trials[-2], trials[-1])
        _require(row["key"] == s["key"] and row["attempt"] == i and
                 all(row[k] == trials[i][k] for k in ("validation", "best", "attempted"))
                 and row["cpu"] == last["total"]/1e9 and row["attempts"] == last["i"]+1
                 and row["spent"] == spent["total"]/1e9 and row["peak"] == last["peak"]
                 and row["cap"] == (None if fixed else s["cap"]/1e9)
                 and row["over"] == (0. if fixed else (spent["total"]-s["cap"])/1e9),
                 f"{method} decision or time accounting")
        _require(_finite(row["loss"], row["labeled"], row["auc"], row["brier"], row["reads"])
                 and min(row["loss"], row["labeled"], row["reads"]) >= 0
                 and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1
                 and row["n_test"] == case["roles"]["test"]["n"] and _valid_hash(row["test_hash"])
                 and _natural(row["depth"], row["bytes"], row["one_ns"], row["batch_ns"])
                 and row["bytes"] > 0 and (not case["real"] or row["loss"] == row["labeled"])
                 and ("shift" in row) == ("shift" in case["roles"])
                 and _finite(row.get("shift", 0)) and row.get("shift", 0) >= 0, "External metrics")
        if method in LOCAL:
            _orders(rec, case)
        pair = method, i
        if pair in seen:
            a, b = seen[pair], rec
            mutable = {"regime", "cpu", "spent", "attempts", "peak", "cap", "over"}
            _require({k: v for k, v in a["row"].items() if k not in mutable}
                     == {k: v for k, v in b["row"].items() if k not in mutable}
                     and all(a[k] == b[k] for k in a if k != "row"), "Fixed/budget disagreement")
        else:
            seen[pair] = rec
    return {pair: r for pair, r in seen.items() if pair[0] in LOCAL}


def _trace(path, trees, retained):
    examples = json.loads(path.read_bytes())
    _require([r["synthetic_index"] for r in examples] == [0, 1, 2], "Synthetic indices")
    for r in examples:
        f = r["initial"]
        _require(f == examples[0]["initial"] and _finite(f) and len(r["trees"]) == retained,
                 "Path base or length")
        for t, info in enumerate(r["trees"]):
            step, route = info["shift"], ""
            _require(info["tree"] == t and _finite(step), "Path tree")
            for j, text, cut, right, impact in info["steps"]:
                node, expr, threshold, q, jump, shift = trees[t, route]
                _require(node == j and _text(expr) == text and cut == threshold and right in (0, 1)
                         and (route or shift == step)
                         and abs(impact - .1*(right-q)*jump) <= 1e-14, "Path decision")
                step += impact
                route += "R" if right else "L"
            f += step
            _require((t, route) not in trees and abs(f-info["logit"]) <= 1.e-12, "Path logit or leaf")


def _tree_links(nodes, n_train):
    """Reconstruct preorder indices, including the implicit leaves omitted in the CSV."""
    cursor = 0
    for path, (j, n) in nodes.items():
        if not path:
            _require(n == n_train, "Root size")
        else:
            _require(path[:-1] in nodes, "Missing ancestor")
        left, right = nodes.get(path+"L"), nodes.get(path+"R")
        if left and right:
            _require(left[1] + right[1] == n, "Child sizes")
        elif left or right:
            _require((left or right)[1] <= n-8, "Short terminal sibling")
        # A missing left child consumes one preorder slot before the right subtree.
        _require(cursor == j, "Unexpected preorder index")
        cursor += 1 + int(not left)
        if not right and not left:
            cursor += 1
            while path:
                parent = path[:-1]
                if path[-1] == "L":
                    if parent + "R" in nodes:
                        break
                    cursor += 1
                path = parent


def _model(rows, rec, case, doc, bank, trace=None):
    row = rec["row"]
    method = row["method"]
    attempt = row["attempt"]
    n_train = case["roles"]["train"]["n"]
    depth, _, ridge = doc["grid"][attempt] if attempt < len(doc["grid"]) else (9, None, None)
    gamma = .05 / math.sqrt(n_train)
    counts = Counter()
    reached = {}
    max_depth = 0
    prior = -1
    best = {(r["best_tree"], r["best_node"]): r["best_rule"]
            for r in rec["recovery"] if r["best_rule"] is not None}
    for tree, part in itertools.groupby(rows, key=lambda a: int(a[2])):
        _require(prior < tree < row["best"], "Tree index")
        prior = tree
        by_path = {}
        for data in part:
            j, path = int(data[3]), data[4]
            key = tuple(map(int, data[5:10]))
            cut, mr, q, jump = float(data[10]), int(data[11]), float(data[12]), float(data[13])
            n = int(data[14])
            axis, gain, fee, shift = map(float, data[15:])
            if key not in counts:
                _check_key(key, case["eligible"])
            counts[key] += 1
            op = key[0]
            if op and method == "global-FE":
                _require(key in bank, "Out-of-bank global rule")
            if method == "ratio-local":
                _require(op in (0, 1), "Unexpected ratio-mode operation")
            if method == "forced" and not path:
                _require(op == 0 and not case["eligible"][key[1]] and cut == 0., "Forced root")
            if method == "oracle" and op:
                _require(any(_text(key) == r["truth"] for r in rec["recovery"]), "Oracle fields")
            _require(len(path) < depth and path not in by_path and not set(path)-{"L", "R"}
                     and 16 <= n <= n_train and mr in (0, 1) and 0 < q < 1
                     and _finite(cut, q, jump, axis, gain, fee, shift)
                     and min(axis, gain, fee) >= 0 and (not path or shift == 0.), "Node schema")
            if not tree:
                _require(abs(n*q-round(n*q)) < 1e-7 and 8 <= round(n*q) <= n-8,
                         "Initial uniform Hessian")
            if not (method == "forced" and not path):
                _require(gain-fee+1.e-10 >= axis and (op or gain == axis), "Winner vs axis")
            if ridge is not None:
                v = n * q * (1.-q)
                _require((ridge+gamma*v)*jump**2 <= gain+1.e-8 and
                         gain <= (ridge+(.25+gamma)*v)*jump**2 + 1.e-8, "Jump and gain")
            charge = 0. if op == 0 or method in ("oracle", "full") else .55*(ARITY[op]-1+math.log1p(48))
            if method == "scaled-fee" and charge:
                _require(0 < fee <= charge and gain > 0, "Scaled fee")
                if ridge is not None:
                    charge *= 1. - ridge*jump**2/gain
                else:
                    charge = fee
            _require(abs(charge-fee) < 1.e-9, "Fee")
            by_path[path] = j, n
            max_depth = max(max_depth, len(path)+1)
            if (tree, j) in best:
                rule = f"{_text(key)} > {cut} missing={'R' if mr else 'L'}"
                _require(best.pop((tree, j)) == rule, "Recovery rule does not match model")
            if trace:
                reached[tree, path] = j, key, cut, q, jump, shift
        _tree_links(by_path, n_train)
    _require(not best and row["depth"] == max_depth, "Missing rule or depth")
    if trace:
        _trace(trace, reached, row["best"])
    families = Counter()
    for key, n in counts.items():
        families[FAMILY[key[0]]] += n
    top = [[_text(k), n] for k, n in counts.most_common() if k[0]][:10]
    _require(dict(families) == rec["families"] and top == rec["top"], "Family or rule counts")
    keys = {_text(k) for k in counts}
    supports = {frozenset(re.findall(r"\[\d+\]", name)) for name in keys}
    for r in rec["recovery"]:
        truth = r["truth"]
        _require((truth in keys) == r["won"]
                 and (frozenset(re.findall(r"\[\d+\]", truth)) in supports) == r["fields_won"],
                 "Recovery wins")
    return sum(counts.values())


def _nodes(file, models, case, s, doc):
    expected = [pair for pair, rec in models.items() if rec["families"]]
    encountered, count = [], 0
    bank = set(map(tuple, s["bank"]))
    with gzip.open(file, "rt", encoding="utf-8", newline="") as stream:
        _require(stream.readline().rstrip("\n") == HEADER, "Node table header")
        groups = itertools.groupby(csv.reader(stream), key=lambda r: (r[0], int(r[1])))
        for pair, rows in groups:
            encountered.append(pair)
            trace = None
            if pair == ("local-4", 0) and s["key"] in TRACES:
                trace = file.parent.parent / (s["key"] + "-paths.json")
            try:
                count += _model(rows, models[pair], case, doc, bank, trace)
            except Exception as exc:
                raise ValueError(f"{pair} node ledger: {exc}") from exc
    _require(encountered == expected, "Node model order")
    return count


def run(folder=Path("results/254"), deep=False):
    """Validate all rows, with optional decompression of every retained split."""
    folder = Path(folder)
    doc = _protocol(folder)
    seal = _digest(folder / "decisions.jsonl.gz")
    _require((folder / "decisions.sha256").read_text().split() == [seal, "decisions.jsonl.gz"],
             "Decision seal")
    _require({p.name for p in (folder / "nodes").glob("*.csv.gz")}
             == {f"{k}.csv.gz" for k in doc["cases"]}, "Node inventory")
    _require({p.name for p in folder.glob("*-paths.json")} ==
             {k+"-paths.json" for k in TRACES}, "Synthetic trace inventory")
    totals = Counter()
    permutations = {}
    with gzip.open(folder / "decisions.jsonl.gz") as decisions, gzip.open(folder / "external.jsonl.gz") as external:
        for key, first, second in zip(sorted(doc["cases"]), decisions, external, strict=True):
            try:
                s, e = json.loads(first), json.loads(second)
                case = doc["cases"][key]
                _require(s["key"] == e["key"] == key and e["protocol"] == LOCK
                         and e["decision"] == seal, "Case order or seal")
                _decision(s, case, doc, permutations)
                models = _records(s, e["records"], case)
                file = folder / "nodes" / (key + ".csv.gz")
                _require(_digest(file) == e["nodes"], "Node checksum")
                n = sum(sum(r["families"].values()) for r in models.values())
                if deep or key in TRACES:
                    _require(_nodes(file, models, case, s, doc) == n, "Node totals")
                totals.update(cases=1, trials=sum(map(len, s["trials"].values())),
                              records=len(e["records"]), nodes=n, tuned=len(s["choices"]))
            except Exception as exc:
                raise ValueError(f"{key}: {exc}") from exc
    return dict(totals)
