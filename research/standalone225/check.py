"""Independent audit of 225 using Python -BS.

Reconstruct the four leaf logits, all three risks, the exact six-player
coalition games and the permutation estimates. Raw arrays, training grids
and prediction digests are reproduced separately by the frozen --replay.
"""
from hashlib import sha256
from math import comb, exp, isfinite, log, log1p
from pathlib import Path
from statistics import mean, stdev
from struct import pack
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, close, require, student
from research.switch222 import check as old


PLAN = "e1e7afa343f72e930b07819c74890c561f55aac08f1a7c7e067f0519c35cb59c"
METRICS = ("risk", "observed", "error", "exact", "approximation", "off", "exact_off")
EDGES = [[(i, i | 1 << j, 1/(6*comb(5, i.bit_count()))) for i in range(64) if not i >> j & 1]
         for j in range(6)]


def _leaves(row, original):
    case, seed = row["case"], row["seed"]
    key = case, seed
    require(all(row[k] == original[k] for k in ("data", "game", "weight", "bayes", "zero", "noise"))
            and row["valid"] == original["info"]["loss"]
            and tuple(row["fields"]) == old.COLUMNS[case][seed-old.SEEDS[0]]
            and all(len(row[k]) == 64 and len(bytes.fromhex(row[k])) == 32 for k in ("pred", "phi")),
            (key, "source or digest"))
    require(len(row["before"]) == 6, (key, "threshold count"))
    for v, c, (a, b) in zip(row["before"], row["after"], row["neighbors"], strict=True):
        # The lower-indexed cut wins on an exact tie.
        require(isfinite(v) and isfinite(c) and (a is None or a < c and abs(c-v) < abs(a-v))
                and (b is None or c < b and abs(c-v) <= abs(b-v)), (key, "nearest grid cut"))
    require(len(row["train"]) == 4 and sum(row["train"]) == 5120, (key, "leaf sizes"))
    for n, k, f in zip(row["train"], row["ones"], row["logits"], strict=True):
        require(type(n) is type(k) is int and 0 <= k <= n, (key, "training counts"))
        close(f, log((k+1)/(n-k+1)))
    cells = {}
    risk = observed = bayes = 0.
    allowed = {14} if case == "silent" else {1, 29}
    for leaf, target, n, k in row["test"]:
        code = leaf, round(target*10)
        require(type(leaf) is int and 0 <= leaf <= 3 and abs(code[1]) in allowed
                and abs(code[1]/10-target) < 1e-12 and code not in cells
                and type(n) is type(k) is int and n > 0 and 0 <= k <= n, (key, "test cells"))
        cells[code] = n
        f = row["logits"][leaf]
        p = 1/(1+exp(-target))
        risk += n*(log1p(exp(f))-p*f)
        observed += n*log1p(exp(f))-k*f
        bayes += n*(log1p(exp(target))-p*target)
    require(sum(cells.values()) == 4096 and risk >= bayes-1e-9, (key, "test size or risk"))
    for k, v in (("risk", risk), ("observed", observed), ("bayes", bayes)):
        close(row[k], v/4096)
    return cells


def _contributions(table, endpoints, orders):
    """Average attributions separately over four references, then score per row."""
    out, approx = [], []
    for x in endpoints[4:]:
        exact, phi = [0.]*6, [0.]*6
        for anchor, perms in zip(endpoints[:4], orders, strict=True):
            game = [table[(x & mask) | (anchor & ~mask)] for mask in range(64)]
            for j, edges in enumerate(EDGES):
                exact[j] += sum((game[b]-game[a])*w for a, b, w in edges)/4
            for order in perms:
                mask = 0
                for j in order:
                    other = mask | 1 << j
                    phi[j] += game[other]-game[mask]
                    mask = other
        out.append(exact)
        approx.append([z/64 for z in phi])
        change = table[x]-mean(table[a] for a in endpoints[:4])
        close(sum(exact), change)
        close(sum(approx[-1]), change)
    return out, approx


def _game(row, rule, cells):
    key = row["case"], row["seed"]
    fields = row["fields"]
    lookup = {field: j for j, field in enumerate(fields)}
    # All selected trees in 222 use precisely the six active fields. Dropping
    # the 18 dummy players preserves exact values and each permutation path.
    require(set(rule["columns"]) == set(fields[:4]) and
            {rule[k]["column"] for k in ("left", "right")} == set(fields[4:]), (key, "support"))
    truth, ids = [], []
    for mask in range(64):
        u = (-1)**((mask & 15).bit_count())
        expert = 4 if u == 1 else 5
        truth.append((0 if key[0] == "silent" else 1.5*u) + 1.4*(2*((mask >> expert) & 1)-1))
        left = u*rule["orientation"] > 0
        sign = rule["left" if left else "right"]
        bit = mask >> lookup[sign["column"]] & 1
        ids.append(2*int(left) + int(bool(bit) == (sign["direction"] > 0)))
    inputs = row["inputs"]
    orders = inputs["orders"]
    require(len(orders) == 4 and all(len(p) == 16 and p[8:] == [v[::-1] for v in p[:8]] and
            all(sorted(o) == list(range(6)) for o in p) for p in orders), (key, "orders"))
    raw, estimated = inputs["truth"], inputs["fitted"]
    require(len(raw) == len(estimated) == 36 and all(len(x) == 6 and
            all(type(b) is int and b in (0, 1) for b in x) for x in raw+estimated), (key, "signs"))
    for index, col in enumerate([*rule["columns"], rule["left"]["column"], rule["right"]["column"]]):
        j = lookup[col]
        require(all(a[j] == b[j] or row["after"][index]*(a[j]-b[j]) > 0
                    for a, b in zip(raw, estimated)), (key, "threshold direction"))
    a, b = [[sum(bit << i for i, bit in enumerate(v)) for v in group] for group in (raw, estimated)]
    for i, j in zip(a[4:], b[4:]):
        cell = ids[j], round(10*truth[i])
        cells[cell] -= 1
        require(cells[cell] >= 0, (key, "test row mismatch"))
    goal, pilot = _contributions(truth, a, orders)
    exact, phi = _contributions([row["logits"][i] for i in ids], b, orders)
    for k, x, y in (("zero", goal, [[0.]*6]*32), ("noise", pilot, goal), ("error", phi, goal),
                    ("exact", exact, goal), ("approximation", phi, exact)):
        close(row[k], sum(abs(i-j) for u, v in zip(x, y) for i, j in zip(u, v))/32)
    require(row["off"] == row["exact_off"] == 0, (key, "inactive field"))
    digest = sha256(str(((32, 24), "<f8")).encode())
    for vector in phi:
        full = [0.]*24
        for j, v in zip(fields, vector):
            full[j] = v
        digest.update(pack("<24d", *full))
    require(digest.hexdigest() == row["phi"], (key, "permutation attribution digest"))


def check225():
    require(_sha(225) == PLAN, "225 protocol")
    cfg = _protocol(225)
    old._settings()
    previous = old._records()
    selected = {(case, seed): r for (case, seed, m), r in previous.items() if m == "switch" and r["kept"]}
    require(cfg["selected"] == list(map(list, selected)) and tuple(cfg["order"]) == old.CASES
            and tuple(cfg["seeds"]) == old.SEEDS and tuple(cfg["metrics"]) == METRICS
            and cfg["bins"] == 96 and cfg["profiles"] == ["tree", "switch"], "225 coverage")
    points, counts, effects = [], [], []
    rows = archive(225, len(selected))
    for (case, seed), row in zip(selected, rows, strict=True):
        require((row["case"], row["seed"]) == (case, seed), "225 journal order")
        ref = selected[case, seed]
        cells = _leaves(row, ref)
        _game(row, ref["info"]["refit"], cells)
        for model, r in (("tree", row), ("switch", ref)):
            points.append(dict(case=case, seed=seed, model=model, **{k: r[k] for k in METRICS}))
    for case in old.CASES:
        matched = [r for r in rows if r["case"] == case]
        n = len(matched)
        counts.append(dict(case=case, runs=16, selected=n))
        require(n == (0 if case == "axis" else 16), (case, "unexpected coverage"))
        if not n:
            continue
        for metric in METRICS:
            x = [r[metric] for r in matched]
            y = [selected[case, r["seed"]][metric] for r in matched]
            d = [a-b for a, b in zip(x, y)]
            half = student(n-1, .975)*stdev(d)/n**.5
            effects.append(dict(case=case, metric=metric, n=n, tree=mean(x), switch=mean(y),
                                delta=mean(d), low=mean(d)-half, high=mean(d)+half,
                                wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d)))
    _table(225, "tasks", "case seed model", points)
    _table(225, "means", "case", counts)
    _table(225, "effects", "case metric", effects)
    print("225 verified 32 selected trees, 4096 endpoint pairs, 64 model rows and 14 contrasts.")


if __name__ == "__main__":
    check225()
