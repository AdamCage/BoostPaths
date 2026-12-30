"""Verify the synthetic 236 journal and law means with Python -BS.

The archive permits checking the confirmation decisions, consistency of the
quantile designs, known population losses, attribution constraints and paired
outputs. Regenerating samples, predictions and individual games requires replay.
"""
from itertools import combinations, product
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.collision234 import check as collision
from research.conditional235 import check as previous
from research.confirm143.check_scale import _protocol, _table
from research.feasible236 import check as shared
from research.joint115.verify import RESULTS, require
from research.lattice231.check import _phase as lattice
from research.suite169.check import _hashes


SEEDS = tuple(range(236011, 236027))
LAWS = ("center", "right", "left", "random", "additive", "null")
MODES = ("conditional", "repair", "contrast", "multi")
MEASURES = ("risk", "excess", "bayes", "observed", "error", "off", "native_error",
            "native_off", "inner_hit", "hit", "accepted", "selected", "cpu")
PHASES = ("inner", "full")
N, VALID, WIDTH = 4096, 819, 128
# Disagreements between 32 queries and four references on one binary sign.
MISMATCH = {a*(4-b)+(32-a)*b for a in range(33) for b in range(5)}
TWO = {a+b for a, b in product(MISMATCH, repeat=2)}
FOUR = {a+b for a, b in product(TWO, repeat=2)}


def _record(key, r):
    law, seed, mode = key
    fields = set("law seed model weights rounds cols cuts trace data pred game phi "
                 "zero efficiency native_gap".split()) | set(MEASURES)
    require(r.keys() == fields and (r["law"], r["seed"], r["model"]) == key
            and type(r["seed"]) is int and r["trace"].keys() == set(PHASES),
            (key, "synthetic job order or schema"))
    _hashes(r, "game data phi pred", key)
    cols, cuts = r["cols"], r["cuts"]
    require(len(set(cols)) == len(cols) == 5 and all(type(j) is int and 0 <= j < WIDTH for j in cols)
            and len(cuts) == 4 and all(type(c) is float and -.65 <= c <= .65 for c in cuts),
            (key, "true fields and cuts"))
    if law != "random":
        require(cuts == [{"right": .45, "left": -.45}.get(law, 0.)]*4, (key, "threshold law"))
    require(len(r["weights"]) == len(r["rounds"]) == 6
            and all(type(i) is int and 1 <= i <= 64 for i in r["rounds"])
            and all(type(w) in (float, int) and 0 <= w <= 1 for w in r["weights"])
            and abs(fsum(r["weights"])-1.) <= 1e-12, (key, "ensemble lengths or weights"))
    require(all(type(r[k]) in (int, float) and isfinite(r[k])
                and r[k] >= (-1e-10 if k == "excess" else 0.)
                for k in (*MEASURES, "efficiency", "zero", "native_gap"))
            and all(type(r[k]) is int for k in ("inner_hit", "hit", "accepted", "selected"))
            and r["cpu"] > 0 and isclose(r["excess"], r["risk"]-r["bayes"], abs_tol=1e-14, rel_tol=0.)
            and r["efficiency"] <= 1e-8 and r["native_gap"] <= 1e-8
            and r["off"] <= r["error"]+1e-12 and r["native_off"] <= r["native_error"]+1e-12,
            (key, "finite losses, excess, timing or game"))
    # All four parity laws have |logit| = 1.5, as in 234's shift case.
    # The additive case has a mixture of entropies at 0, 1.5 and 3.
    collision._entropy(law if law in ("null", "additive") else "shift", r["bayes"])
    # Each query's product contributions have the same sign across references,
    # so their L1 norm counts sign disagreements. For additive terms this holds
    # separately for each field. All these multiples of 1/128 are exact.
    if law == "null":
        legal = r["zero"] == 0.
    elif law == "additive":
        legal = r["zero"]*128/1.5 in FOUR
    else:
        legal = r["zero"]*128/3 in MISMATCH
    require(legal, (key, "impossible true-game norm"))


def _design(key, screen, test, n):
    require(screen["width"] == WIDTH and all(11 <= c <= 83 for c in screen["cuts"]),
            (key, "quantile grid"))
    if key[2] == "conditional":
        previous._screen(key, screen, n, WIDTH)
        require(screen["scores"][0] == WIDTH*(WIDTH-1)//2, (key, "median-grid pairs"))
        return
    # In 96 bins there are 73 admissible cuts, including the current one.
    # Every refinement tests its anchor plus 72 alternatives per coordinate
    # in either one sweep or two, depending on first-sweep changes.
    counts = screen["refined"]
    first = sum(k*v for k, v in enumerate(counts, 2))
    sweeps = {2*a + 3*b + 4*c for a, b, c in product(*(range(v+1) for v in counts))}
    require(screen["probes"]-sum(counts) in {72*(first+s) for s in sweeps},
            (key, "threshold search count"))
    if not screen["fields"]:
        return
    # The search and confirmation parts cover the whole phase. Each marginal
    # left count therefore equals the rank defining that empirical quantile.
    joined = [a+b for a, b in zip(screen["fit_counts"], test["counts"], strict=True)]
    for pos, cut in enumerate(screen["cuts"]):
        mask = 1 << (len(screen["cuts"])-1-pos)
        left = sum(v for i, v in enumerate(joined) if not i & mask)
        require(left == (n*(cut+1)+95)//96, (key, "quantile rank", pos, cut, left))


def _phases(key, r, traces):
    law, seed, mode = key
    info = dict(retained=N, n_valid=VALID, features=WIDTH, weights=r["weights"])
    for phase in PHASES:
        where = (*key, phase)
        tally = r["trace"][phase]
        screen, test = tally["screen"], tally["conditional"]
        inner = phase == "inner"
        # Checks the directional association, conditional exact test and
        # the proposal likelihood and feasibility for the three new modes.
        choice = shared._phase(key, phase, info, tally, traces)
        _design(where, screen, test, N-VALID if inner else N)
        count = tally["n"]
        require((max(51, r["rounds"][3]) <= count <= 64 if inner else count == r["rounds"][3])
                and tally["bits"] == 6*count, (where, "growth length or raw depth"))
        lattice((law, seed, "pure"), phase, dict(previous._summary(tally), proposals=0), count)
        if choice["accepted"]:
            require(tally["after"] == tally["selected"]-tally["wins"][6-choice["k"]],
                    (where, "remaining raw tests"))
        hit = (law not in ("additive", "null") and choice["accepted"]
               and sorted(screen["fields"]) == sorted(r["cols"][:4]))
        require(r["inner_hit" if inner else "hit"] == int(hit), (where, "support recovery"))
        if not inner:
            require((r["accepted"], r["selected"]) == (choice["accepted"], choice["selected"]),
                    (where, "full acceptance and actual uses"))


def _group(key, rows):
    traces = {m: rows[m]["trace"] for m in MODES}
    for mode, r in rows.items():
        _phases((*key, mode), r, traces)
    shared._margins(key, traces)
    base = rows["conditional"]
    for r in rows.values():
        require(all(r[k] == base[k] for k in ("data", "game", "cols", "cuts", "bayes", "zero"))
                and all(r["rounds"][j] == base["rounds"][j] for j in (0, 1, 2, 4, 5)),
                (key, "different sample, truth, game or common trajectory"))
    for m, ref in combinations(MODES, 2):
        a, b = rows[m], rows[ref]
        identical = True
        for phase in PHASES:
            u, v = traces[m][phase], traces[ref][phase]
            same = shared._rule(u) == shared._rule(v)
            if not same and (u["selected"] or v["selected"]):
                identical = False
                continue
            if phase == "inner":
                require(a["rounds"] == b["rounds"] and a["weights"] == b["weights"],
                        (key, m, ref, "identical validation path"))
            elif u["n"] != v["n"]:
                continue
            require(previous._summary(u) == previous._summary(v),
                    (key, m, ref, phase, "different growth"))
            if same:
                require(all(u[k] == v[k] for k in ("wins", "covered", "selected", "after")),
                        (key, m, ref, phase, "different usage"))
        if identical:
            require(all(a[k] == b[k] for k in ("pred", "phi", "risk", "observed", "error", "off",
                                                "native_error", "native_off", "efficiency", "native_gap")),
                    (key, m, ref, "different outputs for identical paths"))


def _common_features(seed, records):
    """The six laws change responses but retain the same X and A/B permutations."""
    rows = [records[law, seed, m] for law, m in product(LAWS, MODES)]
    require(len({tuple(r["cols"]) for r in rows}) == 1, (seed, "different signal positions"))
    for phase in PHASES:
        n = N-VALID if phase == "inner" else N
        observed = {}
        for r in rows:
            tally = r["trace"][phase]
            screen, counts = tally["screen"], tally["conditional"]["counts"]
            for pos, (j, cut) in enumerate(zip(screen["fields"], screen["cuts"], strict=True)):
                mask = 1 << (len(screen["cuts"])-1-pos)
                left = sum(v for i, v in enumerate(counts) if not i & mask)
                observed.setdefault(j, []).append(((n*(cut+1)+95)//96, left))
        # Left counts must be nondecreasing in both A and B. Repeated
        # thresholds must have exactly the same design under every law.
        for j, points in observed.items():
            points.sort()
            require(all(0 <= v-u <= b-a for (a, u), (b, v) in zip(points, points[1:])),
                    (seed, phase, j, "inconsistent design across laws"))


def check_truth():
    """Audit the six laws separately, preserving the pairing within each seed."""
    cfg = _protocol(236)
    require(cfg["modes"] == list(MODES) and cfg["position"] == 3 and cfg["alpha"] == .005
            and {"research/feasible236/truth.py", "research/collision234/game.py",
                 "research/feasible236/plan.md"} <= cfg["files"].keys(),
            "236 missing synthetic sources or protocol")
    lines = (RESULTS/"236/synthetic.jsonl").read_bytes().splitlines()
    require(len(lines) == 384, "236 synthetic count")
    records = {}
    grid = product(SEEDS, LAWS, MODES)
    for (s, law, m), row in zip(grid, map(json.loads, lines), strict=True):
        key = law, s, m
        _record(key, row)
        records[key] = row
    for s in SEEDS:
        _common_features(s, records)
        for law in LAWS:
            _group((law, s), {m: records[law, s, m] for m in MODES})
    for field in ("data", "game"):
        require(len({r[field] for r in records.values()}) == 96, (field, "reused synthetic design"))
    means = [dict(law=law, model=m, **{k: mean(records[law, s, m][k] for s in SEEDS)
                                      for k in MEASURES}) for law, m in product(LAWS, MODES)]
    _table(236, "laws", "law model", means)
    print("236 verified 384 synthetic fits, 768 phases, 96 paired designs and 24 law means.")
    return means


if __name__ == "__main__":
    check_truth()
