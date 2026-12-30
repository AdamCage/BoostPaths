"""Audit 234 with Python -BS. No model, sample or numerical library is loaded.

A confirmation table suffices to check the exact tail for the direction
recorded on the proposal sample. Rebuilding that direction, the sampled
joins, fits, coalition values and hashes requires a separate replay.
"""
from functools import lru_cache
from itertools import product
from math import comb, exp, fsum, isclose, isfinite, log1p, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_scale import _protocol, _table
from research.duo157.verify import weights
from research.joint115.verify import table, archive, student, close, require
from research.lattice231.check import _phase
from research.official233.check import _registry as parent
from research.suite169.check import _hashes


CASES = ("five", "pair", "shift", "additive", "null")
SEEDS = tuple(range(234011, 234027))
MODES = ("pure", "local", "inject", "raw", "fold")
MODELS = (*MODES, "catboost", "lightgbm", "xgboost")
MEASURES = ("risk", "excess", "bayes", "observed", "error", "off", "zero",
            "native_error", "native_off", "cpu")
SUMMARY = ("n", "bits", "mapped", "splits", "pairs", "root", "root_pair", "evidence")
SLACK = 1.5 / 819


def _registry():
    parent()
    cfg = _protocol(234)
    paths = {"research/collision234/" + f for f in ("game.py", "run.py", "plan.md")}
    paths.update({"results/233/protocol.json", "results/233/manifest.json",
                  "research/official233/run.py", "research/joint115/run.py",
                  "src/boostpaths/route_alignment.py", "src/boostpaths/bit_screen.py"})
    paths.update("src/boostpaths/collision_paths/" + f + ".py" for f in
                 ("__init__", "screen", "branch", "model"))
    paths.update("src/boostpaths/lattice_paths/" + f + ".py" for f in
                 ("model", "search", "table", "integral"))
    require(cfg["files"].keys() == paths and cfg == dict(
        order=list(CASES), seeds=list(SEEDS), models=list(MODELS), cap=64, width=128,
        n=4096, valid=819, test=2048, rows=32, refs=4, players=6, files=cfg["files"]),
        "234 frozen inputs or design")
    return cfg


@lru_cache(maxsize=640)
def _fisher(a, b, c, d, direction):
    """Integer masses for the top-left cell with both margins fixed."""
    n, m, right = a+b+c+d, a+c, a+b
    if not direction or min(m, n-m, right, n-right) == 0:
        return 1.
    lo, hi = max(0, right-(n-m)), min(right, m)
    cells = range(a, hi+1) if direction > 0 else range(lo, a+1)
    return sum(comb(m, i)*comb(n-m, right-i) for i in cells) / comb(n, right)


def _screen(key, u, n):
    """Check all paired scores and bounds for joins with an ordered two-field prefix."""
    width = 24 if key[2] == "local" else 128
    require(u.keys() == set("width scores truncated fields cuts gain direction table tail passed".split())
            and u["width"] == width and len(u["scores"]) == 3 and len(u["truncated"]) == 2
            and u["scores"][0] == comb(width, 2), (key, "pair scan"))
    require(all(type(v) is int and v >= 0 for v in u["scores"]+u["truncated"]+u["table"])
            and len(u["table"]) == 4 and type(u["passed"]) is bool, (key, "screen counts"))
    # j choices for the first index given second index j. Each matching
    # bucket can supply at most 32 distinct suffixes per signature trial.
    for k in (3, 4):
        count, capped = u["scores"][k-2], u["truncated"][k-3]
        limits = [(j, comb(width-j-1, k-2)) for j in range(1, width-1)]
        require(32*capped <= count <= 160*sum(j*min(32, cap) for j, cap in limits)
                and capped <= 160*sum(j for j, cap in limits if cap > 32)
                and count+capped <= 160*comb(width, k), (key, k, "collision counts"))
    fields, cuts, sign, cells = u["fields"], u["cuts"], u["direction"], u["table"]
    k = len(fields)
    if not k:
        require(not cuts and not any(cells) and sign == u["gain"] == 0 and
                u["tail"] == 1 and not u["passed"], (key, "empty proposal"))
        return
    search = 2*n//3
    require(2 <= k <= 4 and len(cuts) == len(set(fields)) == k and u["scores"][k-2] > 0
            and all(type(v) is int and 0 <= v < 128 for v in fields)
            and all(type(v) is int and 11 <= v <= 83 for v in cuts)
            and type(sign) is int and sign in (-1, 1) and 1e-10 < u["gain"] <= search
            and sum(cells) == n-search, (key, "refined proposal or held-out margins"))
    # Direction is fixed before the holdout. Never choose the smaller of the tails.
    expected = _fisher(*cells, sign)
    require(0 <= u["tail"] <= 1 and isclose(u["tail"], expected, rel_tol=5e-11, abs_tol=5e-324)
            and u["passed"] == (expected <= .005) == (u["tail"] <= .005),
            (key, "one-sided Fisher test", sign, u["tail"], expected))


def _trace(key, r, phase):
    task, seed, model = key
    t = r["trace"][phase]
    where = (*key, phase)
    inner = phase == "inner"
    require(t.keys() == set(SUMMARY) | {"wins", "covered", "selected", "after", "screen"}
            and (t["screen"] is None) == (model == "pure")
            and (51 <= t["n"] <= 64 if inner else t["n"] == r["rounds"][3]),
            (where, "phase schema or length"))
    if t["screen"] is not None:
        _screen(where, t["screen"], 3277 if inner else 4096)
    u = t["screen"]
    passed = bool(u and u["passed"])
    k = len(u["fields"]) if u else 0
    wins = t["wins"]
    selected, covered, after, n = (t[f] for f in ("selected", "covered", "after", "n"))
    # Every continuous column has 96 quantile bins. Even 32 nodes cannot
    # contain all half-sample rows in just one bin per node. A split remains
    # feasible until all six raw levels are used, including after folding.
    require(t["bits"] == 6*n and len(wins) == 5
            and all(type(v) is int and v >= 0 for v in (*wins, selected, covered, after))
            and sum(wins) == selected <= covered <= n and (passed or not covered),
            (where, "raw depth, branch wins or field coverage"))
    if passed and model != "inject":
        require(not any(wins[7-k:]) and after == selected-wins[6-k],
                (where, "position or continuation"))
    else:
        require(selected == after == 0, (where, "unexpected joint split"))
    # 231's 'proposals' counts joint threshold searches, absent in 234.
    _phase((task, seed, "pure"), phase, dict(**{k: t[k] for k in SUMMARY}, proposals=0), n)
    if model in ("local", "fold") and selected:
        # A folded tree uses only 7-k effective bits instead of six.
        upper = 63*(n-selected) + (2**(7-k)-1)*selected
        require(t["splits"]+2*t["pairs"] <= upper+1e-8, (where, "folded leaf bound"))
    wanted = {"five": 4, "pair": 2, "shift": 4}.get(task, 0)
    hit = passed and set(u["fields"]) == set(r["cols"][:wanted])
    return dict(case=task, seed=seed, model=model, phase=phase, rounds=n, weight=r["weights"][3],
                passed=int(passed), order=k, hit=int(hit), selected=selected, root=wins[0],
                after=after, covered=covered)


def _entropy(case, bayes):
    def h(v):
        return log1p(exp(-v)) + v/(1+exp(v))

    if case in ("null", "shift"):
        close(bayes, h(0 if case == "null" else 1.5))
        return
    # The average is an integer mixture on 2048 points. For the additive
    # law enumerate the count at magnitude three as well.
    if case == "additive":
        a, b, c, limit = h(0), h(1.5), h(3.), 2048
    else:
        a, b, c, limit = h(.25), h(2.75), 0., 0
    for i in range(limit+1):
        count = (2048*(bayes-a) - i*(c-a))/(b-a)
        if 0 <= round(count) <= 2048-i and abs(count-round(count)) < 1e-8:
            return
    raise ValueError((case, "impossible Bayes risk"))


def _record(key, r):
    task, seed, model = key
    own = model in MODES
    base = set("case seed model cols trace weights rounds path_losses stages "
               "data game phi pred efficiency native_gap".split()) | set(MEASURES)
    extra = {"slack", "indices", "curves_hash", "evaluated"}
    require(r.keys() == (base if own else base | extra)
            and (r["case"], r["seed"], r["model"]) == key and type(r["seed"]) is int
            and len(r["cols"]) == len(set(r["cols"])) == 5
            and all(type(v) is int and 0 <= v < 128 for v in r["cols"]), (key, "schema"))
    _hashes(r, "game data phi pred", key)
    require(len(r["rounds"]) == len(r["weights"]) == len(r["path_losses"]) == 6
            and all(type(n) is int and 1 <= n <= 64 for n in r["rounds"])
            and all(0 <= v < float("inf") for v in r["path_losses"])
            and all(0 <= v <= 1 for v in r["weights"])
            and r["stages"] == (["search"]*6+["refit"]*6 if model == "catboost" else []),
            (key, "six paths or refit stages"))
    close(fsum(r["weights"]), 1.)
    for actual, expected in zip(r["weights"], weights(r["path_losses"], SLACK), strict=True):
        close(actual, expected)
    require(all(isfinite(r[k]) and r[k] >= (-1e-10 if k == "excess" else 0.)
                for k in MEASURES if not k.startswith("native"))
            and 0 <= r["efficiency"] <= 1e-8 and r["off"] <= r["error"]+1e-12,
            (key, "scores or six-player game"))
    close(r["risk"]-r["bayes"], r["excess"])
    _entropy(task, r["bayes"])
    # Sign flips with odd cardinality share the difference among 1, 3 or
    # 5 coordinates. Every exact term is an integer multiple of one sixth.
    require(r["zero"] <= {"null": 0., "shift": 3., "additive": 6.}.get(task, 5.5)+1e-12
            and abs(r["zero"]*768-round(r["zero"]*768)) < 1e-8, (key, "null predictor"))
    if not own:
        _hashes(r, "curves_hash", key)
        require(r["trace"] is None and r["indices"] == list(range(6)) and r["slack"] == SLACK
                and all(type(n) is int and a <= n <= 64
                        for a, n in zip(r["rounds"], r["evaluated"], strict=True))
                and all(r[k] is None for k in ("native_off", "native_error", "native_gap")),
                (key, "library prefix or native fields"))
        return []
    require(r["trace"].keys() == {"inner", "full"} and 0 <= r["native_gap"] <= 1e-8
            and 0 <= r["native_off"] <= r["native_error"]+1e-12 < float("inf")
            and r["native_error"] >= 0, (key, "native game"))
    return [_trace(key, r, phase) for phase in ("inner", "full")]


def _coupling(key, rows):
    pure = rows["pure"]
    require(all(all(r[f] == pure[f] for f in ("cols", "data", "game", "zero", "bayes"))
                for r in rows.values()), (key, "unpaired sample or game"))
    for phase in ("inner", "full"):
        local, wide = [rows[m]["trace"][phase]["screen"] for m in ("local", "inject")]
        require(all(rows[m]["trace"][phase]["screen"] == wide for m in ("raw", "fold")),
                (key, phase, "different wide proposals"))
        # Same permutation prefix, train rows, signatures and confirmation rows.
        for f in ("scores", "truncated"):
            require(all(a <= b for a, b in zip(local[f], wide[f], strict=True)),
                    (key, phase, f, "local counts exceed global"))
        if local["fields"] and wide["fields"]:
            require(sum(local["table"][::2]) == sum(wide["table"][::2]),
                    (key, phase, "different confirmation margins"))
            if (local["fields"], local["cuts"]) == (wide["fields"], wide["cuts"]):
                require(all(local[f] == wide[f] for f in ("direction", "gain", "table", "tail")),
                        (key, phase, "same proposal but different confirmation"))
    for m in MODES[1:]:
        r = rows[m]
        for f in ("path_losses", "rounds"):
            require(r[f][:3]+r[f][4:] == pure[f][:3]+pure[f][4:], (key, m, f, "shared paths"))
        unchanged = True
        for phase in ("inner", "full"):
            a, b = r["trace"][phase], pure["trace"][phase]
            changed = a["screen"]["passed"] if m == "inject" else a["selected"] > 0
            unchanged &= not changed
            if not changed and (phase == "inner" or a["n"] == b["n"]):
                require(all(a[f] == b[f] for f in SUMMARY), (key, m, phase, "control trajectory"))
            if not changed and phase == "inner":
                require(all(r[f] == pure[f] for f in ("path_losses", "rounds", "weights")),
                        (key, m, "unchanged validation"))
        if unchanged:
            require(all(v == pure[k] for k, v in r.items() if k not in ("model", "cpu", "trace")),
                    (key, m, "control output"))


def _tables(data, choices):
    means = []
    for case, model in product(CASES, MODELS):
        rows = [data[case, s, model] for s in SEEDS]
        means.append(dict(case=case, model=model, **{
            k: None if rows[0][k] is None else mean(r[k] for r in rows) for k in MEASURES}))
    _table(234, "means", "case model", means)
    _table(234, "choices", "case seed model phase", choices)
    critical = student(15, 1.-.025/14)/sqrt(16)
    expected = {}
    for case, metric, rival in product(CASES, ("risk", "error"), MODELS):
        if rival == "fold":
            continue
        d = [data[case, s, "fold"][metric]-data[case, s, rival][metric] for s in SEEDS]
        center, width = mean(d), critical*stdev(d)
        expected[case, metric, rival] = dict(case=case, metric=metric, rival=rival, delta=center,
            low=center-width, high=center+width, wins=sum(x < -1e-12 for x in d),
            losses=sum(x > 1e-12 for x in d))
    effects = list(expected.values())
    for row in table(234, "effects", len(effects)):
        k = row["case"], row["metric"], row["rival"]
        require(k in expected, (k, "unexpected or repeated contrast"))
        ref = expected.pop(k)
        require(row.keys() == ref.keys(), (k, "comparison columns"))
        for f, v in ref.items():
            if isinstance(v, float):
                tol = 2e-15 + (0. if f == "delta" else 1e-10*(ref["high"]-ref["low"]))
                ok = isclose(float(row[f]), v, abs_tol=tol, rel_tol=8e-12)
            else:
                ok = row[f] == str(v)
            require(ok, (k, f, v, row[f]))
    require(not expected, "234 incomplete contrasts")
    return means, effects


def check_runs():
    """Check the protocol, 640 fits and three CSVs without recomputing predictions."""
    _registry()
    data, choices = {}, []
    for (s, c, m), row in zip(product(SEEDS, CASES, MODELS), archive(234, 640), strict=True):
        key = c, s, m
        choices.extend(_record(key, row))
        data[key] = row
    for c, s in product(CASES, SEEDS):
        _coupling((c, s), {m: data[c, s, m] for m in MODELS})
    require(len(choices) == 800 and len({r["data"] for r in data.values()}) == 80
            and len({r["game"] for r in data.values()}) == 80 and all(
                len({tuple(data[c, s, "pure"]["cols"]) for c in CASES}) == 1 for s in SEEDS),
            "234 game and sample counts or shared signals")
    means, effects = _tables(data, choices)
    primary = [r for r in effects if r["case"] == "five" and r["rival"] in ("pure", *MODELS[5:])]
    require(len(primary) == 8, "234 primary criteria")
    print("234 verified 640 runs, 800 phases, 40 means, 70 effects and",
          sum(r["order"] > 0 for r in choices), "nonempty directional tests including repeats.")
    print("234 five negative adjusted upper bounds against pure and libraries:",
          sum(r["high"] < 0 for r in primary), "of 8.")
    return means, effects, choices


if __name__ == "__main__":
    check_runs()
