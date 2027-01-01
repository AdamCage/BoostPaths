"""Audit public 263/264 ledgers and all nine 264 tables using only the standard library.

The logs expose fold metrics, attribution totals and weight hashes. They allow
checks of aggregation and weight agreement without disclosing unit membership.
"""
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median
from struct import pack
import unittest


ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "264"
TABLES = ("summary", "folds", "games", "by_task", "paired", "resources",
          "calibration", "growth", "mechanism")
LIBS = ("catboost", "lightgbm", "xgboost")
UNEQUAL = ("circor", "musk")
EQUAL = ("mice", "parkinson")
REPEATED = UNEQUAL + EQUAL
TEMPORAL = ("gas", "ttc", "shelter")
SINGLE = ("icu", "trans") + TEMPORAL
PANELS = dict(all=REPEATED+SINGLE, repeated=REPEATED, variable=UNEQUAL,
              equal=EQUAL, singleton=SINGLE, grouped=REPEATED+("icu", "trans"), temporal=TEMPORAL)
QUALITY = ("loss", "brier", "auc")
GAME = ("mass90", "fixed10", "free10", "active", "relative", "residual")
CREDITS = (*GAME, *("exact_"+k for k in GAME))
METRICS = (*QUALITY, *("row_"+k for k in QUALITY), *CREDITS)
EXTRA = ("pooled_loss", "equal_block_loss", "series9", "series10")


def ledger(year, name):
    rows = {}
    with (ROOT / str(year) / (name+".jsonl")).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = tuple(row["key"])
            if key in rows:
                raise AssertionError(f"Duplicate {key} in {year}/{name}")
            rows[key] = row
    return rows


def table(name, *keys):
    with (OUT / (name+".csv")).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    data = {tuple(int(r[k]) if k in ("fold", "half") else r[k] for k in keys): r for r in rows}
    if len(data) != len(rows):
        raise AssertionError(f"Duplicate key in {name}")
    return data


def sources(task):
    # Explicitly assign score sources. Explanations have a separate reuse rule.
    old, new = (263, "weave", "weave"), (264, "cohort", "cohort")
    uses = dict(cohort=new, weave=old, weave_bare=(263, "weave", "bare"),
                bare=(264, "cohort", "bare"), balanced=old, row_local=new)
    uses["global"] = (264, "global", "global") if task in REPEATED else new
    if task in UNEQUAL:
        for m in ("balanced", "row_local"):
            uses[m] = (264, m, m)
    for lib in LIBS:
        uses["row_"+lib] = (263, lib, lib)
        uses[lib] = (264 if task in UNEQUAL else 263, lib, lib)
    return uses


def ones(n):
    # Hash of the protocol's length-n little-endian binary64 vector of unit weights.
    return sha256(str(((n,), "<f8")).encode("ascii") + pack("<d", 1.)*n).hexdigest()


def average(values, weights=None):
    x = list(values)
    if None in x:
        return None
    w = weights if weights is not None else [1]*len(x)
    return fsum(a*b for a, b in zip(x, w, strict=True))/sum(w)


def explanation(g, p):
    if g is None:
        return dict.fromkeys(GAME)
    return dict(mass90=g["size"]/p/32, fixed10=g["fixed10"]/32, free10=g["free10"]/32,
                active=g["active"]/32, residual=g["residual"],
                relative=g["residual"]/g["gap"] if g["gap"] > 1.e-10 else 1.)


@unittest.skipUnless((OUT/"evaluations.jsonl").is_file() and
                     all((OUT/(name+".csv")).is_file() for name in TABLES),
                     "Awaiting study 264 evaluations and tables")
class TestCohortArithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((ROOT/"263/sources.json").read_bytes())["meta"]
        cls.evals = {yr: ledger(yr, "evaluations") for yr in (263, 264)}
        cls.fits = {yr: ledger(yr, "validation") for yr in (263, 264)}
        cls.tasks = {}
        cls.scores = {}
        for t in PANELS["all"]:
            for m, (yr, arm, variant) in sources(t).items():
                folds = []
                for j, info in enumerate(cls.meta[t]):
                    item = cls.evals[yr][t, j, arm]["results"][variant]
                    score = item["score"]
                    p = info["width"]
                    game = item["game"] if m in ("cohort", "weave", *LIBS) else None
                    if m == "cohort" and t in SINGLE:
                        game = cls.evals[263][t, j, "weave"]["results"]["weave"]["game"]
                    exact = game if game is None or p <= 10 else game["exact_display"]
                    record = {k: score.get(k) for k in (*METRICS, *EXTRA)}
                    record.update(explanation(game, p))
                    record.update({"exact_"+k: v for k, v in explanation(exact, p).items()})
                    if t == "gas":
                        record.update({"series"+k: v for k, v in score["series_loss"].items()})
                    cls.scores[t, j, m] = score, game, record
                    folds.append(record)
                weights = [d["units" if t in REPEATED else "n"][2] for d in cls.meta[t]]
                cls.tasks[t, m] = {k: average((r[k] for r in folds),
                                              weights if k in (*QUALITY, "pooled_loss") else None)
                                    for k in (*METRICS, *EXTRA)}
                cls.tasks[t, m].update(units=sum(weights), rows=sum(d["n"][2] for d in cls.meta[t]))

    def verify(self, row, **fields):
        for k, v in fields.items():
            if v is None or isinstance(v, str):
                self.assertEqual(row[k], "" if v is None else v, (k, row))
            else:
                self.assertTrue(isclose(float(row[k]), v, abs_tol=2.e-13, rel_tol=2.e-13), (k, v, row))

    def test_replication_and_reuse(self):
        expected = set()
        for t, panels in self.meta.items():
            methods = {arm for year, arm, _ in sources(t).values() if year == 264}
            if t in REPEATED:
                methods.add("replica")
            for j in range(len(panels)):
                prev = self.evals[263][t, j, "weave"]
                for m in methods:
                    expected.add((t, j, m))
                    item = self.evals[264][t, j, m]
                    for field in ("queries", "distinct_ids"):
                        self.assertEqual(item[field], prev[field])
                    self.assertEqual(set(item["results"]), {m, "bare"} if m == "cohort" else {m})
                    for name, result in item["results"].items():
                        self.assertEqual(result["game"] is not None,
                                         name in ("cohort", *LIBS) and t in REPEATED)
                        if m == "replica" or t in SINGLE:
                            ref = "bare" if name == "bare" else "weave"
                            self.assertEqual(result["score"], prev["results"][ref]["score"])
        self.assertEqual(len(expected), 75)
        self.assertEqual(set(self.evals[264]), expected)
        self.assertEqual(set(self.fits[264]), expected)

    def test_score_sources_and_games(self):
        folds = table("folds", "task", "fold", "method")
        games = table("games", "task", "fold", "method")
        by_task = table("by_task", "task", "method")
        self.assertEqual((len(folds), len(games), len(by_task)), (273, 105, 117))
        for (t, j, m), (score, g, record) in self.scores.items():
            yr, arm, variant = sources(t)[m]
            info = self.meta[t][j]
            n = info["n"][2]
            u = info["units"][2] if t in REPEATED else n
            self.assertEqual((score["rows"], score["units"]), (n, u))
            self.verify(folds[t, j, m], source=yr, arm=arm, variant=variant, rows=n, units=u, **record)
            if m in ("cohort", "weave", *LIBS):
                ref = self.evals[263][t, j, "weave"]
                self.assertEqual(self.evals[yr][t, j, arm]["queries"], ref["queries"])
                self.assertEqual(g["design"], ref["results"]["weave"]["game"]["design"])
                p = info["width"]
                if m in ("cohort", "weave") and p > 10:
                    self.assertEqual(g["exact_display"]["design"], g["design"])
                source = 263 if t in SINGLE else yr
                self.verify(games[t, j, m], source=source, fields=p, error=g["error"],
                            kind="exact" if p <= 10 else "sample", mae=g["mae"], cross=g["cross"],
                            **{k: record[k] for k in CREDITS})
        self.assertEqual(sum(r["source"] == "264" for r in games.values()), 30)
        for key, values in self.tasks.items():
            self.verify(by_task[key], **values)

    def test_panel_means_signs_holm_and_deletions(self):
        summary = table("summary", "panel", "method")
        pairs = table("paired", "panel", "metric", "rival")
        self.assertEqual((len(summary), len(pairs)), (91, 168))
        for panel, tasks in PANELS.items():
            for m in sources(tasks[0]):
                self.verify(summary[panel, m], tasks=len(tasks),
                            **{k: average(self.tasks[t, m][k] for t in tasks) for k in METRICS})
            for metric in ("loss", "row_loss"):
                ps = {}
                for m in set(sources(tasks[0])) - {"cohort"}:
                    d = [self.tasks[t, "cohort"][metric]-self.tasks[t, m][metric] for t in tasks]
                    wins = sum(v < -1.e-12 for v in d)
                    losses = sum(v > 1.e-12 for v in d)
                    signs = list(product((-1, 1), repeat=wins+losses))
                    ps[m] = sum(abs(sum(s)) >= abs(wins-losses) for s in signs)/len(signs)
                    row = pairs[panel, metric, m]
                    self.verify(row, delta=average(d), median=median(d), wins=wins, losses=losses,
                                ties=len(d)-wins-losses, p=ps[m])
                    for n in (1, 2):
                        kept = [average(v) for v in combinations(d, len(d)-n) if v]
                        self.verify(row, **{f"low{n}": min(kept, default=None),
                                            f"high{n}": max(kept, default=None)})
                for m in ps:
                    holm = None
                    if m in LIBS and (panel, metric) == ("all", "loss"):
                        # Equivalent closed testing with all Bonferroni intersections.
                        holm = min(1., max(n*min(ps[x] for x in group) for n in (1, 2, 3)
                                           for group in combinations(LIBS, n) if m in group))
                    self.verify(pairs[panel, metric, m], holm3=holm)

    def test_validation_weights_and_resource_counts(self):
        work = table("resources", "task", "fold", "method")
        calibration = table("calibration", "task", "fold", "method", "half")
        self.assertEqual((len(work), len(calibration)), (75, 264))
        shared = {}
        for key, row in self.fits[264].items():
            t, j, m = key
            info = self.meta[t][j]
            old = self.fits[263][t, j, "weave"]["fit"]
            fit = row["fit"]
            self.assertEqual(fit["fold"], old["fold"])
            if m not in LIBS:
                self.assertEqual(fit["dictionary"], old["dictionary"])
                self.assertEqual(fit["training"], old["training"])
            if m == "replica" or t in SINGLE:
                self.assertEqual(fit["outputs"], old["outputs"])
                for a, b in zip(fit["structure"], old["structure"], strict=True):
                    self.assertEqual(a["parent_levels"], b["levels"])
            halves = fit.get("traces", fit.get("halves"))
            paths = [p for h in halves for p in h["paths"]]
            self.assertEqual(len(paths), 12)
            kept = [p["kept"] for p in paths]
            deployed = sum(kept) if m in LIBS else sum(map(max, zip(kept[:6], kept[6:])))
            self.verify(work.pop(key), cpu=row["cpu"]/1.e9, deployed=deployed, retained_both=sum(kept),
                        evaluated=sum(len(p["curve"]) for p in paths),
                        cap_hits=sum(len(p["curve"]) == 1536 for p in paths))
            weighted = t in UNEQUAL and m not in ("row_local", "replica")
            for side, h in enumerate(halves):
                other = halves[1-side]
                prev = old["halves"][side]
                for k in ("calibrate", "stop", "groups"):
                    self.assertEqual(h[k], prev[k])
                digests = h["weight_hashes"]
                self.assertEqual(digests["calibrate"], other["weight_hashes"]["stop"])
                self.assertEqual(digests["train"], other["weight_hashes"]["train"])
                self.assertEqual(digests, shared.setdefault((t, j, side, weighted), digests))
                self.assertEqual(digests["train"] == ones(info["n"][0]), not weighted)
                if not weighted or info["units"][1] == info["n"][1]:
                    for role in ("stop", "calibrate"):
                        self.assertEqual(digests[role], ones(h[role]))
                if m in LIBS:
                    for p in h["paths"]:
                        self.assertEqual(p["rounds"], p["curve"].index(min(p["curve"]))+1)
                        self.assertLess(abs(p["checked"]-min(p["curve"])), 2.e-5)
                for label in (["strand"] if m in LIBS else ["strand", "tree"]):
                    model = m if label == "strand" else m+"_bare"
                    sol = h if m in LIBS else h["fits"][label]
                    effective = sol["effective"]
                    if weighted:
                        ref = self.fits[264][t, j, "cohort"]["fit"]["halves"][side]
                        self.assertAlmostEqual(effective, ref["fits"]["tree"]["effective"], places=10)
                        # Every Musk component contains one molecule with the same total mass.
                        if t == "musk" and sum(r["groups"] for r in halves) == info["units"][1]:
                            self.assertAlmostEqual(effective, h["groups"], places=10)
                    else:
                        self.assertEqual(effective, prev["fits"]["strand"]["effective"])
                    weights = [h["w"]] if m in LIBS else sol["weights"]
                    a, b, c = sol.get("blocks", (0., 0., 0.))
                    self.verify(calibration.pop((t, j, model, side)), n=other["stop"],
                                groups=h["groups"], effective=effective, b=sol["b"], gap=sol["gap"],
                                restricted=fsum(weights[:-1]), full=weights[-1], main=a, joint=b, frequency=c)
        self.assertFalse(work or calibration)

    def test_mechanism_and_information(self):
        growth = table("growth", "task", "fold", "method")
        mechanism = table("mechanism", "task")
        self.assertEqual((len(growth), len(mechanism)), (57, 9))
        grouped = {t: [] for t in self.meta}
        for (t, j, m), v in self.fits[264].items():
            if m in LIBS:
                continue
            trees = v["fit"]["structure"]
            self.assertEqual(len(trees), 6)
            if m == "cohort":
                grouped[t].extend(trees)
            info = self.meta[t][j]
            bound = info["units"][0]/info["n"][0] if t in REPEATED else 1.
            for tree in trees:
                if m != "row_local":
                    self.assertGreaterEqual(tree["minimum"]+1.e-8, bound)
                if m in ("balanced", "replica", "global") or t in SINGLE:
                    factor = bound if m == "global" else 1.
                    self.verify(tree, amount=factor*tree["nodes"], adjusted=factor*tree["raw"],
                                reduced=tree["nodes"] if factor < 1 else 0)
            keys = ("trees", "nodes", "selected", "multiple", "resumed", "amount", "reduced",
                    "raw", "adjusted", "before", "after")
            self.verify(growth.pop((t, j, m)), minimum=min(p["minimum"] for p in trees),
                        **{k: fsum(p[k] for p in trees) for k in keys})
        self.assertFalse(growth)
        for t, trees in grouped.items():
            def diff(a, b, k="loss"):
                return self.tasks[t, a][k]-self.tasks[t, b][k]

            def ratio(a, b):
                den = fsum(p[b] for p in trees)
                return fsum(p[a] for p in trees)/den if den else None

            own = self.tasks[t, "cohort"]
            self.verify(mechanism[t,], fields=self.meta[t][0]["width"], repeated=int(t in REPEATED),
                        rows=own["rows"], units=own["units"], cohort=own["loss"],
                        weighting=diff("balanced", "weave"), local_unweighted=diff("row_local", "weave"),
                        interaction=diff("cohort", "row_local")-diff("balanced", "weave"),
                        alpha=ratio("amount", "nodes"), reduced=ratio("reduced", "nodes"),
                        retained=ratio("adjusted", "raw"), minimum=min(p["minimum"] for p in trees),
                        **{"vs_"+m: diff("cohort", m) for m in sources(t) if m != "cohort"},
                        **{k+"_vs_"+m: diff("cohort", m, k) for k in ("fixed10", "mass90") for m in LIBS})


if __name__ == "__main__":
    unittest.main()
