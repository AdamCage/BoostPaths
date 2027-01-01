"""Recalculate study 263 from public aggregates with the Python standard library.

Fold predictions are private. The audit starts at the logged fold scores and
raw attribution counts, without importing the study or its reporting helpers.
"""
import csv
from itertools import combinations, product
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[1] / "results" / "263"
LIBS = ("catboost", "lightgbm", "xgboost")
CONTROLS = {"weave": "bare", "strand": "tree", **{m: "plain_"+m for m in LIBS}}
METHODS = (*CONTROLS, *CONTROLS.values())
# Frozen test sizes from sources.json. Temporal sources count rows for scoring.
# Each tuple gives the prepared width, rows by fold and scoring units by fold.
SIZES = {
    "circor": (5, [314]*3, [298, 286, 288]),
    "gas": (128, [4070], [4070]),
    "icu": (26, [1334, 1333, 1333], [1334, 1333, 1333]),
    "mice": (77, [360]*3, [24]*3),
    "musk": (166, [2200, 2199, 2199], [34, 35, 33]),
    "parkinson": (752, [252]*3, [84]*3),
    "shelter": (9, [12431], [12431]),
    "trans": (7, [102, 101, 101], [102, 101, 101]),
    "ttc": (5, [6746], [6746]),
}
CITY = ("ttc", "shelter")
TIME = (*CITY, "gas")
OTHER = tuple(t for t in SIZES if t not in CITY)
PANELS = dict(all=tuple(SIZES), temporal=TIME, grouped=tuple(t for t in OTHER if t != "gas"),
              exact=("circor", "trans", *CITY), wide=("gas", "icu", "mice", "musk", "parkinson"),
              no_toronto=OTHER, toronto_once=(*OTHER, CITY))
QUALITY = ("loss", "brier", "auc")
GAME = ("mass90", "fixed10", "free10", "active", "relative", "residual")
MEASURES = (*QUALITY, *("row_"+k for k in QUALITY), *GAME, *("exact_"+k for k in GAME))


def records(name):
    with (ROOT / (name+".jsonl")).open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def table(name, *keys):
    with (ROOT / (name+".csv")).open(encoding="utf-8", newline="") as file:
        data = list(csv.DictReader(file))
    out = {tuple(int(r[k]) if k in ("fold", "half") else r[k] for k in keys): r for r in data}
    if len(out) != len(data):
        raise AssertionError(f"Duplicate key in {name}")
    return out


def avg(values):
    seq = tuple(values)
    return None if None in seq else fsum(seq)/len(seq)


def sign_probability(wins, losses):
    # Enumerate both tails including the observed imbalance, also for zero votes.
    n = wins + losses
    return sum(abs(sum(signs)) >= abs(wins-losses)
               for signs in product((-1, 1), repeat=n)) / (2**n)


def adjusted(ps, target):
    # Closed testing with Bonferroni local tests gives Holm's adjusted p-value.
    return min(1., max(len(group)*min(ps[m] for m in group)
                       for n in range(1, 4) for group in combinations(LIBS, n) if target in group))


def credits(g, width):
    if g is None:
        return dict.fromkeys(GAME)
    return dict(mass90=g["size"]/width/32, fixed10=g["fixed10"]/32, free10=g["free10"]/32,
                active=g["active"]/32, residual=g["residual"],
                relative=g["residual"]/g["gap"] if g["gap"] > 1.e-10 else 1.)


@unittest.skipUnless((ROOT/"evaluations.jsonl").is_file() and (ROOT/"summary.csv").is_file(),
                     "Awaiting study 263 evaluations and tables")
class TestExternalArithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds = {}
        for line in records("evaluations"):
            t, j, m = line["key"]
            if set(line["results"]) != {m, CONTROLS[m]}:
                raise AssertionError(f"Unexpected methods for {line['key']}")
            for name, value in line["results"].items():
                key = t, j, name
                if key in cls.folds:
                    raise AssertionError(f"Duplicate evaluation {key}")
                s, g = value["score"], value["game"]
                p = SIZES[t][0]
                exact = g if p <= 10 or g is None else g["exact_display"]
                cls.folds[key] = dict(s, **credits(g, p),
                                      **{"exact_"+k: v for k, v in credits(exact, p).items()})
        cls.tasks = {}
        for t, (_, rows, units) in SIZES.items():
            for m in METHODS:
                folds = [cls.folds[t, j, m] for j in range(len(rows))]
                result = dict(rows=sum(rows), units=sum(units))
                for k in (*MEASURES, "pooled_loss", "equal_block_loss"):
                    weights = units if k in (*QUALITY, "pooled_loss") else [1]*len(rows)
                    result[k] = (fsum(r[k]*w for r, w in zip(folds, weights, strict=True))/sum(weights)
                                 if all(r.get(k) is not None for r in folds) else None)
                cls.tasks[t, m] = result

    def verify(self, row, **expected):
        for k, v in expected.items():
            if v is None or isinstance(v, str):
                self.assertEqual(row[k], "" if v is None else v, (k, row))
            else:
                self.assertTrue(isclose(float(row[k]), v, abs_tol=2.e-13, rel_tol=2.e-13), (k, v, row))

    def test_scoring_units_and_fold_weights(self):
        folds = table("folds", "task", "fold", "method")
        games = table("games", "task", "fold", "method")
        detail = table("by_task", "task", "method")
        self.assertEqual(set(folds), set(self.folds))
        self.assertEqual(set(detail), set(self.tasks))
        self.assertEqual((len(folds), len(games), len(detail)), (210, 84, 90))
        batch_sizes = set()
        for key, r in self.folds.items():
            t, j, m = key
            p, rows, units = SIZES[t]
            self.assertEqual((r["rows"], r["units"]), (rows[j], units[j]))
            if t not in ("musk", "circor"):
                for k in QUALITY:
                    self.assertAlmostEqual(r[k], r["row_"+k], places=11)
            expected = {k: r.get(k) for k in (*MEASURES, "pooled_loss", "equal_block_loss")}
            self.verify(folds[key], rows=rows[j], units=units[j], **expected)
            if m in ("weave", *LIBS):
                self.verify(games[key], fields=p, **{k: r[k] for k in MEASURES[6:]})
            self.assertEqual("pooled_loss" in r, t in ("mice", "musk", "parkinson"))
            self.assertEqual("equal_block_loss" in r, t in TIME)
            if "pooled_loss" in r:
                self.assertLessEqual(r["pooled_loss"], r["loss"]+1.e-12)
            if t == "gas":
                a, b = (r["series_loss"][k] for k in ("9", "10"))
                for row in (folds[key], detail[t, m]):
                    self.verify(row, series9=a, series10=b, equal_block_loss=(a+b)/2)
                # Infer series 9's row count separately from each model's losses.
                if abs(a-b) > 1.e-8:
                    n = round(rows[j]*(r["loss"]-b)/(a-b))
                    self.assertTrue(0 < n < rows[j])
                    self.assertAlmostEqual(r["loss"], (n*a+(rows[j]-n)*b)/rows[j], places=11)
                    batch_sizes.add(n)
        self.assertLessEqual(len(batch_sizes), 1)
        for key, values in self.tasks.items():
            self.verify(detail[key], **values)

    def test_panel_means_and_exact_inference(self):
        summary = table("summary", "panel", "method")
        pairs = table("paired", "panel", "metric", "rival")
        self.assertEqual((len(summary), len(pairs)), (70, 126))
        for panel, sources in PANELS.items():
            def votes(m, k):
                return [avg(self.tasks[t, m][k] for t in (s if isinstance(s, tuple) else (s,)))
                        for s in sources]

            for m in METHODS:
                self.verify(summary[panel, m], tasks=len(sources),
                            **{k: avg(votes(m, k)) for k in MEASURES})
            for metric in ("loss", "row_loss"):
                ps = {}
                for m in METHODS[1:]:
                    d = [a-b for a, b in zip(votes("weave", metric), votes(m, metric), strict=True)]
                    wins, losses = sum(x < -1.e-12 for x in d), sum(x > 1.e-12 for x in d)
                    ps[m] = sign_probability(wins, losses)
                    row = pairs[panel, metric, m]
                    self.verify(row, delta=avg(d), median=median(d), wins=wins, losses=losses,
                                ties=len(d)-wins-losses, p=ps[m])
                    for drop in (1, 2):
                        kept = list(map(avg, combinations(d, len(d)-drop)))
                        self.verify(row, **{f"low{drop}": min(kept), f"high{drop}": max(kept)})
                for m in ps:
                    primary = panel == "all" and metric == "loss" and m in LIBS
                    self.verify(pairs[panel, metric, m], holm3=adjusted(ps, m) if primary else None)

    def test_mechanism_and_training_counts(self):
        mechanism = table("mechanism", "task")
        growth = table("growth", "task", "fold")
        work = table("resources", "task", "fold", "method")
        cal = table("calibration", "task", "fold", "method", "half")
        self.assertEqual((len(mechanism), len(growth), len(work), len(cal)), (9, 21, 105, 294))
        paths = {t: [] for t in SIZES}
        active = {t: [] for t in SIZES}
        for line in records("validation"):
            t, j, m = line["key"]
            fit = line["fit"]
            halves = fit.get("traces", fit.get("halves"))
            configs = [p for h in halves for p in h["paths"]]
            curves = [p["curve"] for p in configs]
            self.assertEqual(len(curves), 12)
            picked = [p["kept"] for p in configs]
            for p, count in zip(configs, picked, strict=True):
                first = p["curve"].index(min(p["curve"]))+1
                # LightGBM can stop adding trees while its recorded iterations continue.
                self.assertEqual(p["rounds"] if m in LIBS else count, first)
                self.assertTrue(1 <= count <= first and (count == first or m == "lightgbm"))
            deployed = sum(picked) if m in LIBS else sum(map(max, zip(picked[:6], picked[6:])))
            self.verify(work.pop((t, j, m)), cpu=line["cpu"]/1.e9, evaluated=sum(map(len, curves)),
                        retained_both=sum(picked), deployed=deployed, cap_hits=sum(len(c) == 1536 for c in curves))
            for side, h in enumerate(halves):
                for name in ([m] if m in LIBS else [m, CONTROLS[m]]):
                    fit_name = "strand" if name == m else "tree"
                    solution = h if m in LIBS else h["fits"][fit_name]
                    weights = [h["w"]] if m in LIBS else solution["weights"]
                    a, b, c = solution.get("blocks", (0., 0., 0.))
                    self.verify(cal.pop((t, j, name, side)), n=halves[1-side]["stop"],
                                groups=h["groups"], effective=solution["effective"],
                                full=weights[-1], restricted=fsum(weights[:-1]), main=a, joint=b,
                                frequency=c, b=solution["b"], gap=solution["gap"])
            if m == "weave":
                structure = fit["structure"]
                self.assertEqual(len(structure), 6)
                paths[t].extend(structure)
                theta = fit["dictionary"]["fits"]["strand"]["theta"]
                active[t].append(sum(x > 0 for x in theta))
                self.verify(growth.pop((t, j)), active=active[t][-1],
                            nodes=sum(p["nodes"] for p in structure),
                            resumed=sum(p["resumed"] for p in structure),
                            **{"deep_"+k: fsum(p[k] for p in structure[:2])
                               for k in ("multiple", "fused", "before", "after")})
        self.assertFalse(work or growth or cal)
        for t, all_paths in paths.items():
            def contrast(a, b, k="loss"):
                return self.tasks[t, a][k]-self.tasks[t, b][k]

            def ratio(group, a, b):
                den = fsum(path[b] for path in group)
                return fsum(path[a] for path in group)/den if den else None

            deep = [path for i, path in enumerate(all_paths) if i % 6 < 2]
            self.verify(mechanism[t,], fields=SIZES[t][0], weave=self.tasks[t, "weave"]["loss"],
                        panel="temporal" if t in TIME else "grouped", active=avg(active[t]),
                        bare_vs_tree=contrast("bare", "tree"), strand_vs_tree=contrast("strand", "tree"),
                        interaction=contrast("weave", "strand")-contrast("bare", "tree"),
                        resumed_fraction=ratio(all_paths, "resumed", "nodes"),
                        deep_fused=ratio(deep, "fused", "multiple"), deep_retained=ratio(deep, "after", "before"),
                        **{"vs_"+m: contrast("weave", m) for m in METHODS[1:]},
                        **{prefix+"vs_"+m: contrast("weave", m, k) for m in LIBS
                           for prefix, k in (("row_", "row_loss"), ("mass90_", "mass90"), ("fixed10_", "fixed10"))})


if __name__ == "__main__":
    unittest.main()
