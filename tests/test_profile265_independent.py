"""Recompute study 265 from public ledgers without importing the research code.

Run with python -BS tests/test_profile265_independent.py. The inherited scores
and arithmetic checks also run before the new validation and test ledgers exist.
"""
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "265"
LIBS = ("catboost", "lightgbm", "xgboost")
PRIOR = ("weave", "defer", "strand", *LIBS)
ARMS = ("profile", "residual", "after")
NEW = (*ARMS, "late", "bare")
METHODS = (*NEW, *PRIOR)
QUALITY = ("loss", "auc", "brier")
GAME = ("mass90", "fixed10", "free10", "active", "relative", "residual")
CREDITS = (*GAME, *("exact_"+k for k in GAME))
METRICS = (*QUALITY, *CREDITS)
META = json.loads((ROOT/"260/protocol.json").read_bytes())["meta"]
KEYS = set(product(META, range(3)))
TABLES = ("folds", "games", "by_task", "summary", "resources",
          "mechanism", "growth", "calibration", "paired")


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def ledger(name):
    data = {}
    with (ROOT/(name+".jsonl")).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = tuple(row["key"])
            if key in data:
                raise AssertionError(f"Duplicate {key} in {name}")
            data[key] = row
    return data


def table(study, name, *keys):
    with (ROOT/str(study)/(name+".csv")).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    data = {tuple(int(r[k]) if k in ("fold", "half", "setting") else r[k]
                  for k in keys): r for r in rows}
    if len(data) != len(rows):
        raise AssertionError(f"Duplicate key in {study}/{name}")
    return data


def panels():
    all_tasks = set(META)
    focus = {"amazon", "churn", "naticus", "us_accidents_severity"}
    high = {"amazon", "jobchange", "michelin", "roger_ebert", "us_accidents_severity", "zomato"}
    small = {t for t in META if META[t][0]["width"] <= 10}
    arena = {t for t in META if META[t][0]["panel"] == "arena"}
    return dict(all=all_tasks, arena=arena, carte=all_tasks-arena, small=small, wide=all_tasks-small,
                high=high, other=all_tasks-high, focus=focus, remaining=all_tasks-focus,
                reduced=all_tasks-{"amazon", "whisky"})


def means(records):
    rows = list(records)
    return {k: fsum(r[k] for r in rows)/len(rows) if all(r[k] is not None for r in rows)
            else None for k in METRICS}


def sign_test(d):
    wins = sum(v < -1.e-12 for v in d)
    losses = sum(v > 1.e-12 for v in d)
    # Exact null distribution of the signed sum, combining equiprobable paths.
    counts = [1]
    for _ in range(wins+losses):
        counts = [x+y for x, y in zip([0]+counts, counts+[0])]
    extreme = sum(n for k, n in enumerate(counts) if abs(2*k-wins-losses) >= abs(wins-losses))
    return dict(wins=wins, losses=losses, ties=len(d)-wins-losses, p=extreme/sum(counts))


def contrasts(d):
    stats = dict(delta=fsum(d)/len(d), median=median(d), **sign_test(d))
    for k in (1, 2):
        kept = [fsum(v)/len(v) for v in combinations(d, len(d)-k)]
        stats[f"low{k}"], stats[f"high{k}"] = min(kept), max(kept)
    return stats


def adjusted(ps, rival):
    # Closed Bonferroni tests of all intersections containing this rival.
    return min(1., max(n*min(ps[x] for x in group) for n in (1, 2, 3)
                       for group in combinations(LIBS, n) if rival in group))


def first_stop(curve):
    """Return the prefix and first permitted stop, allowing detection of overruns."""
    best, kept = float("inf"), 0
    for i, loss in enumerate(curve, 1):
        if not (0 <= loss < float("inf")):
            raise ValueError("Invalid validation loss")
        if loss < best:
            best, kept = loss, i
        if i == 1536 or i-kept == 50:
            return kept, i
    raise ValueError("Truncated validation path")


def inherited(role):
    """Use calibrated native models and the indicated variants of studies 261 and 262."""
    rows = ledger("260/native_"+role)
    for study, names in ((261, ("strand",)), (262, ("weave", "defer"))):
        for (t, j), row in ledger(f"{study}/{role}").items():
            for name in names:
                if role == "evaluations":
                    data = dict(results={name: row["results"][name]})
                else:
                    data = {k: row[k][name] if study == 262 else row[k] for k in ("fit", "cpu")}
                rows[t, j, name] = data
    return rows


class Arithmetic(unittest.TestCase):
    def test_protocol_and_panels(self):
        self.assertEqual(digest(OUT/"protocol.json"),
                         "f2c62a688e70a3842be3d6061f5b0e89d7e4536660e2c2cda14a4be2e883fe6a")
        doc = json.loads((OUT/"protocol.json").read_bytes())
        self.assertEqual(set(doc["methods"]), set(NEW))
        groups = panels()
        self.assertEqual([len(groups[k]) for k in ("all", "arena", "carte", "small", "wide")],
                         [23, 18, 5, 8, 15])
        for t, info in META.items():
            self.assertEqual(len(info), 3)
            self.assertEqual(t in groups["high"], all(any(n > 64 for n in v["levels"]) for v in info))
        for arm in ARMS:
            for setting, grid in enumerate(doc["grid"][arm]):
                self.assertEqual((grid["strategy"], grid["ridge"], grid["random_state"],
                                  grid["n_estimators"], grid["patience"]),
                                 (arm, 4., 257011+setting, 1536, 50))

    def test_patience_ties_cap_and_impossible_recovery(self):
        self.assertEqual(first_stop([2., 1.]+[1.]*50), (2, 52))
        self.assertEqual(first_stop([1.]*50+[.9]+[1.]*50), (51, 101))
        self.assertEqual(first_stop([1.]*51+[.8]+[2.]*50), (1, 51))
        self.assertEqual(first_stop(list(range(1536, 0, -1))), (1536, 1536))
        for curve in ([], [1.]*50, [0., float("nan")]+[1.]*51):
            with self.assertRaises(ValueError):
                first_stop(curve)

    def test_sign_and_holm_conventions(self):
        self.assertEqual(sign_test([0., -1.e-12, 1.e-12]), dict(wins=0, losses=0, ties=3, p=1.))
        self.assertEqual(sign_test([-1.]*7+[0., 1.])["p"], 18/256)
        p = dict(zip(LIBS, (.02, .01, .03)))
        self.assertEqual([adjusted(p, m) for m in LIBS], [.04, .03, .04])


class Audit(unittest.TestCase):
    def verify(self, row, **fields):
        for k, v in fields.items():
            if v is None or isinstance(v, str):
                self.assertEqual(row[k], "" if v is None else v, (k, row))
            else:
                self.assertTrue(isclose(float(row[k]), v, abs_tol=2.e-13, rel_tol=2.e-13),
                                (k, v, row))

    def resource(self, trial, method):
        fit = trial["fit"]
        halves = fit["traces" if method in LIBS else "halves"]
        self.assertEqual([len(h["paths"]) for h in halves], [6, 6])
        retained = deployed = 0
        for pair in zip(*(h["paths"] for h in halves), strict=True):
            for p in pair:
                if method in LIBS:
                    self.assertEqual(p["rounds"], 1+p["curve"].index(min(p["curve"])))
                else:
                    self.assertEqual(first_stop(p["curve"]), (p["kept"], len(p["curve"])))
            lengths = [p["kept"] for p in pair]
            retained += sum(lengths)
            deployed += sum(lengths) if method in LIBS else max(lengths)
        self.assertEqual(fit.get("deployed", deployed), deployed)
        return dict(cpu=trial["cpu"]/1.e9, retained_both=retained, deployed=deployed)

    def credits(self, g, fields):
        if g is None:
            return dict.fromkeys(GAME)
        self.assertTrue(0 <= g["free10"] <= g["fixed10"] <= 32)
        self.assertTrue(32 <= g["size"] <= 32*fields and 0 <= g["error"] < 1.e-8)
        relative = g["residual"]/g["gap"] if g["gap"] > 1.e-10 else 1.
        self.assertEqual(g["relative"], relative)
        return dict(mass90=g["size"]/(32*fields), fixed10=g["fixed10"]/32, free10=g["free10"]/32,
                    residual=g["residual"], active=g["active"]/32, relative=relative)

    def compare_scores(self, study, rows, methods):
        folds = table(study, "folds", "task", "fold", "method")
        games = table(study, "games", "task", "fold", "method")
        tasks = table(study, "by_task", "task", "method")
        summary = table(study, "summary", "panel", "method")
        paired = table(study, "paired", "panel", "rival")
        if study == 265:
            self.assertEqual((len(folds), len(games), len(tasks), len(summary), len(paired)),
                             (759, 759, 253, 110, 100))
        scores = {}
        for t, j in KEYS:
            p = META[t][j]["width"]
            design = rows[t, j, "catboost"]["results"]["catboost"]["game"]["design"]
            for m in methods:
                arm = "profile" if m in ("late", "bare") else m
                result = rows[t, j, arm]["results"][m]
                g = result["game"]
                self.assertEqual(g["design"], design)
                self.assertEqual(g["kind"], "exact" if p <= 10 else "sample")
                exact = g if p <= 10 else g["exact_display"]
                if m in LIBS:
                    self.assertTrue(g["mae"] is g["cross"] is g["exact_display"] is None)
                else:
                    self.assertEqual(exact["design"], design)
                    self.assertTrue(0 <= g["mae"] <= g["cross"] < float("inf"))
                    if p <= 10:
                        self.assertLess(g["cross"], 1.e-8)
                credits = self.credits(g, p)
                credits.update({"exact_"+k: v for k, v in self.credits(exact, p).items()})
                key = (t, j, m)
                self.verify(games[key], fields=p, kind=g["kind"], error=g["error"],
                            mae=g["mae"], cross=g["cross"], **credits)
                scores[key] = dict(credits, **{k: result["score"][k] for k in QUALITY})
                self.verify(folds[key], **scores[key])
        by_task = {}
        for t, m in product(META, methods):
            by_task[t, m] = means(scores[t, j, m] for j in range(3))
            self.verify(tasks[t, m], **by_task[t, m])
        main = methods[0]
        for panel, source in panels().items():
            tests = {}
            for m in methods:
                self.verify(summary[panel, m], tasks=len(source), **means(by_task[t, m] for t in source))
                if m != main:
                    d = [by_task[t, main]["loss"]-by_task[t, m]["loss"] for t in source]
                    tests[m] = contrasts(d)
            for m, result in tests.items():
                ps = {lib: tests[lib]["p"] for lib in LIBS}
                holm = adjusted(ps, m) if panel == "all" and m in LIBS else None
                self.verify(paired[panel, m], holm3=holm, **result)
        return by_task

    def test_previous_scores_and_resources(self):
        evaluations = inherited("evaluations")
        self.assertEqual(set(evaluations), set(product(META, range(3), PRIOR)))
        self.compare_scores(262, evaluations, PRIOR)
        work = table(262, "resources", "task", "fold", "method")
        fits = inherited("validation")
        self.assertEqual(set(fits), set(evaluations))
        for key, trial in fits.items():
            self.verify(work[key], **self.resource(trial, key[2]))

    @unittest.skipUnless((OUT/"lock.json").is_file(), "Awaiting 265 validation lock")
    def test_validation_crossfit_stopping_and_compilation(self):
        self.assertEqual(json.loads((OUT/"lock.json").read_bytes()),
                         dict(protocol=digest(OUT/"protocol.json"), validation=digest(OUT/"validation.jsonl")))
        trials = ledger("265/validation")
        self.assertEqual(set(trials), set(product(META, range(3), ARMS)))
        inherited_fits = ledger("262/validation")
        for (t, j, m), trial in trials.items():
            fit = trial["fit"]
            old = inherited_fits[t, j]["fit"]["defer"]
            for name in ("fold", "training", "dictionary"):
                self.assertEqual(fit[name], old[name])
            self.resource(trial, m)
            cf = fit["crossfit"]
            self.assertEqual(cf, trials[t, j, "profile"]["fit"]["crossfit"])
            self.assertTrue(abs(cf["mean"]) <= cf["rms"]+1.e-12 and isfinite(cf["rms"]))
            n, valid, _ = META[t][j]["n"]
            groups = fit["dictionary"]["groups"]
            splits = min(5, groups)
            records = cf["records"]
            self.assertEqual([r["fold"] for r in records], list(range(splits)))
            self.assertEqual(sum(r["held"] for r in records), n)
            held_groups = [groups-r["groups"] for r in records]
            self.assertEqual(sum(held_groups), groups)
            self.assertLessEqual(max(held_groups)-min(held_groups), 1)
            for r in records:
                self.assertEqual(r["held"]+r["train"], n)
                if r["fallback"]:
                    self.assertEqual((r["center"], r["terms"]), (0., 0))
            policies = {"bundle", "late", "tree"} if m == "profile" else {"bundle"}
            self.assertEqual(set(fit["outputs"]), policies)
            for k, output in fit["outputs"].items():
                prev = "tree" if k == "tree" else "strand"
                self.assertEqual(output["tables"], old["outputs"][prev]["tables"])
                self.assertTrue(0 <= output["merge"] <= 1.e-9)
            for side, h in enumerate(fit["halves"]):
                ref = old["halves"][side]
                self.assertEqual(h["stop"], fit["halves"][1-side]["calibrate"])
                self.assertEqual(h["stop"]+h["calibrate"], valid)
                self.assertEqual(set(h["fits"]), policies)
                for k in ("calibrate", "stop", "groups"):
                    self.assertEqual(h[k], ref[k])
                slope = fsum(path["slope"] for path in h["paths"])/6
                self.verify(h, beta=slope)
                for k, sol in h["fits"].items():
                    w, correction = sol["weights"], sol["correction"]
                    self.assertTrue(all(v >= 0 and isfinite(v) for v in w+correction))
                    self.assertEqual(len(correction), 3)
                    carry = slope*fsum(w) if k == "bundle" else 0.
                    blocks = [v+carry for v in correction]
                    for x, y in zip(sol["blocks"], blocks, strict=True):
                        self.assertAlmostEqual(x, y, places=11)
                    if k == "tree":
                        self.assertFalse(any(blocks))
                    intercept = h["center"][-1]+sol["b"]-fsum(
                        a*b for a, b in zip(h["center"]+sol["center"], w+blocks, strict=True))
                    self.assertAlmostEqual(intercept, sol["shift"], places=10)
                    self.assertTrue(0 <= sol["compile_error"] <= 1.e-9)
                    self.assertTrue(0 <= sol["value"] <= sol["start"]+1.e-7 and sol["gap"] >= 0)
                    self.assertEqual(sol["effective"], ref["fits"]["strand"]["effective"])
            self.assertEqual(len(fit["structure"]), 6)
            for i, trace in enumerate(fit["structure"]):
                pair = [h["paths"][i] for h in fit["halves"]]
                longer = max(pair, key=lambda p: p["kept"])
                self.verify(trace, trees=longer["kept"], slope=longer["slope"])
                self.assertGreaterEqual(trace["variation"]+1.e-10, abs(trace["slope"]))
                # Cauchy-Schwarz in the inverse diagonal metric gives
                # extra <= (coupling/A)*gain for each cut, hence also the
                # aggregate bound with the largest coupling on the path.
                self.assertTrue(0 <= trace["extra"] <= trace["maximum"]*trace["gain"]+1.e-9)
                self.assertTrue(0 <= trace["maximum"] < 1 and
                                0 <= trace["coupling"] <= trace["maximum"]*trace["selected"]+1.e-9)
                if m != "profile":
                    self.assertEqual(trace["extra"], 0.)
                for alt in ("after", "residual"):
                    bound = trace["selected"] if m == "profile" else 0
                    self.assertTrue(0 <= trace["field_"+alt] <= trace["cut_"+alt] <= bound)

    @unittest.skipUnless((OUT/"evaluations.jsonl").is_file() and
                         all((OUT/(name+".csv")).is_file() for name in TABLES),
                         "Awaiting 265 evaluations and tables")
    def test_profile_scores_contrasts_and_resources(self):
        evaluations = ledger("265/evaluations")
        self.assertEqual(set(evaluations), set(product(META, range(3), ARMS)))
        for (_, _, arm), item in evaluations.items():
            self.assertEqual(set(item["results"]), {"profile", "late", "bare"} if arm == "profile" else {arm})
        scores = self.compare_scores(265, {**inherited("evaluations"), **evaluations}, METHODS)
        fits = ledger("265/validation")
        mechanism = table(265, "mechanism", "task")
        self.assertEqual(len(mechanism), len(META))
        for t in META:
            own = scores[t, "profile"]
            loss = {m: scores[t, m]["loss"] for m in METHODS}
            paths = [fits[t, j, "profile"]["fit"] for j in range(3)]
            trees = [s for fit in paths for s in fit["structure"]]
            halves = [h for fit in paths for h in fit["halves"]]
            solutions = [h["fits"]["bundle"] for h in halves]
            total = sum(v["selected"] for v in trees)
            diagnostics = {k: fsum(v[k] for v in trees)/max(1.e-20, total)
                           for k in ("coupling", "cut_after", "cut_residual", "field_after", "field_residual")}
            diagnostics["extra_fraction"] = fsum(v["extra"] for v in trees)/max(
                1.e-20, fsum(v["gain"] for v in trees))
            self.verify(mechanism[t,], profile=own["loss"], panel=META[t][0]["panel"],
                        residual_vs_after=loss["residual"]-loss["after"],
                        late_vs_bare=loss["late"]-loss["bare"],
                        after_vs_defer=loss["after"]-loss["defer"],
                        beta=fsum(p["slope"] for h in halves for p in h["paths"])/36,
                        rms=fsum(p["crossfit"]["rms"] for p in paths)/3,
                        full=fsum(s["weights"][-1] for s in solutions)/6,
                        restricted=fsum(x for s in solutions for x in s["weights"][:-1])/6,
                        **{k: fsum(s["blocks"][i] for s in solutions)/6
                           for i, k in enumerate(("main", "joint", "frequency"))},
                        **{"vs_"+m: own["loss"]-loss[m] for m in METHODS[1:]},
                        **{k+"_vs_"+m: own["exact_"+k]-scores[t, m]["exact_"+k]
                           for k in ("mass90", "fixed10", "free10", "relative") for m in NEW[1:]},
                        **diagnostics)
        work = table(265, "resources", "task", "fold", "method")
        trials = {**inherited("validation"), **fits}
        self.assertEqual(set(work), set(trials))
        for key, trial in trials.items():
            self.verify(work[key], **self.resource(trial, key[2]))

    @unittest.skipUnless((OUT/"growth.csv").is_file() and (OUT/"calibration.csv").is_file(),
                         "Awaiting 265 growth and calibration summaries")
    def test_growth_and_calibration_tables(self):
        growth = table(265, "growth", "task", "fold", "method", "setting")
        calibration = table(265, "calibration", "task", "fold", "method", "half")
        self.assertEqual((len(growth), len(calibration)), (1242, 690))
        for (t, j, m), v in ledger("265/validation").items():
            fit = v["fit"]
            for i, trace in enumerate(fit["structure"]):
                stats = {k: x for k, x in trace.items() if k not in ("hash", "levels", "updates")}
                self.verify(growth.pop((t, j, m, i)), **stats)
            for side, h in enumerate(fit["halves"]):
                beta = fsum(p["slope"] for p in h["paths"])/6
                for policy, s in h["fits"].items():
                    method = {"bundle": m, "late": "late", "tree": "bare"}[policy]
                    w = s["weights"]
                    carry = beta*fsum(w) if policy == "bundle" else 0.
                    blocks = dict(zip(("main", "joint", "frequency"), s["correction"], strict=True))
                    self.verify(calibration.pop((t, j, method, side)),
                                n=fit["halves"][1-side]["stop"], groups=h["groups"],
                                rms=fit["crossfit"]["rms"], beta=beta,
                                full=w[-1], restricted=fsum(w[:-1]),
                                merge_error=fit["outputs"][policy]["merge"],
                                **{k: s[k] for k in ("effective", "b", "start", "value", "gap", "compile_error")},
                                **{"corr_"+k: x for k, x in blocks.items()},
                                **{k: x+carry for k, x in blocks.items()})
        self.assertFalse(growth or calibration)


if __name__ == "__main__":
    unittest.main()
