"""Read-only replay of public score ledgers. No local models, row predictions or labels.

Checks the published job and attempt records, validation locks, file digests,
role metadata and aggregates. The fold scores are the starting observations.
Recomputing those scores themselves would require the original predictions and y.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from . import engine, score, statistics as stats
from .data import sha
from .inventory import HERE
from .registry import read_csv

PANELS = ("smoke", "D", "S", "H")
MEASURE = ("cpu", "wall", "p50", "p95", "rss", "batch_s", "models", "status", "key", "sha256")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _checked_hash(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Invalid SHA-256 field")


def _roles(panel):
    records = engine.read_json(score.OUT/f"{panel}.json")
    roles = {(r["task"], r["fold"]): r for r in records}
    _require(roles and len(records) == len(roles), "Missing or duplicate role")
    for item in roles.values():
        _require(item["panel"] == panel and len(item["n"]) == len(item["groups"]) == 3,
                 "Wrong role metadata")
        _require(len(item["fields"]) == item["p"] and all(0 <= j < item["p"] for j in item["cats"]),
                 "Wrong role width")
        _require(all(0 < g <= n for g, n in zip(item["groups"], item["n"])), "Wrong role size")
        _require(set(item["files"]) == {"train", "valid", "query", "truth"}, "Incomplete role hashes")
        for value in item["files"].values():
            _checked_hash(value)
    return records, roles


def _check_choice(job, attempts, mode, d):
    """Independent replay of the finite search, including earlier losing attempts."""
    limit = engine.LIMITS.get(mode, math.inf)*job["B"]
    success = [a for a in attempts if a["status"] == "ok"]
    last = attempts[-1]
    if mode in engine.LIMITS:
        affordable = [a for a in success if a["cumulative"] <= limit]
        selected = min(affordable, key=lambda a: (a["validation"], a["k"]), default=None)
        best = [selected["k"]] if selected is not None else []
        end = next((a for a in attempts if a["cumulative"] > limit), last)
    elif mode == "six":
        best = list(range(6)) if len(success) == 6 else []
        end = last
    else:
        best = [0] if attempts[0]["status"] == "ok" else []
        end = attempts[0]
    status = "ok" if best else ("over_budget" if mode in engine.LIMITS and success else "failed")
    usable = sum(a["cpu"] for a in attempts if a["k"] <= end["k"] and a["cumulative"] <= limit)
    expected = dict(chosen=best, cpu=end["cumulative"], wall=end["wall"], usable_cpu=usable,
                    models=sum(attempts[i]["models"] for i in best), status=status)
    _require(expected == d, f"Changed search decision for {mode}")


def _attempts(job, lock, receipt):
    attempts = lock["attempts"]
    _require(bool(attempts), "Empty attempt history")
    cpu = wall = 0.
    _require(len(attempts) == len(job["profiles"]), "Missing attempt")
    for i, a in enumerate(attempts):
        _require(a["k"] == i and a["profile"] == job["profiles"][i], "Changed attempt profile")
        _require(0 <= a["cpu"] and cpu <= a["cumulative"] and wall <= a["wall"],
                 "Non-monotone search cost")
        cpu, wall = a["cumulative"], a["wall"]
        _require(a["status"] in {"ok","failed","not_started_over_budget"}, "Unknown search status")
        if a["status"] == "ok":
            _require(0 <= a["validation"] < math.inf and a["models"] >= 0, "Invalid validation")
            _checked_hash(a["validation_hash"])
        if a["status"] == "not_started_over_budget":
            limit = job["B"] if job.get("public") else 4*job["B"]
            _require(i > 0 and cpu > limit and (job.get("public") or job["method"] not in engine.EQUAL),
                     "Incorrectly skipped profile")
    for mode, decision in lock["decisions"].items():
        _check_choice(job, attempts, mode, decision)
        measure = receipt["outputs"][mode]
        _checked_hash(measure["sha256"])
        _require(measure["status"] in {decision["status"], "inference_failure"},
                 "Prediction status conflicts with the lock")


def _tournament(panel, records, roles):
    root = score.OUT
    freeze = engine.read_json(root/f"{panel}.freeze.json")
    jobs = freeze["jobs"]
    _require(freeze["panel"] == panel and freeze["roles"] == sha(root/f"{panel}.json"),
             "Changed role manifest")
    if panel in ("smoke", "D"):
        _require(freeze["code"] == engine.core_id(), "Changed training code or protocol")
        _require(jobs == engine.expected(panel, records, freeze["code"]), "Changed attempted job set")
    locks = score.read_lines(root/f"{panel}.locks.jsonl")
    receipts = engine.read_json(root/f"{panel}.predictions.json")
    score.assert_coverage(jobs, locks, receipts)
    for job, lock, receipt in zip(jobs, locks, receipts, strict=True):
        task = job["task"], job["fold"]
        _require(job["panel"] == panel and task in roles and
                 job["inputs"] == engine.fingerprint(roles[task]), "Wrong job role")
        _require(job["key"] == engine.fingerprint({k:v for k,v in job.items() if k != "key"}),
                 "Wrong job key")
        _attempts(job, lock, receipt)
    _require({(j["task"], j["fold"]) for j in jobs} == set(roles), "Omitted task or fold")
    manifest = score.tournament(panel, local=False)
    return manifest, len(jobs), sum(len(l["attempts"]) for l in locks)


def _extra(name, roles):
    # score.extra also checks local research artefacts for some diagnostics.
    # Rebuild its public projection here without importing any training module.
    ledger = score.OUT/f"{name}_predictions.jsonl"
    record = engine.read_json(score.OUT/f"{name}_manifest.json")
    _require(sha(ledger) == record.get("ledger", record.get(ledger.name)), "Changed diagnostic ledger")
    rows = []
    for r in score.read_lines(ledger):
        task = (r["task"], r["fold"])
        _require(task in roles and r.get("family", roles[task]["family"]) == roles[task]["family"],
                 "Diagnostic role mismatch")
        _checked_hash(r["sha256"])
        rows.append(dict(task=task[0], fold=task[1], method=r["method"], mode=name,
                         key=engine.fingerprint(r), cpu=r["cpu"], wall=r["wall"], models=None,
                         p50=r.get("p50"), p95=r.get("p95"), rss=r.get("rss",r.get("peak_rss_mib")),
                         batch_s=r.get("batch_s",r.get("prediction_wall")),
                         status=r["status"], sha256=r["sha256"]))
    _require(rows and record.get("rows",len(rows)) == len(rows), "Incomplete diagnostic ledger")
    return rows


def _key(r):
    return r["mode"], r["task"], int(r["fold"]), r["method"]


def _scores(directory, name, panel, manifest, roles):
    projection = [{k:v for k,v in r.items() if k != "file"} for r in manifest]
    expected = dict(panel=panel, diagnostic=None if name in PANELS else name, rows=len(manifest),
                    inputs=engine.fingerprint(projection), rules=sha(HERE/"decision_rule.yaml"),
                    scorer=sha(Path(score.__file__)), statistics=sha(Path(stats.__file__)))
    _require(engine.read_json(directory/"scoring.json") == expected, "Changed scoring inputs or code")
    folds = read_csv(directory/"folds.csv")
    given = {_key(r):r for r in folds}
    reference = {_key(r):r for r in manifest}
    _require(len(given) == len(folds) == len(reference) == len(manifest) and given.keys() == reference.keys(),
             "Different or duplicated fold roster")
    grouped = {m["task"] for m in roles.values() if any(g < n for g,n in zip(m["groups"],m["n"]))}
    for key, r in given.items():
        source = reference[key]
        m = roles[key[1:3]]
        metadata = dict(origin="new", panel=panel, family=m["family"], p=m["p"], temporal=m["temporal"],
                        grouped=m["task"] in grouped, categorical=bool(m["cats"]), n=m["n"][2])
        metadata.update({k:source.get(k) for k in MEASURE})
        for field, value in metadata.items():
            _require(r[field] == ("" if value is None else str(value)), f"Fold field mismatch {key}/{field}")
        values = ["loss", "brier", "tail", "ece"]
        if name == "cohort_controls":
            values.append("unit_loss")
        for k in values:
            _require(0 <= float(r[k]) < math.inf, f"Invalid {k}")
        _require(bool(r["auc"]) == bool(r["ap"]), "Inconsistent single-class metrics")
    return folds


def _same_summary(recomputed, published):
    """Exact identifiers and discrete counts. Allow final binary rounding of continuous estimates."""
    _require(published.is_file(), f"Missing summary {published.name}")
    with recomputed.open(encoding="utf-8", newline="") as src, published.open(
            encoding="utf-8-sig", newline="") as dst:
        a, b = csv.reader(src), csv.reader(dst)
        names = next(a)
        _require(next(b, []) == names, f"Changed columns in {published.name}")
        for i, (x, y) in enumerate(zip(a, b, strict=True), 2):
            for field, original, saved in zip(names, x, y, strict=True):
                if original == saved:
                    continue
                if re.fullmatch(r"-?\d+\.\d+(e[+-]?\d+)?|-?\d+e[+-]?\d+", original):
                    try:
                        if math.isclose(float(original), float(saved), abs_tol=2e-14, rel_tol=2e-13):
                            continue
                    except ValueError:
                        pass
                raise ValueError(f"Changed {published.name}:{i} field {field}")


def _decision(panel, directory, rows, pairs):
    if panel == "D":
        expected = {}
        for mode in ("budget", "short", "fixed", "long"):
            try:
                expected[mode] = stats.select_c(rows, mode=mode)
            except ValueError as exc:
                if mode == "budget" or "completed every fold" not in str(exc):
                    raise
                expected[mode] = None
        expected.update(losses=sha(directory/"folds.csv"), lock=sha(score.OUT/"D.locks.jsonl"),
                        rule=sha(HERE/"decision_rule.yaml"))
        _require(engine.read_json(directory/"C.json") == expected, "Wrong D selection")
    elif panel == "S":
        result = engine.read_json(directory/"decision.json")
        choice = engine.read_json(score.OUT/"D/U.json")
        c = engine.read_json(score.OUT/"D/C.json")["budget"]
        _require(choice["c"] == result["c"] == c and choice["u"] == result["u"],
                 "Different finalists in D and S")
        _require({c,choice["u"]} <= {r["method"] for r in rows if r["mode"] == "budget"},
                 "S finalist missing")
        _require(stats.decide_s(pairs,c,choice["u"]) == result["winner"], "Wrong S decision")
    elif panel == "H":
        result = engine.read_json(directory/"decision.json")
        protocol = engine.read_json(score.OUT/"H.protocol.json")
        winner = engine.read_json(score.OUT/"S/decision.json")["winner"]
        _require(result["winner"] == protocol["winner"] == winner, "Winner changed after selection")
        planned = result["required"]
        _require(type(planned) is int and planned >= 2 and planned == protocol["power"]["required"],
                 "Changed H power plan")
        expected = stats.decide_h(pairs,winner,required=planned)
        _require(all(result[k] == v for k,v in expected.items()), "Wrong H decision")


def verify(name):
    """Verify one explicit set of published ledgers, return small audit counts."""
    if name not in PANELS+score.DIAGNOSTICS:
        raise ValueError("Unknown verification target")
    panel = name if name in PANELS else "D"
    records, roles = _roles(panel)
    if name in PANELS:
        manifest, jobs, attempts = _tournament(panel, records, roles)
    else:
        manifest = _extra(name, roles)
        jobs, attempts = None, None
    directory = score.OUT/name
    folds = _scores(directory, name, panel, manifest, roles)
    with TemporaryDirectory(prefix="boostpaths-audit-") as temp:
        path = Path(temp)
        pairs = stats.summarize(folds, panel, path, expected=map(_key,manifest))
        tables = sorted(path.glob("*.csv"))
        for table in tables:
            _same_summary(table,directory/table.name)
    _decision(name, directory, folds, pairs)
    return dict(name=name, rows=len(folds), jobs=jobs, attempts=attempts, pairs=len(pairs), summaries=len(tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=PANELS+score.DIAGNOSTICS)
    for target in parser.parse_args().names:
        print(json.dumps(verify(target), ensure_ascii=False))
