"""Verify the frozen 070 files and budget-constrained contrasts, offline with stdlib."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import runpy
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results" / "070"


def digest(path):
    if path.suffix == ".gz":
        data = gzip.decompress(path.read_bytes())
    else:
        data = path.read_bytes()
    if path.suffix != ".png":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def sources():
    files = {
        f
        for f in HERE.iterdir()
        if f.is_file() and f.suffix in {".py", ".md", ".csv", ".gz", ".png", ".json"}
    }
    files.update(
        ROOT / s
        for s in (
            "research/070.md",
            "research/policy069/panel_stats.csv",
            "research/policy069/transfer_curve.csv.gz",
            "research/policy069/transfer_effects.csv",
            "src/boostpaths/pursuitpair.py",
            "src/boostpaths/pursuit_base.py",
            "src/boostpaths/pursuit_search.py",
            "tests/test_pursuitpair.py",
            "research/protocols/070.md",
            "research/development-registry.csv",
            "research/review-061/reader.py",
            "research/maxbias/novel_sources.json",
            "research/confirm068/panel_stats.csv",
            "research/confirm068/prior.csv",
            "research/confirm068/external_curve.csv.gz",
            "research/confirm068/external_tasks.csv",
            "research/confirm068/external_target.csv",
            "src/boostpaths/pair_screen.py",
            "src/boostpaths/probepair.py",
            "tests/test_probepair.py",
            "src/boostpaths/blend_components.py",
            "src/boostpaths/blendpair.py",
            "src/boostpaths/development_registry.py",
            "tests/test_blendpair.py",
            "results/069/manifest.json",
        )
    )
    old = json.loads((ROOT / "results/069/manifest.json").read_text(encoding="utf-8"))
    for name, value in old["files"].items():
        if name.endswith(".py") or name == "env/regularization/uv.lock":
            assert digest(ROOT / name) == value, name
            files.add(ROOT / name)
    return dict(sorted((p.relative_to(ROOT).as_posix(), digest(p)) for p in files))


def check_signature(tag, run):
    version = runpy.run_path(str(HERE / "version70.py"))
    assert run["signature"] == version["measured"]() and run["tag"] == tag
    assert set(run["methods"]) == {
        "Pursuit",
        "Off",
        "Probe",
        "Force",
        "Gate",
        "CatWide",
    }


def simulated():
    pieces = {}
    sizes = {}
    keys = ("task", "panel", "repeat", "B", "model")
    run = json.loads((HERE / "laws_run.json").read_text(encoding="utf-8"))
    check_signature("laws", run)
    with gzip.open(HERE / "laws_curve.csv.gz", "rt", encoding="utf8") as src:
        for i, row in enumerate(csv.DictReader(src), start=1):
            k = tuple(row[name] for name in keys)
            last, spent = sizes.get(k, (-1, 0))
            assert int(row["step"]) == last + 1 and spent < 10**9
            assert int(row["p"]) <= 64 and int(row["fit_ns"]) >= spent
            sizes[k] = (last + 1, int(row["fit_ns"]))
            if int(row["fit_ns"]) <= 10**9:
                pieces[k] = row
    assert all(ns >= 10**9 for _, ns in sizes.values())
    assert i == run["points"] and len(pieces) == 1440 and run["jobs"] == 240
    with (HERE / "laws_kept.csv").open(encoding="utf8") as src:
        for row in csv.DictReader(src):
            k = tuple(row[name] for name in keys)
            kept = pieces.pop(k)
            assert all(
                kept[n] == row[n] for n in ("fit_ns", "step", "digest", "member_seed")
            )
            assert abs(float(kept["loss"]) - float(row["loss"])) < 1e-12
    assert not pieces
    for study in ("transfer", "laws"):
        meta = json.loads((HERE / (study + "_run.json")).read_text(encoding="utf-8"))
        with (HERE / (study + "_replay.csv")).open(encoding="utf-8") as f:
            checks = list(csv.DictReader(f))
            assert len(checks) == meta["jobs"]
            assert sum(int(r["points"]) for r in checks) == meta["points"]
            assert max(float(r["worst"]) for r in checks) < 1.0e-10
            assert max(float(r["logit_error"]) for r in checks) < 1.0e-11
            assert all(
                float(r["Oracle"]) <= min(float(r["Off"]), float(r["Force"])) + 1e-12
                for r in checks
            )


def primary():
    """Reconstruct task-level scores from every complete CPU checkpoint series."""
    collected = []
    target, rivals = "Pursuit", {"Gate", "CatWide"}
    for group, tasks, reps in (("transfer", 98, 4),):
        run = json.loads((HERE / (group + "_run.json")).read_text(encoding="utf-8"))
        check_signature(group, run)
        widths = {}
        identifiers = {}
        raw = {}
        previous = {}
        count = 0
        with gzip.open(
            HERE / (group + "_curve.csv.gz"), "rt", encoding="utf-8"
        ) as file:
            for r in csv.DictReader(file):
                count += 1
                key = r["task"], r["model"]
                j = int(r["B"]), int(r["repeat"])
                k = key, j
                p = int(r["p"])
                assert p == widths.setdefault(key[0], p)
                cap = (1 if p <= 64 else 3) * 10**9
                split = (key[0], j)
                ident = tuple(
                    r[name]
                    for name in (
                        "seed",
                        "train_hash",
                        "test_hash",
                        "fold_hash",
                        "data_hash",
                        "fallback",
                    )
                )
                assert ident == identifiers.setdefault(split, ident)
                step, ns, fallback = (
                    int(r["step"]),
                    int(r["fit_ns"]),
                    int(r["fallback"]),
                )
                i, ms, flag = previous.get(k, (-1, 0, fallback))
                assert i + 1 == step and ms <= ns and ms < cap and flag == fallback
                assert not fallback or step == 0
                assert step or ns == 0
                previous[k] = step, ns, fallback
                if ns <= cap:
                    raw.setdefault(key, {})[j] = float(r["loss"])
        assert all(
            (flag or ns >= (1 if widths[t] <= 64 else 3) * 10**9)
            for ((t, _), _), (_, ns, flag) in previous.items()
        )
        expected = {(b, i) for i in range(reps) for b in (64, 128)}
        names = {k[0] for k in raw}
        assert run["points"] == count and run["jobs"] == len(expected) * tasks
        assert set(raw) == {(t, m) for t in names for m in run["methods"]}
        assert len(names) == tasks and all(set(x) == expected for x in raw.values())
        scores = {k: statistics.mean(v.values()) for k, v in raw.items()}
        panel = "all"
        assert sum(v > 64 for v in widths.values()) == 14
        with (HERE / (group + "_effects.csv")).open(encoding="utf-8") as file:
            rows = [
                r
                for r in csv.DictReader(file)
                if r["metric"] == "loss"
                and r["panel"] == panel
                and r["B"] == "0"
                and r["scope"] == "normal"
                and r["rule"] == "cpu"
            ]
        assert {r["other"] for r in rows} == set(run["methods"]) - {target}
        for row in rows:
            other = row["other"]
            assert row["target"] == target and (row["primary"] == "True") == (
                other in rivals
            )
            a = [scores[t, target] for t in sorted(names)]
            b = [scores[t, other] for t in sorted(names)]
            diff = [x - y for x, y in zip(a, b, strict=True)]
            assert len(diff) == int(row["n"])
            for name, vec in (
                ("estimate", diff),
                ("target_mean", a),
                ("other_mean", b),
            ):
                assert abs(statistics.mean(vec) - float(row[name])) < 1e-12
            assert sum(x < -1e-12 for x in diff) == int(row["wins"])
            assert sum(x > 0.01 for x in diff) == int(row["bad"])
            collected.append(
                {"series": group, "seconds_p_le_64": 1, "seconds_p_gt_64": 3, **row}
            )
    assert sum(r["primary"] == "True" for r in collected) == 2 and len(collected) == 5
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=collected[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(collected)
    return buffer.getvalue()


def main(build):
    simulated()
    effects = primary()
    manifest = {
        "study": "070",
        "base": "062eb8c9df727ad5f7f4643dbc7d24247ebd6deb",
        "scope": "PursuitPairBoost on 98 known tasks outside its 67-task pilot. Separate controlled trials on 12 designs.",
        "target": "Log Loss of automatic pair projections against direct controls and matched Gate and CatBoost procedures, at one or three training CPU seconds per split depending on feature count.",
        "plan": "research/protocols/070.md",
        "hashing": "SHA-256 of PNG bytes or LF-normalized text, after gzip decompression where applicable",
        "files": sources(),
        "effects.csv": hashlib.sha256(effects.encode()).hexdigest(),
    }
    index = OUT / "manifest.json"
    dest = OUT / "effects.csv"
    if build:
        OUT.mkdir(exist_ok=True, parents=True)
        index.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        dest.write_text(effects, encoding="utf-8", newline="\n")
    stored = json.loads(index.read_text(encoding="utf-8"))
    if stored != manifest:
        names = stored["files"].keys() | manifest["files"].keys()
        changed = sorted(
            k for k in names if stored["files"].get(k) != manifest["files"].get(k)
        )
        raise ValueError(f"070 manifest mismatch: {changed}")
    if dest.read_text(encoding="utf-8") != effects:
        raise ValueError("Primary contrasts differ")
    print("070 verified", len(manifest["files"]), "files, budget comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    main(parser.parse_args().build)
