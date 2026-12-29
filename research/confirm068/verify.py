"""Verify the frozen 068 files and budget-constrained contrasts, offline with stdlib."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results" / "068"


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
            "research/068.md",
            "research/protocols/068.md",
            "research/development-registry.csv",
            "research/review-061/reader.py",
            "research/maxbias/novel_sources.json",
            "research/explore067/source_stats.csv",
            "research/explore067/transfer_curve.csv.gz",
            "src/boostpaths/blend_components.py",
            "src/boostpaths/blendpair.py",
            "src/boostpaths/development_registry.py",
            "tests/test_blendpair.py",
            "results/067/manifest.json",
        )
    )
    old = json.loads((ROOT / "results/067/manifest.json").read_text(encoding="utf-8"))
    for name, value in old["files"].items():
        if name.endswith(".py") or name == "env/regularization/uv.lock":
            assert digest(ROOT / name) == value, name
            files.add(ROOT / name)
    return dict(sorted((p.relative_to(ROOT).as_posix(), digest(p)) for p in files))


def check_signature(tag, run):
    files = [
        HERE / "budget68.py",
        HERE / "panel68.py",
        HERE / "plan.md",
        HERE / "families.csv",
        HERE / "groups.md",
        HERE / "panel_stats.csv",
        HERE / "polls_plan.md",
        HERE / "worldraw68.py",
        HERE / "civic_second.md",
        HERE / "prior.csv",
    ]
    for part in ("academic", "bench", "civic", "world"):
        for suffix in ("68.py", "_plan.md", "_sources.csv", "_stats.csv"):
            files.append(HERE / (part + suffix))
    files.extend(
        ROOT / "src" / "boostpaths" / name
        for name in ("blend_components.py", "blendpair.py")
    )
    files.append(ROOT / "results/067/manifest.json")
    data = b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)
    assert hashlib.sha256(data).hexdigest() == run["signature"] and run["tag"] == tag


def primary():
    """Reconstruct task-level scores from every complete CPU checkpoint series."""
    collected = []
    target, rivals = "Blend", {"Gate", "CatWide"}
    for group, tasks, reps in (("external", 46, 6),):
        run = json.loads((HERE / (group + "_run.json")).read_text(encoding="utf-8"))
        check_signature(group, run)
        assert set(run["methods"]) == {
            target,
            *rivals,
            "Signal",
            "Fresh",
            "Always",
            "Off",
            "GateFull",
            "CatPath",
        }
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
        assert sum(v > 64 for v in widths.values()) == 8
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
    assert sum(r["primary"] == "True" for r in collected) == 2 and len(collected) == 8
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=collected[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(collected)
    return buffer.getvalue()


def main(build):
    effects = primary()
    manifest = {
        "study": "068",
        "base": "062eb8c9df727ad5f7f4643dbc7d24247ebd6deb",
        "scope": "Frozen BlendPairBoost from 067, external evaluation on 46 new tasks in 22 groups.",
        "target": "Log Loss of automatic replay against direct controls and matched Gate and CatBoost procedures, at one or three training CPU seconds per split depending on feature count.",
        "plan": "research/protocols/068.md",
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
        raise ValueError(f"068 manifest mismatch: {changed}")
    if dest.read_text(encoding="utf-8") != effects:
        raise ValueError("Primary contrasts differ")
    print("068 verified", len(manifest["files"]), "files, budget comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    main(parser.parse_args().build)
