"""Frozen 068 academic survey and field datasets. No model selection or training."""

import argparse
import csv
import io
import re
import time
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "outputs" / "confirm068" / "academic"
PLAN = HERE / "academic_plan.md"
SOURCES = HERE / "academic_sources.csv"
STATS = HERE / "academic_stats.csv"
PLAN_SHA = "f3d16790ca505db227d7c8c3c2226c321319da3e7b7b8a1c9e5062b28fc736aa"
SOURCES_SHA = "5958b233974697a03b79e5ee81a83a39e873f3afb5f652ea9d3a07d680336d26"
STREAM = 680117


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def _sources():
    for path, digest in ((PLAN, PLAN_SHA), (SOURCES, SOURCES_SHA)):
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"{path.name} differs from the frozen design")
    return _csv(SOURCES)


def _prior():
    """Compare public metadata only. The 065 artificial benchmarks are also blocked."""
    base = HERE.parent
    names = {r["task"] for r in _csv(base / "decision065/known_tasks.csv")}
    if len(names) != 93:
        raise ValueError("Unexpected pre-065 registry")
    pre65 = set(names)
    for folder in ("decision065", "signal066"):
        for row in _csv(base / folder / "panel_stats.csv"):
            if row["status"] == "include" and row["task"] not in {"madelon", "climate"}:
                names.add(row["task"])
    if len(names) != 119 or not pre65 <= names:
        raise ValueError("Unexpected pre-068 applied panel")
    files = [
        "development-registry.csv",
        "maxbias/novel_sources.json",
        "auto064/public_sources.py",
        "auto064/further_sources.csv",
        "auto064/further_stats.csv",
        "auto064/third_sources.csv",
        "auto064/third_stats.csv",
        "decision065/panel_sources.csv",
        "decision065/panel_stats.csv",
        "signal066/panel_sources.csv",
        "signal066/panel_stats.csv",
    ]
    text = "\n".join((base / name).read_text(encoding="utf8") for name in files)
    ids = set(re.findall(r"(?<![\w-])[\w-]+(?![\w-])", text.casefold()))
    ids.update(re.findall("[0-9a-f]{64}", text.casefold()))
    return names | ids


def _raw(row, offline):
    path = CACHE / (row["task"] + ".csv")
    download = not path.exists()
    if download:
        if offline:
            raise FileNotFoundError(path)
        CACHE.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urlopen(row["url"], timeout=45) as src:
                    data = src.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed raw data: {path.name}")
    if download:
        with NamedTemporaryFile(dir=CACHE, delete=False) as out:
            out.write(data)
        Path(out.name).replace(path)
    return data


def _order(n, i, k):
    return np.random.default_rng([STREAM, i, k]).permutation(n)


def _representatives(x, i):
    order = _order(len(x), i, 0)
    _, first, groups, sizes = np.unique(
        x[order], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    chosen = np.sort(order[first])
    if len(chosen) > 3000:
        chosen = np.sort(chosen[_order(len(chosen), i, 1)[:3000]])
    return chosen, order, groups.ravel(), sizes


def _separates(x, y):
    if len(np.unique(y)) != 2:
        return True
    neg, pos = x[y == 0], x[y == 1]
    return bool(
        np.any(neg.max(axis=0) < pos.min(axis=0))
        or np.any(pos.max(axis=0) < neg.min(axis=0))
    )


def _parse(row, data, i):
    name = row["task"]
    num = row["numeric"].split()
    cat = row["categorical"].split()
    target = row["target"]
    keys = ["rownames"]
    if name == "resumecall":
        keys.append("ad_id")
    if name == "hghpat":
        keys.extend(["year", "obsno"])
    columns = keys + num + cat + [target]
    if len(set(columns)) != len(columns):
        raise ValueError(f"{name}: repeated fields")
    d = pd.read_csv(
        io.BytesIO(data), usecols=columns, dtype=str, na_values=["?", "unknown"]
    )
    if len(d) != int(row["rows"]):
        raise ValueError(f"{name}: raw row count changed")
    stats = dict.fromkeys(
        [
            "task",
            "raw",
            "eligible",
            "complete",
            "unique",
            "conflicts",
            "n",
            "p",
            "zeros",
            "ones",
            "sensitive",
            "high",
            "status",
            "sha256",
        ],
        "",
    )
    stats.update(task=name, raw=len(d))
    if name == "hghpat":
        # The snapshot has 1..5 in year and negative fractional numbers of patents.
        # Neither an inferred year transformation nor a column swap was prespecified.
        stats.update(status="year_pat_schema")
        return None, stats
    d = d.dropna(subset=keys)
    d = d.loc[~d.duplicated("rownames", keep=False)].copy()
    if name == "resumecall":
        d = d.iloc[_order(len(d), i, 2)].drop_duplicates("ad_id").sort_index().copy()
    stats.update(eligible=len(d))
    for col in num:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if name == "resumecall":
        d = d.loc[d["education"] != 0].copy()
    if name == "kakadu":
        # Werner survey scale 1..5. One out-of-range code. tvenv is 1..9 by design.
        d = d.loc[d["future"].between(1, 5)].copy()
    d = d.dropna(subset=num + cat + [target])
    d = d.loc[np.isfinite(d[num]).all(axis=1)]
    label = {row["negative"]: 0, row["positive"]: 1}
    if set(d[target]) != set(label):
        raise ValueError(f"{name}: unrecognized or missing class")
    y = d[target].map(label).to_numpy(dtype=np.int64)
    vectors = [d[num].to_numpy(dtype=np.float64)]
    for col in cat:
        values = d[col].to_numpy(dtype=str)
        vectors.append(values[:, None] == np.unique(values)[None, :])
    x = np.concatenate(vectors, axis=1)
    x = np.ascontiguousarray(x[:, np.ptp(x, axis=0) > 0])
    x[x == 0] = 0
    complete = len(y)
    separated = _separates(x, y)
    keep, order, groups, sizes = _representatives(x, i)
    positives = np.bincount(groups, weights=y[order])
    conflicts = int(((positives > 0) & (positives < sizes)).sum())
    x, y = x[keep], np.ascontiguousarray(y[keep])
    x = np.ascontiguousarray(x[:, np.ptp(x, axis=0) > 0])
    n, p = x.shape
    zeros, ones = np.bincount(y, minlength=2).tolist()
    minority = min(zeros, ones)
    unique = len(sizes)
    reasons = [
        tag
        for tag, fail in (
            ("separation", separated or _separates(x, y)),
            ("size", n < 256),
            ("columns", not 2 <= p <= 600),
            ("compression", unique * 5 < complete),
            ("minority", minority < 20 or 20 * minority < n),
        )
        if fail
    ]
    stats.update(
        complete=complete,
        unique=unique,
        conflicts=conflicts,
        n=n,
        p=p,
        zeros=zeros,
        ones=ones,
        sensitive=int(5 * unique < 4 * complete),
        high=int(p > 64),
        status="+".join(reasons) or "include",
        sha256=sha256(x.astype("<f8").tobytes() + y.astype("i1").tobytes()).hexdigest(),
    )
    return (name, x, y), stats


def _load(offline=False, freeze=False):
    seen = _prior()
    outputs, stats = [], []
    for i, row in enumerate(_sources(), 1):
        output, record = _parse(row, _raw(row, offline), i)
        ids = {
            row["task"].casefold(),
            row["source"].split("/")[-1].casefold(),
            row["sha256"],
            record["sha256"],
        } - {""}
        if seen & ids:
            raise ValueError(f"Source collision: {seen & ids}")
        seen.update(ids)
        stats.append(record)
        if record["status"] == "include":
            outputs.append(output)
    if freeze:
        with STATS.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=stats[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(stats)
    if _csv(STATS) != [{k: str(v) for k, v in rec.items()} for rec in stats]:
        raise ValueError("Snapshot and academic_stats.csv disagree")
    return outputs


def panels() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Materialize and verify all accepted (name, C float64 X, int64 y) in frame order."""
    return _load()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--offline", action="store_true", help="Require every source in local cache"
    )
    cli.add_argument(
        "--freeze", action="store_true", help="Write initial stats, refusing overwrite"
    )
    args = cli.parse_args()
    result = _load(args.offline, args.freeze)
    print(
        f"Accepted {len(result)} of {len(_sources())}. Verified metadata, raw and matrix hashes."
    )
    for name, x, y in result:
        print(f"{name:12} n={len(y):4d} p={x.shape[1]:3d} positives={y.sum():4d}")
