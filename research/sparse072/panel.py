"""Rebuild 072 from local public source snapshots, with no model or result imports."""

import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from boostpaths import holdout_data, random_sources
from research.hybrid071.data import _partition, _profile_keys
from research.hybrid071.data import tasks as previous_tasks


_RESEARCH = Path(__file__).resolve().parents[1]
_CACHE = _RESEARCH.parent / "outputs/sparse072/panel"
_SKIP = {
    "constructed": "tictactoe cars chess mushroom grid maintenance auction balance",
    "prior_related": "optdigits",
    "definition": "failure lego placement wilt dresses",
    "sensor_missing": "secom scania",
    "temporal": "fbpaid itsupport seismic ozone8 nflot",
}
_EXPANDED = {
    "injury": "c9469f1fc58852d781a6a62a66da015672bd788f1170c162cde2cd055e610cd3",
    "email12": "dd07dba7434afea0b18c6b4a43f3f9e540ab3d6ac3a86e749e6d034f7380c1f0",
    "distance": "b46647e5b8cb004726d9ce38ddcae40a45868e158806548322c03b967636bd49",
    "miniboone": "7ce219bf4e853a493ba5da05c7041bdd1ed50a8295e96c63050c99f6cf87938b",
    "poland": "e19a00edd2bfb9951fde7f3b92d4bb777c519363b7885db2cc3c473f3c890e6c",
    "dota": "049977acf5d0bfbb82f11ac873faa30392565546d7a239758060329dae92d858",
    "twbank": "b2585d5ea35c71c50be1353b0f5699c6c456ef1e60779b46e2d2a2b44c5bbf87",
    "roads23": "0768243d04a5bc55ed2de95b79d91c83a1ef0bff6b7b8bcf644dcc6aab6b022c",
    "airports": "5a23e7f30f7bea3e681abf63d50de9dd828a5e6455cba293c4e19f05c1f97f33",
    "portal": "79f3ed9bd22c0c380814755a9851ec7823ab4a33077c3b60394f5957396c1d81",
    "gvu97": "32231a640dbf253f1b9cca0ae3a04b3992102e35bcef95ffc747bf113936c4ab",
    "abalone": "ba363d2e2f4526b356dc06996d1ff33b0a6e008e642e399edd0d46e6a072879a",
    "drybean": "215d91a7981fba93d5c1f558e1910fb23a314ae64daf779d785678fd77990bb2",
    "healthinsurance": "64cbaf94a944e73cbc97f95c76d2e69a692ca843bbe23893e8a324519f0c759c",
    "k401ksubs": "fd48d59da57cc17086db4aaa7443c1b7a35ab5eea23a8a4810f45d09c669bbfe",
    "benefits": "05d9cebffa9984ab57b8a75d308959fd4071f1168e8e4192a87296651f9276b2",
    "wells": "56c509a4a575371777b2fdeddc354a7250acb0219fde7b70bcbf52ec3769058f",
    "datacar": "d43ca9ab6ceb3dc3ab240f97396a4af855a8460e0ac34136482ded7f359c8c0a",
}


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


@lru_cache(maxsize=1)
def inventory():
    """Keep the first eligible primary source in each group in the 070 register."""
    excluded = {task: reason for reason, names in _SKIP.items() for task in names.split()}
    excluded.update(dict.fromkeys(previous_tasks(), "071"))
    matrices = {r["task"]: r for r in _csv(_RESEARCH / "renew070/units_matrices.csv")}
    registry = {}
    seen = {}
    for row in _csv(_RESEARCH / "renew070/units_sources.csv"):
        name = row["task"]
        family = row["family69"] or row["source"]
        if row["group"] == "civic_frame":
            family = "civic_frame"
        elif name in {"flying", "weather", "friends15", "filmfan", "comma"}:
            family = "538_surveys"
        elif name in {"caschools", "laarts"}:
            family = "ca_schools"
        if name in excluded:
            status = excluded[name]
        elif family in seen:
            status = "group:" + seen[family]
        else:
            seen[family] = name
            status = "include"
        registry[name] = dict(row, matrix=matrices[name], family=family, status=status)
    if len(registry) != len(matrices) or len(seen) != 84:
        raise ValueError("Unexpected 070 source register")
    return registry


def tasks() -> list[str]:
    return [t for t, row in inventory().items() if row["status"] == "include"]


def _digest(x, y):
    return hashlib.sha256(x.astype("<f8").tobytes() + y.astype("i1").tobytes()).hexdigest()


def _local(path):
    if not path.is_file():
        raise FileNotFoundError(f"Restore the public snapshot from the original study: {path}")
    return path


@lru_cache(maxsize=1)
def _loaders():
    # Historical scripts use sibling imports and extend sys.path at import time.
    saved = sys.path.copy()
    try:
        sys.path[:0] = [str(_RESEARCH / sub) for sub in ("auto064", "signal066")]
        from research.auto064 import public64, further64, third64
        from research.decision065 import panel65
        from research.signal066 import panel66
        from research.confirm068 import academic68, bench68
        from research.maxbias import novel
    finally:
        sys.path[:] = saved
    return public64, further64, third64, panel65, panel66, academic68, bench68, novel


def _expand(name, x, y, stream, i):
    """Replay the historical choice of one row per X and check the old 3000 cap."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8)
    if stream is None:  # 061 used first occurrence, then a different sampling stream.
        order, sample_seed = np.arange(len(y)), [61031, i]
    else:
        order = np.random.default_rng([stream, i, 0]).permutation(len(y))
        sample_seed = [stream, i, 1]
    first = np.unique(_profile_keys(x)[order], return_index=True)[1]
    keep = np.sort(order[first])

    def subset(limit):
        if len(keep) <= limit:
            return keep
        return np.sort(np.random.default_rng(sample_seed).choice(keep, limit, replace=False))

    old = subset(3000)
    if _digest(x[old], y[old]) != inventory()[name]["matrix"]["sha256"]:
        raise ValueError(f"{name}: 070 control matrix mismatch")
    selected = subset(15000)
    return x[selected], y[selected]


def _rebuild(name):
    public, further, third, p65, p66, academic, bench, novel = _loaders()
    entry = inventory()[name]
    source = entry["manifest"]
    if source == "development-registry.csv":
        module = holdout_data if name in holdout_data.TASKS else random_sources
        _local(module._CACHE / f"{module._SOURCES[name].uci_id}.csv")
        return module.load_task(name)
    if source == "maxbias/novel_sources.json":
        record = next(r for r in json.loads(novel.MANIFEST.read_text("utf8")) if r["task"] == name)
        i = record["id"]
        _local(novel.CACHE / f"{i}.csv")
        raw = novel._bytes(i, record["sha256"])
        if record["stats"]["unique"] <= 3000:
            return novel._prepare(i, raw)[0][1:]
        # The two larger 061 files are complete. Preserve numeric parsing and column order.
        cells = np.array(list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))[1:], dtype=object)
        if i == 1:
            x = np.column_stack((cells[:, 0, None] == ["F", "I", "M"], cells[:, 1:-1]))
        elif i == 602:
            x = cells[:, :-1]
        else:
            raise ValueError(name)
        y = [novel.SPECS[i][-1](v) for v in cells[:, -1]]
        return _expand(name, x, y, None, i)
    if source == "auto064/public_sources.py":
        spec = next(s for s in public.SOURCES if s.name == name)
        _local(public.CACHE / (spec.pointer.split("/")[-1] + ".csv"))
        data, _ = public._read(spec, public._bytes(spec))
        return _expand(name, *public._encode(spec, data), 640413, spec.index)
    if source in {"auto064/further_sources.csv", "auto064/third_sources.csv"}:
        m = further if "further" in source else third
        i, spec = next((i, s) for i, s in enumerate(m.SPECS, 1) if s.name == name)
        manifest = {r["source"]: r for r in _csv(_RESEARCH / source)}
        for pointer in spec.sources.split():
            _local(m.CACHE / (pointer.split("/")[-1] + ".csv"))
        if m is further:
            data, _ = m._read(spec, manifest)
            return _expand(name, *m._encode(data, spec), 640514, i)
        arrays, _ = m._profiles(m._raw(spec, manifest[spec.sources]), spec)
        return _expand(name, *arrays, m.STREAM, i)
    rows = _csv(_RESEARCH / source)
    i, row = next((i, r) for i, r in enumerate(rows, 1) if r["task"] == name)
    if entry["panel"] == "late65":
        for r in rows:
            if r["task"] == name:
                _local(p65.CACHE / r["filename"])
                p65._files(r)
        x, y = getattr(p65, "_" + name)()
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
        complete = ~np.isnan(x).any(axis=1)
        return _expand(name, x[complete], y[complete], p65.STREAM, p65.TASKS.index(name) + 1)
    if entry["panel"] == "late66":
        _local(p66.CACHE / (name + ".csv"))
        _, _, x, y = p66._parse(p66._raw(row), i, name)
        return _expand(name, x, y, p66.STREAM, i)
    if source == "confirm068/academic_sources.csv":
        return academic._parse(row, academic._raw(row, offline=True), i)[0][1:]
    if source == "confirm068/bench_sources.csv":
        _local(bench.CACHE / row["filename"])
        _, (_, x, y) = bench.raw(i, name, bench.source(row))
        return _expand(name, x, y, bench.STREAM, i)
    raise ValueError(name)


def _matrix(name, rebuild=False):
    if name not in tasks():
        raise ValueError(f"Unknown 072 task: {name}")
    path = _CACHE / f"{name}.npz"
    write = rebuild or not path.exists()
    if write:
        x, y = _rebuild(name)
        x, y = np.ascontiguousarray(x, dtype=np.float64), np.asarray(y, dtype=np.int8)
    else:
        with np.load(path, allow_pickle=False) as archive:
            x, y = archive["x"], archive["y"]
    ref = inventory()[name]["matrix"]
    expected = _EXPANDED.get(name, ref["sha256"])
    if (x.ndim != 2 or x.dtype != np.float64 or y.dtype != np.int8
            or not 200 <= len(y) <= 15000 or y.shape != (len(x),) or x.shape[1] != int(ref["p"])
            or not np.isfinite(x).all() or set(y) != {0, 1} or _digest(x, y) != expected):
        raise ValueError(f"{name}: unexpected prepared matrix")
    if write:
        _CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=_CACHE) as tmp:
            staged = Path(tmp) / path.name
            np.savez(staged, x=x, y=y)
            staged.replace(path)
    return x, y


def load_split(name: str, seed: int):
    """75/25 profile holdout. Return X_train, y_train, X_test, y_test."""
    x, y = _matrix(name)
    # Repeated concrete formulations at different ages form one group.
    keys = _profile_keys(x[:, :-1] if name == "concrete" else x)
    train, test = _partition(keys, seed)
    if any(set(y[i]) != {0, 1} for i in (train, test)):
        raise ValueError(f"{name}: only one class for seed {seed}")
    return x[train], y[train], x[test], y[test]


if __name__ == "__main__":
    for task in tasks():
        features, labels = _matrix(task, rebuild=True)
        print(task, *features.shape, int(labels.sum()), _digest(features, labels), flush=True)
