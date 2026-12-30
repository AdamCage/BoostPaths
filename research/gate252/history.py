"""Ретроспектива 249–251 по первым настройкам. Только стандартная библиотека."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import comb, isfinite
from pathlib import Path
from statistics import correlation, mean, median
import struct


RESULTS = Path(__file__).resolve().parents[2] / "results"
OUTPUT = RESULTS / "252/history.csv"
MODELS = ("shared", "common", "catboost", "lightgbm", "xgboost")
COUNTS = {249: 22, 250: 25, 251: 31}
EPS = 1.e-12
FILES = ("protocol.json", "validation.jsonl", "evaluations.jsonl")
# Byte digests from the three archived manifests, in FILES order.
HASHES = {
    249: ("aa1b7039f6d6106578c0b560a7f391bde952db9f81c4f65b4694c55d0d0cc9f7",
          "77d894f4bf4c2e506dfa7d9150bf8909e856cb48ccec09f90f0e25c350f17862",
          "96fb36d0c2176084c6ad015c25ec5c06b327bf2c9277bae71e0577b40c4e26a8"),
    250: ("611c069db33aae02cb8cb8aa5e5e7d1d79675ed51474187c3ef2a37ebdd38706",
          "03711fe6bce372b9f13a2175e0a3dd74dcc37ef20b6de4793cb9d27e2f528ab6",
          "9531fb167991224638e542ccae2d8469fb27681ce003267f08ef6feb86dcc59c"),
    251: ("11d3c88664baa7bbfbd7417750d0ff7708614c4a3ae20de181e0a1c7e3dfb9b3",
          "7c5330038e08d8ecb556fbb455054ed2f8b4a94115f6d9c9a280ca7f39fefa7d",
          "c9fe99e3e6751ba3bdda013c5f6038585cfeb1694cd9498a14a2f6a2c3fa28aa"),
}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read(series, name):
    path = RESULTS / str(series) / name
    raw = path.read_bytes()
    if name.endswith(".jsonl"):
        raw = raw.replace(b"\r\n", b"\n")
    _require(sha256(raw).hexdigest() == HASHES[series][FILES.index(name)], f"SHA-256 {path}")
    if name == FILES[0]:
        return json.loads(raw)
    records = {}
    for line in raw.splitlines():
        item = json.loads(line)
        key = tuple(item["key"])
        _require(key not in records, f"Duplicate {key}")
        records[key] = item
    return records


def _design(parts):
    _require(len(parts) == 3 and len({p["groups"][2] for p in parts}) == 1
             and len({(p["groups"][0], p["groups"][1]) for p in parts}) == 3
             and len({(p["n"][2], p["positive"][2]) for p in parts}) == 1
             and len({tuple(p["groups_x"]) for p in parts}) == 1, "Split pairing")
    fields = len(set(parts[0]["groups_x"]))
    for p in parts:
        _require(len(p["groups_x"]) == p["width"] and set(p["groups_x"]) == set(range(fields))
                 and fields >= 4 and len(p["n"]) == len(p["positive"]) == 3
                 and all(n >= 100 and 0 < k < n for n, k in zip(p["n"], p["positive"])), "Design")
    return fields


def _check_path(model, path, wanted):
    curve = path["curve"]
    _require(path["params"] == wanted and 1 <= len(curve) <= 1536
             and all(isfinite(x) and x >= 0 for x in curve), "Validation path")
    digest = sha256(struct.pack(f"<{len(curve)}d", *curve)).hexdigest()
    best = 0
    for i, loss in enumerate(curve):
        _require(i - best <= 50, "Past patience")
        if loss < curve[best]:
            best = i
    _require(digest == path["hash"] and path["rounds"] == best + 1
             and path["best"] == curve[best] and len(curve) == min(1536, best + 51)
             and 1 <= path["kept"] <= best + 1 and (model == "lightgbm" or path["kept"] == best + 1)
             and abs(path["checked"] - curve[best]) < 2.e-5, "Invalid stopping point")


def _topology(s):
    n, pairs, selected, axis = s["nodes"], s["pairs"], s["selected"], s["best"]
    _require(0 <= s["xor"] <= pairs <= n and s["used"] == n and s["actual"] == pairs
             and 0 <= axis <= selected and isfinite(selected)
             and abs(s["gain"] - selected) <= 1.e-6 * (1. + abs(selected)), "Structure")
    return dict(strength=(selected - axis) / selected if selected else 0.,
                pair_rate=pairs / n if n else 0., xor_rate=s["xor"] / n if n else 0.)


def _one_split(series, fields, grid, paths, fits):
    """Choose using validation only. The test score uses the already stopped model."""
    result = {}
    design = set()
    for model in MODELS:
        path = paths[model]
        _check_path(model, path, grid[model][0])
        entry = fits[model]["entries"][0]
        _require(entry["index"] == 0 and entry["valid"] == path["digest"], "First model mismatch")
        if series == 251:
            first = fits[model]["results"]["first"]
            _require(first["weights"] == [1.] and first["score"] == entry["score"], "First mixture")
        else:
            first = entry
        display = first["display"]
        design.add(display["design"])
        _require(0 <= display["size"] <= 32 * fields and 0 <= display["free10"] <= display["fixed10"] <= 32
                 and 0 <= display["error"] <= (5.e-4 if model == "xgboost" else 1.e-8), "Attribution")
        loss = first["score"]["loss"]
        _require(isfinite(loss) and loss >= 0, "Test score")
        result[model] = loss
        result[model + "_frac"] = display["size"] / (32 * fields)
        result[model + "_fixed10"] = display["fixed10"] / 32
        result[model + "_free10"] = display["free10"] / 32
        if model in MODELS[:2]:
            result[model + "_valid"] = path["checked"]
            topology = _topology(entry["structure"])
            if model == "shared":
                _require(topology["strength"] == topology["pair_rate"] == 0, "Unexpected pair")
            else:
                result.update(topology)
    _require(len(design) == 1, "Attribution design mismatch")
    delta = result["common_valid"] - result["shared_valid"]
    a, b = paths["shared"], paths["common"]
    step = min(a["rounds"], b["rounds"]) - 1
    equal_step = b["curve"][step] - a["curve"][step]
    result.update(valid_delta=delta, test_delta=result["common"] - result["shared"],
                  choose_min=result["common" if delta < -EPS else "shared"],
                  choose_step=result["common" if equal_step < -EPS else "shared"])
    return result


def rows():
    """Каждый источник имеет один голос после усреднения по трём разрезам."""
    result = []
    settings, implementations = {}, {}
    sources, tests = set(), set()
    for series, count in COUNTS.items():
        doc, val, test = (_read(series, name) for name in FILES)
        meta = doc["meta"]
        _require(len(meta) == count and set(meta) == set(doc["grid"]) and doc["cap"] == 1536
                 and doc["seed"] == 1000 * series + 11 and set(MODELS) <= set(doc["modes"]), "Protocol")
        keys = {(t, j, m) for t in meta for j in range(3) for m in doc["modes"]}
        _require(set(val) == set(test) == keys, "Journal coverage")
        for file in ("model.py", "kernel.py", "__init__.py"):
            value = doc["files"]["src/boostpaths/shared_paths/" + file]
            _require(implementations.setdefault(file, value) == value, "SharedBoost version")
        for task, parts in sorted(meta.items()):
            fields = _design(parts)
            outer = parts[0]["groups"][2]
            _require(task not in sources and outer not in tests, "Repeated source or test digest")
            sources.add(task)
            tests.add(outer)
            splits = []
            for j, grid in enumerate(doc["grid"][task]):
                for model in MODELS:
                    first = grid[model][0]
                    _require(settings.setdefault(model, first) == first, "Changed configuration")
                paths = {m: val[task, j, m]["paths"][0] for m in MODELS}
                fits = {m: test[task, j, m] for m in MODELS}
                splits.append(_one_split(series, fields, grid, paths, fits))
            _require(len(splits) == 3, "Incomplete grid")
            row = dict(series=series, task=task, fields=fields, test_size=parts[0]["n"][2])
            row.update({name: mean(r[name] for r in splits) for name in splits[0]})
            row["valid_wins"] = sum(r["valid_delta"] < -EPS for r in splits)
            result.append(row)
    _require(len(result) == 78 and {**settings["shared"], "mode": "common"} == settings["common"],
             "Inconsistent history")
    return result


def _comparison(items, left, right):
    delta = [r[left] - r[right] for r in items]
    wins, losses = sum(x < -EPS for x in delta), sum(x > EPS for x in delta)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)
    return dict(wins=wins, ties=len(delta)-n, losses=losses,
                mean=mean(delta), median=median(delta), sign_p=p,
                loo_high=(sum(delta)-min(delta))/(len(delta)-1))


def summary():
    """Величины для проверки записки без округления промежуточного CSV."""
    sources = rows()
    comparisons = {m+"-"+r: _comparison(sources, m, r) for m in MODELS[:2] for r in MODELS[2:]}
    for key in ("common", "choose_min", "choose_step"):
        comparisons[key+"-shared"] = _comparison(sources, key, "shared")
        if key != "common":
            comparisons[key+"-common"] = _comparison(sources, key, "common")
    means = {k: mean(r[k] for r in sources) for k in sources[0] if k not in ("series", "task")}
    rho = {k: correlation([r[k] for r in sources], [r["test_delta"] for r in sources], method="ranked")
           for k in ("strength", "pair_rate", "xor_rate", "valid_delta")}
    valid = [r for r in sources if r["valid_delta"] < -EPS]
    strong = [r for r in valid if r["strength"] > median(row["strength"] for row in sources)]
    upper = sorted(sources, key=lambda r: r["strength"], reverse=True)[:20]
    groups = {series: [r for r in sources if r["series"] == series] for series in COUNTS}
    groups.update(valid=valid, strong_valid=strong, top20=upper)
    return dict(comparisons=comparisons, means=means, spearman=rho,
                subgroups={key: _comparison(g, "common", "shared") for key, g in groups.items()})


def render():
    buf = StringIO(newline="")
    records = rows()
    writer = csv.DictWriter(buf, fieldnames=tuple(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create history.csv once")
    args = parser.parse_args()
    expected = render()
    if args.build:
        with OUTPUT.open("xb") as target:
            target.write(expected)
    _require(OUTPUT.read_bytes() == expected, "history.csv differs from the archived inputs")
    print("Verified 78 sources, 234 splits, 1170 first trajectories")


if __name__ == "__main__":
    main()
