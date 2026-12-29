"""Audit 070 grouping and diagnostic tables without model estimates."""

import argparse
import itertools
import math
from collections import Counter, defaultdict

import units_groups as config
from units_summary import load, summaries


def equal(rows, expected):
    for a, b in zip(rows, expected, strict=True):
        assert a.keys() == b.keys()
        for k, v in b.items():
            if isinstance(v, float):
                assert math.isclose(float(a[k]), v, abs_tol=1e-14)
            else:
                assert a[k] == str(v), (k, a[k], v)


def check():
    outer, inner = config.inventory()
    index = {r["task"]: r for r in outer + inner}
    matrices = load("units_matrices")
    metadata = load("units_sources")
    assert len(outer) == 98 and len(inner) == 67 and len(index) == 165
    assert len({r["family"] for r in outer}) == 74
    assert len(matrices) == len(metadata) == 165
    assert len({r["task"] for r in matrices}) == 165
    for m, s, r in zip(matrices, metadata, outer + inner, strict=True):
        for k in ("task", "sha256", "n", "p"):
            assert m[k] == r[k]
        for k in ("task", "group", "panel"):
            assert s[k] == m[k]
        assert s["family69"] == r.get("family", "")
        assert m["n"] == m["unique_x"]
        assert m["panel"] == r.get("panel", "pilot")
    for field in ("sha256", "x_sha256", "rows_sha256", "rank_sha256"):
        assert len({bytes.fromhex(m[field]) for m in matrices}) == 165
    hashes = [
        bytes.fromhex(h) for item in metadata for h in item["raw_sha256"].split("|")
    ]
    assert len(hashes) == len(set(hashes)) == 167 and all(len(h) == 32 for h in hashes)
    assert {r["task"] for r in metadata if "|" in r["raw_sha256"]} == {
        "airports",
        "pima",
    }
    for rows, key, ngroups in [
        (load("units_groups"), "group", 27),
        (load("units_domains"), "theme", 36),
    ]:
        previous = defaultdict(set)
        for r, s in zip(rows, metadata[:98], strict=True):
            assert r["task"] == s["task"] and r["group"] == s[key] and r["reason"]
            previous[s["family69"]].add(r["group"])
        assert len(previous) == 74 and all(
            len(mapped) == 1 for mapped in previous.values()
        )
        assert len({r["group"] for r in rows}) == ngroups
    assert {
        m["group"] for m in metadata[:98] if index[m["task"]]["registry"] == "1"
    } == {"civic_frame"}
    pairs = load("units_pairs")
    expected = {
        (a["task"], b["task"])
        for a, b in itertools.combinations(matrices, 2)
        if a["p"] == b["p"]
    }
    observed = {}
    for row in pairs:
        key = row["task_a"], row["task_b"]
        expected.remove(key)
        assert row["p"] == index[key[0]]["p"] == index[key[1]]["p"]
        assert all(int(row[c]) == 0 for c in ("same_set", "same_rows", "same_ranks"))
        if int(row["shared_x"]):
            observed[key] = int(row["shared_x"])
    assert not expected and len(pairs) == 279
    assert observed == {("phdpub", "cars"): 3, ("nygarden", "cars"): 4}
    sites = load("units_sites")
    assert len(sites) == 10
    assert {
        (r["task_a"], r["task_b"], int(r["shared"])) for r in sites if int(r["shared"])
    } == {("nycrane", "nyhousing", 84)}
    assert Counter(r["area"] for r in sites) == {
        "nyc": 3,
        "winnipeg": 3,
        "colorado": 1,
        "edmonton": 3,
    }
    for path, rows in summaries().items():
        equal(load(path.removesuffix(".csv")), rows)
    weights = load("units_weights")
    for col in ("task", "family69", "theme", "group"):
        grouped = defaultdict(float)
        for r, w in zip(metadata[:98], weights, strict=True):
            grouped[r[col]] += float(w[col + "_weight"])
        assert all(math.isclose(v, 1 / len(grouped)) for v in grouped.values())
    assert sum(int(r["pilot_related"]) > 0 for r in weights) == 56
    assert len({r["group"] for r in weights if int(r["pilot_related"]) > 0}) == 18


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources", action="store_true", help="also reread all original local metadata"
    )
    parser.add_argument(
        "--matrices",
        action="store_true",
        help="also reload local matrix caches offline",
    )
    args = parser.parse_args()
    check()
    if args.sources or args.matrices:
        for path, rows in config.tables().items():
            equal(load(path.removesuffix(".csv")), rows)
    if args.matrices:
        import units_audit

        for path, rows in units_audit.build().items():
            equal(load(path.removesuffix(".csv")), rows)
    print(
        "OK: 165 matrices, 167 source digests, 279 comparable pairs, 10 site pairs, 74 -> 36 -> 27 groups."
    )


if __name__ == "__main__":
    main()
