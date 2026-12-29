"""Cross-check benchmark panel with tabular readers and dictionary profile grouping."""

import csv
import gzip
import io
from collections import Counter
from datetime import datetime
from itertools import islice
from zipfile import ZipFile

import bench68 as bench
import numpy as np


def first(rows, k):
    counts = Counter(r[k] for r in rows)
    return [r for r in rows if r[k] and counts[r[k]] == 1]


def records(f, filename, separator=",", header=True, limit=None):
    with f.open(filename) as stream:
        lines = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        if header:
            return list(islice(csv.DictReader(lines, delimiter=separator), limit))
        return [r for r in csv.reader(lines, delimiter=separator) if r]


def independent(task, path, i):
    if task == "so2019":
        keys = [
            "Respondent",
            "Age",
            "Country",
            "EdLevel",
            "Employment",
            "OrgSize",
            "YearsCode",
            "Hobbyist",
        ]
        with path.open(encoding="utf-8-sig", newline="") as src:
            d = [{k: r[k] for k in keys} for r in csv.DictReader(src)]
        return first(d, "Respondent"), ["Age"], keys[2:-1], "Hobbyist", "yes"
    with ZipFile(path) as f:
        if task == "biodeg":
            return records(f, "biodeg.csv", ";", False), list(range(41)), [], 41, "rb"
        if task == "dresses":
            d = bench.dresses(f).to_dict("records")
            return (
                first(d, "Dress_ID"),
                [],
                ["Style", "Price", "Size", "Season", "NeckLine", "SleeveLength"],
                "Recommendation",
                "1",
            )
        if task == "wikihe":
            return (
                records(f, "wiki4HE.csv", ";"),
                ["AGE", "YEARSEXP"],
                ["GENDER", "DOMAIN", "PhD", "UNIVERSITY"],
                "USERWIKI",
                "1",
            )
        if task == "oulad":
            d = records(f, "studentInfo.csv")
            order = np.random.default_rng([680117, i, 2]).permutation(len(d))
            one = {}
            for pos in order:
                one.setdefault(d[pos]["id_student"], pos)
            assert len(one) == 28785
            cols = [
                "code_module",
                "code_presentation",
                "region",
                "highest_education",
                "imd_band",
                "age_band",
            ]
            return (
                [d[k] for k in sorted(one.values())],
                ["num_of_prev_attempts", "studied_credits"],
                cols,
                "gender",
                "f",
            )
        if task == "fbpaid":
            return (
                records(f, "dataset_Facebook.csv", ";"),
                ["Post Hour"],
                ["Type", "Category", "Post Month", "Post Weekday"],
                "Paid",
                "1",
            )
        if task == "itsupport":
            items = {}
            with f.open("incident_event_log.csv") as data:
                for pos, r in enumerate(
                    csv.DictReader(io.TextIOWrapper(data, newline=""))
                ):
                    number = r["number"]
                    key = int(r["sys_mod_count"]), pos
                    old = items.get(number, (key, r, key, r["knowledge"]))
                    start, base, last, flag = old
                    if key < start:
                        start, base = key, r
                    if key > last:
                        last, flag = key, r["knowledge"]
                    items[number] = start, base, last, flag
            out = []
            for _, r, _, y in sorted(items.values(), key=lambda z: z[0][1]):
                t = datetime.strptime(r["opened_at"], "%d/%m/%Y %H:%M")
                out.append({**r, "Y": y, "m": t.month, "wd": t.weekday(), "hr": t.hour})
            return (
                out,
                ["m", "wd", "hr"],
                ["contact_type", "category", "subcategory", "impact", "urgency"],
                "Y",
                "true",
            )
        if task == "usc90":
            cat = [
                "dAge",
                "iCitizen",
                "iClass",
                "iEnglish",
                "dHour89",
                "dHours",
                "dIndustry",
                "iLang1",
                "iMarital",
                "dOccup",
                "dPOB",
                "iSchool",
                "dWeek89",
                "iYearsch",
            ]
            with f.open("USCensus1990.data.txt") as stream:
                reader = csv.DictReader(io.TextIOWrapper(stream, newline=""))
                d = [
                    {k: r[k] for k in ["caseid", "iSex", *cat]}
                    for r in islice(reader, 100000)
                ]
            assert {r["iSex"] for r in d} == {"0", "1"}
            return first(d, "caseid"), [], cat, "iSex", "1"
        if task == "gvu97":
            d = []
            for line in (
                gzip.decompress(f.read("final_general.dat.gz")).decode().splitlines()
            ):
                r = line.split(" ")
                if len(r) != 72:
                    continue
                for j in (1, 21, 33):
                    if r[j] == "0":
                        r[j] = ""
                for j in (18, 21, 31, 32, 33, 36, 70):
                    if r[j] == "98":
                        r[j] = ""
                d.append(r)
            return d, [1], [18, 21, 31, 32, 33, 36, 70], 20, "1"
        if task == "seismic":
            vals = f.read("seismic-bumps.arff").decode("latin1").splitlines()
            d = [r.split(",") for r in vals if r and r[0] not in "%@"]
            return d, [3, 4, 5, 6, *range(8, 18)], [0, 1, 2, 7], 18, "1"
        if task == "ozone8":
            d = records(f, "eighthr.data", header=False)
            assert {r[73] for r in d} == {"0.", "1."}
            return first(d, 0), list(range(1, 73)), [], 73, "1."
    raise ValueError(task)


def crosscheck(i, src, stats, task, x, y):
    assert task == src["task"] == stats["task"]
    rows, num, cat, target, yes = independent(task, bench.CACHE / src["filename"], i)
    assert len(rows) == int(stats["eligible"])
    results = []
    for r in rows:
        v = [str(r[k]).strip().lower() for k in [*num, *cat, target]]
        if any(s in ("", "?", "null", "none", "na", "nan") for s in v):
            continue
        results.append(
            ((*map(float, v[: len(num)]), *v[len(num) : -1]), int(v[-1] == yes))
        )
    n = len(results)
    assert n == int(stats["complete"]), (n, stats["complete"])
    labelsets = {}
    keep = {}
    for pos in np.random.default_rng([680117, i, 0]).permutation(n):
        k, v = results[pos]
        labelsets.setdefault(k, set()).add(v)
        keep.setdefault(k, pos)
    assert len(keep) == int(stats["unique"])
    assert sum(len(s) > 1 for s in labelsets.values()) == int(stats["conflicts"])
    chosen = sorted(keep.values())
    if len(chosen) > 3000:
        chosen = sorted(
            np.random.default_rng([680117, i, 1]).choice(chosen, 3000, replace=False)
        )
    a = [results[k] for k in chosen]
    np.testing.assert_array_equal(y, [r[1] for r in a])
    raw = [r[0] for r in a]
    cols = []
    for j in range(len(num) + len(cat)):
        u = [r[j] for r in raw]
        values = sorted(set(u))
        if len(values) < 2:
            continue
        if j < len(num):
            cols.append(u)
        else:
            cols.extend([[s == level for s in u] for level in values])
    np.testing.assert_allclose(x, np.array(cols).T, rtol=1.0e-13, atol=1.0e-13)
    assert x.dtype == np.float64 and x.flags.c_contiguous and y.dtype == np.int64
    assert len(x) == len({r.tobytes() for r in x})
    assert not bench.separates(x, y)
    assert len(x) >= 256 and 2 <= x.shape[1] <= 600
    assert np.bincount(y).min() >= max(20, len(x) / 20)
    print(task, len(x), x.shape[1], "verified", flush=True)


def main():
    data = bench.panels()
    sources = bench.rows(bench.HERE / "bench_sources.csv")
    stats = bench.rows(bench.HERE / "bench_stats.csv")
    assert len(sources) == len(stats) == len(data) == 11
    for i, (src, record, table) in enumerate(
        zip(sources, stats, data, strict=True), start=1
    ):
        crosscheck(i, src, record, *table)
    assert sum(len(x) for _, x, _ in data) == 22106


if __name__ == "__main__":
    main()
