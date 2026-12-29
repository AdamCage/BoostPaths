"""Study 068. Public benchmark panel. Never fit a predictive model."""

import argparse
import csv
import gzip
import hashlib
import io
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / "confirm068" / "bench"
STREAM = 680117
TASKS = (
    "biodeg",
    "dresses",
    "wikihe",
    "oulad",
    "fbpaid",
    "itsupport",
    "usc90",
    "gvu97",
    "seismic",
    "ozone8",
    "so2019",
)
SEQUENTIAL = {"seismic", "ozone8"}
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "signal066")]
from panel66 import _prior

from boostpaths.development_registry import blocked_families, read


def rows(file):
    with file.open("r", encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def source(row):
    name = row["filename"]
    if (
        Path(name).name != name
        or not row["url"].startswith("https://")
        or len(row["sha256"]) != 64
    ):
        raise ValueError(f"{name}: invalid manifest")
    dest = CACHE / name
    if dest.exists():
        if digest(dest) != row["sha256"]:
            raise ValueError(f"{name}: cached file differs from the original")
        return dest
    CACHE.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        part = None
        try:
            with (
                urlopen(row["url"], timeout=180) as src,
                NamedTemporaryFile(dir=CACHE, delete=False) as out,
            ):
                part = Path(out.name)
                shutil.copyfileobj(src, out)
            if digest(part) != row["sha256"]:
                raise ValueError(f"{name}: upstream changed")
            part.replace(dest)
            return dest
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            if part:
                part.unlink(missing_ok=True)
    raise RuntimeError(name)


def dresses(f):
    """Read only one named xlsx from a RAR container, with no extraction to disk."""
    tar = shutil.which("bsdtar") or shutil.which("tar")
    if not tar:
        raise OSError("The Dresses archive requires bsdtar with RAR support")
    with TemporaryDirectory(dir=CACHE) as folder:
        path = Path(folder) / "dresses.rar"
        path.write_bytes(f.read("Dresses_Attribute_Sales.rar"))
        data = subprocess.check_output(
            [tar, "-xOf", str(path), "Dresses_Attribute_Sales/Attribute DataSet.xlsx"]
        )
    with ZipFile(io.BytesIO(data)) as book:
        strings = [
            "".join(row.itertext())
            for row in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        sh = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
        out = []
        for row in sh.findall(".//{*}row"):
            values = [None] * 14
            for cell in row.findall("{*}c"):
                v = cell.findtext("{*}v")
                if v is not None:
                    values[ord(cell.attrib["r"][0]) - ord("A")] = (
                        strings[int(v)] if cell.get("t") == "s" else v
                    )
            if any(values):
                out.append(values)
    return pd.DataFrame(out[1:], columns=out[0])


def unique(d, col, rng=None):
    a = d.dropna(subset=[col])
    if rng is not None:
        return a.iloc[rng.permutation(len(a))].drop_duplicates(col).sort_index().copy()
    return a[~a.duplicated(col, keep=False)].copy()


def cleaned(s):
    v = s.astype("str").str.strip().str.lower()
    return v.mask(v.isin(["", "?", "na", "null", "nan"]))


def encode(d, target, num=(), cat=(), levels=("0", "1")):
    fields = [*num, *cat, target]
    assert len(set(fields)) == len(fields)
    f = d[fields].copy()
    for c in num:
        f[c] = (
            pd.to_numeric(f[c], errors="raise")
            if pd.api.types.is_numeric_dtype(f[c])
            else pd.to_numeric(cleaned(f[c]), errors="raise")
        )
    for c in [*cat, target]:
        a = cleaned(f[c])
        f[c] = a.str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)
    f = f.dropna()
    if set(f[target]) != set(levels):
        raise ValueError(f"{target}: unexpected labels {set(f[target])}")
    x = pd.get_dummies(f.drop(columns=[target]), columns=list(cat), dtype=np.uint8)
    x = x.loc[:, x.nunique() > 1]
    a = np.ascontiguousarray(x, dtype=np.float64)
    assert np.isfinite(a).all()
    return len(d), a, np.ascontiguousarray(f[target].eq(levels[1]), dtype=np.int64)


def raw(i, task, path):
    if task == "so2019":
        cat = ["Country", "EdLevel", "Employment", "OrgSize", "YearsCode"]
        d = pd.read_csv(path, usecols=["Respondent", "Hobbyist", "Age", *cat])
        return len(d), encode(
            unique(d, "Respondent"), "Hobbyist", ["Age"], cat, ("no", "yes")
        )
    with ZipFile(path) as f:

        def table(name, **kwargs):
            with f.open(name) as a:
                return pd.read_csv(a, na_values=["?", "null", "NULL"], **kwargs)

        if task == "biodeg":
            d = table("biodeg.csv", sep=";", header=None)
            return len(d), encode(d, 41, range(41), levels=("nrb", "rb"))
        if task == "dresses":
            d = dresses(f)
            return len(d), encode(
                unique(d, "Dress_ID"),
                "Recommendation",
                cat=["Style", "Price", "Size", "Season", "NeckLine", "SleeveLength"],
            )
        if task == "wikihe":
            d = table("wiki4HE.csv", sep=";")
            return len(d), encode(
                d,
                "USERWIKI",
                ["AGE", "YEARSEXP"],
                ["GENDER", "DOMAIN", "PhD", "UNIVERSITY"],
            )
        if task == "oulad":
            cat = [
                "code_module",
                "code_presentation",
                "region",
                "highest_education",
                "imd_band",
                "age_band",
            ]
            num = ["num_of_prev_attempts", "studied_credits"]
            d = table("studentInfo.csv", usecols=["id_student", "gender", *num, *cat])
            keep = unique(d, "id_student", np.random.default_rng([STREAM, i, 2]))
            return len(d), encode(keep, "gender", num, cat, ("m", "f"))
        if task == "fbpaid":
            d = table("dataset_Facebook.csv", sep=";")
            return len(d), encode(
                d,
                "Paid",
                ["Post Hour"],
                ["Type", "Category", "Post Month", "Post Weekday"],
            )
        if task == "itsupport":
            cat = ["contact_type", "category", "subcategory", "impact", "urgency"]
            d = table(
                "incident_event_log.csv",
                usecols=["number", "sys_mod_count", "opened_at", "knowledge", *cat],
            )
            order = d.dropna(subset=["number", "sys_mod_count"]).sort_values(
                "sys_mod_count", kind="stable"
            )
            keep = order.drop_duplicates("number").sort_index().copy()
            labels = (
                order.drop_duplicates("number", keep="last")
                .set_index("number")
                .knowledge
            )
            keep["knowledge"] = keep.number.map(labels)
            dates = pd.to_datetime(keep.opened_at, format="%d/%m/%Y %H:%M")
            keep["month"] = dates.dt.month
            keep["weekday"] = dates.dt.day_of_week
            keep["hour"] = dates.dt.hour
            return len(d), encode(
                keep, "knowledge", ["month", "weekday", "hour"], cat, ("false", "true")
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
            d = table(
                "USCensus1990.data.txt", nrows=100000, usecols=["caseid", "iSex", *cat]
            )
            labels = tuple(str(v) for v in sorted(d.iSex.unique()))
            assert len(labels) == 2
            return len(d), encode(unique(d, "caseid"), "iSex", cat=cat, levels=labels)
        if task == "gvu97":
            names = [
                a.strip()
                for a in f.read("final_general.col").decode().split("\t")
                if a.strip()
            ]
            assert len(names) == 71 and names[20] == "Gender"
            lines = (
                gzip.decompress(f.read("final_general.dat.gz")).decode().splitlines()
            )
            data = [a.split(" ") for a in lines]
            assert len({r[-1] for r in data}) == len(data)
            # Exact field count. A blank token is missing, never shift other fields.
            d = pd.DataFrame([r[:-1] for r in data if len(r) == 72], columns=names)
            cat = [
                "Education Attainment",
                "Household Income",
                "Major Geographical Location",
                "Major Occupation",
                "Marital Status",
                "Primary Computing Platform",
                "Years on Internet",
            ]
            for field in ["Age", "Household Income", "Marital Status"]:
                d[field] = d[field].replace("0", np.nan)
            d[cat] = d[cat].replace("98", np.nan)
            return len(lines), encode(d, "Gender", ["Age"], cat)
        if task == "seismic":
            content = f.read("seismic-bumps.arff").decode("latin-1")
            header, values = content.split("@data")
            schema = [
                r.split() for r in header.splitlines() if r.startswith("@attribute ")
            ]
            assert len(schema) == 19 and schema[-1][1] == "class"
            num = [k for k, r in enumerate(schema[:-1]) if r[2] == "real"]
            cat = [k for k in range(18) if k not in num]
            d = pd.read_csv(io.StringIO(values), header=None, na_values=["?"])
            return len(d), encode(d, 18, num, cat)
        if task == "ozone8":
            d = table("eighthr.data", header=None)
            d[0] = pd.to_datetime(d[0], format="%m/%d/%Y")
            return len(d), encode(unique(d, 0), 73, range(1, 73))
    raise ValueError(task)


def separates(x, y):
    low = x[y == 0]
    high = x[y == 1]
    return bool(
        (
            (low.max(axis=0) < high.min(axis=0)) | (high.max(axis=0) < low.min(axis=0))
        ).any()
    )


def prepare(i, row):
    task = row["task"]
    total, (eligible, x, y) = raw(i, task, source(row))
    n, p = x.shape
    x[x == 0] = 0
    sep = separates(x, y)
    order = np.random.default_rng([STREAM, i, 0]).permutation(n)
    packets = x.view(np.dtype((np.void, x.itemsize * p))).ravel()
    _, first, groups, sizes = np.unique(
        packets[order], return_index=True, return_inverse=True, return_counts=True
    )
    positives = np.bincount(groups.ravel(), weights=y[order])
    conflicts = int(((positives > 0) & (positives < sizes)).sum())
    keep = np.sort(order[first])
    if len(keep) > 3000:
        keep = np.sort(
            np.random.default_rng([STREAM, i, 1]).choice(keep, 3000, replace=False)
        )
    x, y = np.ascontiguousarray(x[keep]), np.ascontiguousarray(y[keep])
    x = np.ascontiguousarray(x[:, np.ptp(x, axis=0) > 0])
    p = x.shape[1]
    minority = np.bincount(y, minlength=2).min()
    reasons = [
        reason
        for reason, flag in (
            ("size", len(y) < 256),
            ("columns", not 2 <= p <= 600),
            ("minority", minority < 20 or 20 * minority < len(y)),
            ("compression", 5 * len(sizes) < n),
            ("separation", sep or not minority or separates(x, y)),
        )
        if flag
    ]
    stats = {
        "task": task,
        "raw": total,
        "eligible": eligible,
        "complete": n,
        "unique": len(sizes),
        "conflicts": conflicts,
        "n": len(y),
        "p": p,
        "ones": int(y.sum()),
        "sensitive": int(5 * len(sizes) < 4 * n),
        "high": int(p > 64),
        "sequential": int(task in SEQUENTIAL),
        "status": "+".join(reasons) or "include",
        "sha256": hashlib.sha256(
            x.astype("<f8").tobytes() + y.astype("i1").tobytes()
        ).hexdigest(),
    }
    return (task, x, y), stats


def prior():
    seen = _prior()
    for n in ("panel_sources.csv", "panel_stats.csv"):
        for r in rows(HERE.parent / "signal066" / n):
            for key in ("task", "source", "title", "card", "url", "doi", "sha256"):
                value = r.get(key, "").casefold()
                if value:
                    seen.update([value, value.rsplit("/", 1)[-1]])
    return seen


def load(audit=False, build=False):
    sources = rows(HERE / "bench_sources.csv")
    stored = rows(HERE / "bench_stats.csv") if not build else [None] * len(sources)
    if tuple(r["task"] for r in sources) != TASKS:
        raise ValueError("Source frame changed")
    seen = prior()
    registry = read()
    for i, (r, existing) in enumerate(zip(sources, stored, strict=True), start=1):
        keys = {
            r[k].casefold()
            for k in ("task", "source", "title", "card", "url", "sha256", "doi")
        }
        keys.add(r["card"].rsplit("/", 1)[-1].casefold())
        if r["doi"]:
            keys.add(r["doi"].rsplit("/", 1)[-1].casefold())
        if existing:
            keys.add(existing["sha256"])
        keys.discard("")
        if keys & seen or blocked_families(registry, *keys):
            raise ValueError(f"{r['task']}: potential overlap {keys & seen}")
        if existing and existing["task"] != r["task"]:
            raise ValueError("Audit order changed")
        if audit or build or existing["status"] == "include":
            data, stats = prepare(i, r)
            if existing and {k: str(v) for k, v in stats.items()} != existing:
                raise ValueError(
                    f"{r['task']}: transformed data differs from frozen table"
                )
            if stats["sha256"] in seen:
                raise ValueError("Repeated matrix")
            keys.add(stats["sha256"])
            yield data, stats
        seen.update(keys)


def panels():
    return [data for data, stats in load() if stats["status"] == "include"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    checks = []
    for _, s in load(args.audit, args.build):
        checks.append(s)
        print(*list(s.values())[:-1], flush=True)
    if args.build:
        with (HERE / "bench_stats.csv").open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=checks[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(checks)
