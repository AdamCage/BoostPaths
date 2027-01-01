"""H source registration. Only the data custodian may execute the materialization step."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile, BadZipFile

import numpy as np
import pandas as pd

from . import external_options as ext
from .data import LOCAL, save_roles, seal, sha
from .engine import read_json, save, fingerprint
from .inventory import HERE, OUT, ROOT
from .registry import read_csv

STAGING = LOCAL.parent / "H-private"
REGISTRATION = OUT / "H_sources.json"
SLOTS = 8
ORDER = (*ext.PRIORITY[:5], "capital275", "ise247", *ext.PRIORITY[5:])
UCI = {
    "capital275": "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    "ise247": "https://archive.ics.uci.edu/static/public/247/istanbul+stock+exchange.zip",
}


def register(freeze=False):
    urls = {t: ({t: UCI[t]} if t in UCI else ext.sources(t)) for t in ORDER}
    lock = dict(order=list(ORDER), slots=SLOTS, urls=urls, files={str(f.relative_to(ROOT).as_posix()): sha(f)
                for f in [Path(__file__), HERE/"external_options.py", HERE/"EXTERNAL.md",
                          HERE/"reviews/external.md", HERE/"selection_data.py", OUT/"novelty.csv"]})
    if freeze:
        save(REGISTRATION, lock)
    if read_json(REGISTRATION) != lock:
        raise ValueError("Source registration changed")
    print("S/H roles protocol", sha(REGISTRATION))


def uci_stage(task, folder):
    target = folder / (task + ".zip")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp)/"download.zip"
            with urlopen(UCI[task], timeout=120) as src:
                block = src.read(16*1024**2)
                if src.status != 200 or len(block) == 16*1024**2 or not block.startswith(b"PK"):
                    raise ValueError("Unusable archive")
                path.write_bytes(block)
            target.hardlink_to(path)
    return {task: sha(target)}


def table(task, archive):
    if task == "capital275":
        df = pd.read_csv(archive.open("hour.csv"))
        df["day"] = pd.to_datetime(df.dteday, format="%Y-%m-%d")
        df = ext._unique(df, ["day", "hr"])
        names = "season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()
        if df.cnt.isna().any() or not df.hr.between(0, 23).all():
            raise ValueError("Incomplete Capital Bikeshare")
        return df[names], (df.cnt >= 100), ["season", "weekday", "weathersit"], df.day
    if task != "ise247":
        raise KeyError("Unexpected source")
    content = archive.read("data_akbilgic.xlsx")
    df = pd.read_excel(BytesIO(content), skiprows=1, engine="openpyxl")
    if df.shape[1] != 10 or list(map(lambda x: str(x).strip().lower()[:3], df.columns[:3])) != ["dat", "ise", "ise"]:
        raise ValueError("Unexpected ISE columns")
    df.columns = ["date", "local", "usd", "sp", "dax", "ftse", "nikkei", "bovespa", "eu", "em"]
    df.date = pd.to_datetime(df.date)
    df = ext._unique(df, ["date"])
    if df.isna().any(axis=None):
        raise ValueError("Incomplete ISE")
    # Two sessions lag for time zones. Neither ISE series is an input.
    x = df.iloc[:, 3:].shift(2).iloc[2:].add_prefix("lag2_")
    return x, (df.local > 0).iloc[2:], [], df.date.iloc[2:]


def uci_roles(task, folder, hashes):
    path = folder / (task + ".zip")
    if {task: sha(path)} != hashes:
        raise ValueError("Changed UCI archive")
    with ZipFile(path) as a:
        frame, y, cats, dates = table(task, a)
    if len(frame) < 360 or not frame.index.equals(y.index) or y.isna().any():
        raise ValueError("Input alignment")
    days = (dates - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)
    x, profiles = ext._encode(frame, cats)
    item = dict(task=task, x=x, y=y.to_numpy(dtype=np.int64), fields=list(frame),
                cats=[j for j, field in enumerate(frame) if field in cats], fold=0, time=days,
                group=days, parts=ext._windows(days, profiles))
    ext._check(item, profiles)
    return [item]


def seen_digests():
    """All SHA-256 literals in the text archive, including cached-input manifests."""
    hashes = set()
    pat = re.compile(b"(?i)(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
    paths = [ROOT / r["path"] for r in read_csv(OUT/"tree.csv")]
    for d in ("research/branch253", "results/253", "src/boostpaths/branch_paths"):
        paths.extend(p for p in (ROOT/d).rglob("*") if p.is_file())
    for path in paths:
        b = path.read_bytes()
        hashes.add(hashlib.sha256(b).hexdigest())
        if b"\x00" not in b[:512]:
            hashes.update(k.decode().lower() for k in pat.findall(b))
    for panel in "DS":
        for meta in read_json(OUT/(panel+".json")):
            hashes.update(meta["files"].values())
    return hashes


def materialize():
    register()
    # Do not let a data-only invocation jump ahead of the installed-model experiment.
    run = read_json(OUT/"H.protocol.json")
    if run["sources"] != sha(REGISTRATION) or run["S"] != sha(OUT/"S/decision.json"):
        raise ValueError("Unfrozen procedure")
    staged = OUT/"custody"
    staged.mkdir(exist_ok=True)
    STAGING.mkdir(exist_ok=True, parents=True)
    prior = seen_digests()
    rows, included = [], []
    for task in ORDER:
        if len(included) == SLOTS:
            break
        file = staged / (task + ".json")
        old = read_json(file) if file.exists() else None
        if old is not None and old["status"] == "excluded":
            print(task, "excluded", old["reason"])
            continue
        get = uci_stage if task in UCI else ext.stage
        build = uci_roles if task in UCI else ext.roles
        record = dict(task=task)
        try:
            for attempt in range(2):
                try:
                    hashes = get(task, STAGING)
                    break
                except (OSError, TimeoutError):
                    if attempt:
                        raise
            if old and hashes != old["sha"]:
                raise RuntimeError("Frozen snapshot changed")
            record.update(sha=hashes, prior_checks=old["prior_checks"] if old else len(prior),
                          overlaps=len(prior.intersection(hashes.values())))
            if record["overlaps"]:
                raise ValueError("Duplicate collection")
            inputs = build(task, STAGING, hashes)
        except (ValueError, KeyError, OSError, TimeoutError, BadZipFile, AssertionError) as exc:
            if old:
                raise
            # Only technical errors. No output fragments from private data.
            reason = type(exc).__name__
            if isinstance(exc, ValueError) and len(str(exc)) < 100 and re.fullmatch(r"[a-zA-Z _.\-:]+", str(exc)):
                reason += " " + str(exc)
            record.update(status="excluded", reason=reason)
            save(file, record)
            print(task, "excluded", reason)
            continue
        record["status"] = "included"
        save(file, record)
        prior.update(hashes.values())
        included.append(task)
        for args in inputs:
            row = save_roles("H", **args)
            if row["n"] != row["before"]:
                raise ValueError("Unexpected collision")
            rows.append(row)
        print(task, len(inputs), "roles accepted")
    save(OUT/"H.custody.json", dict(included=included, source=sha(REGISTRATION),
         records={p.name: sha(p) for p in sorted(staged.glob("*.json"))}, roles=fingerprint(rows)))
    seal("H", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("register", "materialize", "verify"))
    step = p.parse_args().step
    if step == "materialize":
        materialize()
    else:
        register(step == "register")
