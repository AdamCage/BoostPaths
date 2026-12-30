"""Anonymised normal MOT inspections in Great Britain in 2019."""
import argparse
from io import BytesIO
from hashlib import file_digest
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

TASKS = ("mot",)
BASE = Path(__file__).resolve().parents[2]/"outputs/capped246"
URL = "https://data.dft.gov.uk/anonymised-mot-test/"
ARCHIVES = {
    "test_data/dft_test_result_2019.zip": "6af339837d2c865ce3f636ae9c41479c2d3702a698c9a983c1d122f98ccbe67a",
    "lookup.zip": "c979049e50880f3358356e6e15fc4937cf33b147da92899ed6067b9ec313b1cb",
}
COLUMNS = ["test_id","vehicle_id","test_date","test_class_id","test_type","test_result",
           "test_mileage","fuel_type","cylinder_capacity","first_use_date"]


def check(path, expected):
    with path.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError(f"Unexpected MOT archive {path.name}")


def archives(fetch):
    BASE.mkdir(parents=True,exist_ok=True)
    for name,digest in ARCHIVES.items():
        dest = BASE/Path(name).name
        if not dest.is_file() and fetch:
            with tempfile.TemporaryDirectory(dir=BASE) as folder:
                tmp = Path(folder)/dest.name
                with urlopen(URL+name,timeout=240) as f, tmp.open("xb") as out:
                    shutil.copyfileobj(f,out)
                check(tmp,digest)
                tmp.rename(dest)
        check(dest,digest)
    return BASE/Path(next(iter(ARCHIVES))).name


def subsample(block):
    key = pd.to_numeric(block.vehicle_id,errors="coerce").fillna(0).to_numpy(np.int64)
    # A stable SplitMix64 permutation of vehicle identifiers. No response inputs.
    z = key.astype(np.uint64)+np.uint64(0x9E3779B97F4A7C15)
    z = (z^(z>>30))*np.uint64(0xBF58476D1CE4E5B9)
    z = (z^(z>>27))*np.uint64(0x94D049BB133111EB)
    keep = ((z^(z>>31))%18==0)&(key>0)
    return block.loc[keep & (block.test_type=="NT") & (block.test_class_id=="4")].copy()


def cleaned(rows):
    x = rows.sort_values(["test_date","test_id"]).drop_duplicates("vehicle_id",keep="first")
    date = pd.to_datetime(x.test_date,format="%Y-%m-%d",errors="coerce")
    first = pd.to_datetime(x.first_use_date,format="%Y-%m-%d",errors="coerce")
    age = (date-first).dt.days
    km = pd.to_numeric(x.test_mileage,errors="coerce")
    cc = pd.to_numeric(x.cylinder_capacity,errors="coerce")
    ok = (age.between(0,36525)&(date.dt.year==2019)&km.between(1,1_000_000)&cc.between(100,10000)
          &x.test_result.isin(["P","F","PRS"])&x.fuel_type.isin(["PE","DI"]))
    a = np.column_stack((age[ok],km[ok],cc[ok],x.fuel_type[ok]=="DI",date[ok].dt.day_of_week,
                         first[ok].dt.month)).astype(np.float64)
    y = (x.test_result[ok]!="P").to_numpy(np.int64)
    month = date[ok].dt.month.to_numpy()
    fold = (month>=9).astype(int)+(month>=11)
    # If two distinct vehicles have the same profile, keep the earliest block.
    profiles = pd.DataFrame(a)
    first_part = pd.Series(fold).groupby([profiles[j] for j in profiles],sort=False).transform("min")
    take = first_part.to_numpy()==fold
    return (np.ascontiguousarray(a[take]),y[take],
            *(np.flatnonzero(fold[take]==i).astype(np.int64) for i in range(3)))


def columns(f):
    """Free text in the middle can contain commas and unbalanced quotes."""
    fields = f.readline().decode("ascii").strip().split(",")
    if fields[:7]+fields[-3:]!=COLUMNS:
        raise ValueError("MOT layout")
    buf = BytesIO()
    for line in f:
        if b",4,NT," not in line or line.count(b",")<13:
            continue
        row = line.split(b",",7)
        buf.write(b",".join(row[:7]+row[-1].rsplit(b",",3)[1:]))
        if buf.tell()>=32_000_000:
            yield buf.getvalue()
            buf = BytesIO()
    if buf.tell():
        yield buf.getvalue()


def load(task, *, fetch=False):
    if task!="mot":
        raise KeyError(task)
    pieces = []
    with ZipFile(archives(fetch)) as z:
        names = sorted(n for n in z.namelist() if n.startswith("dft_test_result-") and n.endswith(".csv"))
        if len(names)!=4:
            raise ValueError("Quarterly files missing")
        for name in names:
            with z.open(name) as f:
                for part in columns(f):
                    chunk = pd.read_csv(BytesIO(part),names=COLUMNS,dtype=str,quoting=3,
                                        keep_default_na=False,encoding="latin-1")
                    pieces.append(subsample(chunk))
    return cleaned(pd.concat(pieces,ignore_index=True))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch",action="store_true")
    x,y,*idx = load("mot",fetch=p.parse_args().fetch)
    print(x.shape,[(len(i),int(y[i].sum())) for i in idx])
