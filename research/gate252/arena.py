"""Fixed binary cohort from TabArena-v0.1. OpenML repeat zero and all three outer folds."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd


CACHE = Path("outputs/gate252/arena")
SEED = 252011
API = "https://www.openml.org/api/v1/json/"
STUDY = ("suite457.json", API+"study/457",
         "0421355639e8b804023c569c92ce0159057cd54067de9e3f7b3a2a6ace974d15")
TASK_HASH = "3a60c61b0d757979101cc2cbdf1801e84825be728ea38ef49f2e25c99b315fad"


@dataclass(frozen=True)
class Source:
    data: int
    task: int
    n: int
    fields: int
    target: str
    positive: str
    path: str
    data_hash: str
    split_hash: str


SOURCES = {
    "amazon": Source(46905, 363613, 32769, 9, "ResourceApproved", "Yes",
        "22125216/Amazon_employee_access.arff",
        "6b6494c6d49b4e1f8bc850756a7fc95c52167658bd2b585d84af30f88edac5ae",
        "fd1a8de6385321a6a6325ccee7a78f09c8cf42ea2797936d88231d44cc8d617b"),
    "bankmarketing": Source(46910, 363618, 45211, 13, "SubscribeTermDeposit", "yes",
        "22125221/bank-marketing.arff",
        "fe21d939814fea2e4dab62b0ec5d3599667ef2ab3b9e46419a3f8833e9aa9cb1",
        "23f3bdbfac922624f67253f14396abddf65cac6c3df6462551628544d19a1141"),
    "bankchurn": Source(46911, 363619, 10000, 10, "churn", "Yes",
        "22125222/Bank_Customer_Churn.arff",
        "88fcfc1f7709a6d914a1c908b4bedfd3fe51ba81ef9bf12207d1fed087d736ed",
        "8d3ac56798489457412ba8c475982221aafbe33868b2dc4c2e19266ca7a04e17"),
    "churn": Source(46915, 363623, 5000, 19, "CustomerChurned", "Yes",
        "22125226/churn.arff",
        "87bc2dd76e08b5bffa37fdd97d3d418b41036fec3d4cbf7e31377542b8e85fb6",
        "f25454e6da408c210b001b2d6d81d24757817ec505f0d1caf8553618dd864803"),
    "coil": Source(46916, 363624, 9822, 85, "MobileHomePolicy", "Yes",
        "22125227/coil2000_insurance_policies.arff",
        "a541ed40161a5d07b2c3ca6badd6eb5711a37ed52f1720417d5d4d0274288947",
        "2049b946c8bf721f13648788585a90a0e5d8ced04377c32a053e75c1145fd6fc"),
    "credit": Source(46919, 363627, 30000, 23, "DefaultOnPaymentNextMonth", "Yes",
        "22125230/credit_card_clients_default.arff",
        "9cabdf980c8067dd2d56d05f99a17fc44b1c3220e3dd7c167c15c9a2c585b493",
        "b7c08e2d431bd2a702a45dce759ccb77b73f41a43fc9eb57bb9b22a1aaca8074"),
    "shipping": Source(46924, 363632, 10999, 10, "ArrivedLate", "Yes",
        "22125235/E-CommereShippingData.arff",
        "2cfe74fbc7ff64647d1cd1b20f0e527d745a08038f4b7f4b7f96ac73b6f2d48c",
        "e009d41940b7393745e47ad67a7ce6c75b4c6858ea1d0b66ee8532ac2713ceb5"),
    "hazelnut": Source(46930, 363674, 2400, 30, "Contaminated", "1",
        "22125241/hazelnut-spread-contaminant-detection.arff",
        "79b224319a1ca21284aae19a97c42adc1eccabf292c82c3b66f40f5d87028897",
        "ada6a5b96eb8ba57039500a4ee68478527bec7b5609140f503936d58038346cb"),
    "heloc": Source(46932, 363676, 10459, 23, "RiskPerformance", "Bad",
        "22125243/heloc.arff",
        "6041d6e0c6a92515614be3631771e3bf1e575db5b964a67ebd419297bafaea7d",
        "dfd1379141cb2ae455308031790883096c36a616437e469ac2681f0399c7a19b"),
    "jobchange": Source(46935, 363679, 19158, 12, "LookingForJobChange", "Yes",
        "22125246/HR_Analytics_Job_Change_of_Data_Scientists.arff",
        "3103d37cf2da26fca6ea890a52d18db30c56e1d0f8da76438489218fbb57fd63",
        "12dfd11fc403ad90f6313bcb983260c6741dc552ab7e8b2d9855886553a60bb4"),
    "coupon": Source(46937, 363681, 12684, 24, "AcceptCoupon", "Yes",
        "22125248/in_vehicle_coupon_recommendation.arff",
        "a1f67b534b8e91e8b300e0b5350094dda0fa2f7c20382538bab201d1f163e261",
        "a9c6a3170aaabae73b91ca31f2b38f3dc7ae9da2de9c6e2074c6eee8de2ae19e"),
    "campaign": Source(46940, 363684, 2240, 25, "Response", "Yes",
        "22125251/Marketing_Campaign.arff",
        "9efadbe4dacefaca7064052d95b0306b0614a6dfe71a951cabbd6fbe576f397d",
        "aab7701ec1345ed03a81e58acb9519150088b75f295f7560d27fa42b97ac1c21"),
    "shoppers": Source(46947, 363691, 12330, 17, "Revenue", "True",
        "22125258/online_shoppers_intention.arff",
        "db34ad0b4506b39b6ff10a18b5d649d6dc09cc41d6551ad7da96757c38534706",
        "cf202c1ffa252c774e9a391b6babded7afd5a7060edb7c2cb090b3f9c021cdef"),
    "polish": Source(46950, 363694, 5910, 64, "company_bankrupt", "Yes",
        "22125261/polish_companies_bankruptcy.arff",
        "113352098b5c0285853cf983c940777e1893a87810111e9915ff744fbc5fcabc",
        "b7a25dd575855d96d4359c8db09a339b6f675b2fd7cdc4dd4fd4bb79e5c34890"),
    "seismic": Source(46956, 363700, 2584, 15, "HighEnergySeismicBump", "Yes",
        "22125267/seismic-bumps.arff",
        "457abff74c716dee5e9836f779874369bfb8b61091dae3f7b011beca10d6b25b",
        "ad73cb9e0154acd1dec4746e44fc0c1789f50caec50497eeffe664f7d9020f2f"),
    "taiwan": Source(46962, 363706, 6819, 94, "Bankrupt", "Yes",
        "22125273/taiwanese_bankruptcy_prediction.arff",
        "e8c347eaef969f92b9ef19ab8f62b3ea53803ffa75d0f43c698114a4644e6c71",
        "804e833ff8344336975f98066e95694de58891f91a84bea69ca6d1ebd08d6537"),
    "naticus": Source(46969, 363689, 7491, 86, "Malware", "Yes",
        "22125386/NATICUSdroid.arff",
        "b2fd768e817907d8300e89d05522daae2df254152e5ea82df0101b0a3a21c825",
        "fa15df1db0e0593a85994e881e189afcb3e990ecd72445c28bb722babb12e6d2"),
    "jm1": Source(46979, 363712, 10885, 21, "defects", "True",
        "22125396/jm1.arff",
        "fdbcb4b9c4b04e3fb716de33b34ce3b9ce72a0358031efa99dd858f11f730873",
        "db3ea5ac729726780ffe2b2c7adf7ae6d1fce5d45a51fd47ff227761a05418a0"),
}
TASKS = tuple(SOURCES)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(name, url, expected, fetch=False):
    """Pin each file before first use. Never replace an existing file."""
    path = CACHE / name
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"{path} missing. Run python -m research.gate252.arena --fetch")
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=180) as src:
            blob = src.read()
        _require(sha256(blob).hexdigest() == expected, f"SHA-256 mismatch for {url}")
        with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(blob)
        try:
            path.hardlink_to(tmp)
        finally:
            tmp.unlink()
    data = path.read_bytes()
    _require(sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path}")
    return data


def inventory(fetch=False):
    study = json.loads(_read(*STUDY, fetch))["study"]
    ids = study["tasks"]["task_id"]
    _require(int(study["id"]) == 457 and len(set(ids)) == len(ids) == 51, "Wrong release")
    url = API+"task/list/task_id/"+",".join(ids)
    tasks = json.loads(_read("task_all457.json", url, TASK_HASH, fetch))["tasks"]["task"]
    _require(sorted(ids) == sorted(str(t["task_id"]) for t in tasks), "Incomplete task list")
    selected = {}
    for task in tasks:
        q = {v["name"]: float(v["value"]) for v in task["quality"]}
        n = int(q["NumberOfInstances"])
        p = int(q["NumberOfFeatures"])-1
        if task["task_type_id"] != 1 or q["NumberOfClasses"] != 2 or not (2000 <= n <= 50000 and 4 <= p <= 100):
            continue
        target = next(x["value"] for x in task["input"] if x["name"] == "target_feature")
        selected[task["task_id"]] = (task["did"], n, p, target)
    expected = {s.task: (s.data, s.n, s.fields, s.target) for s in SOURCES.values()}
    _require(selected == expected and len(selected) == len(TASKS), "Wrong TabArena cohort")


def _files(s):
    return ((f"{s.data}_data.arff", f"https://openml.org/data/v1/download/{s.path}", s.data_hash),
            (f"{s.task}_split.arff", f"https://openml.org/api_splits/get/{s.task}/Task_{s.task}_splits.arff",
             s.split_hash))


def fetch():
    inventory(True)
    for s in SOURCES.values():
        for spec in _files(s):
            _read(*spec, fetch=True)


def _source(s):
    """Read the specific dense ARFF layout of the 18 pinned files."""
    data_file, split_file = _files(s)
    header, data = _read(*data_file).split(b"@DATA", 1)
    attrs = [a.split(None, 2)[1:] for a in header.decode("utf-8").splitlines()
             if a.upper().startswith("@ATTRIBUTE ")]
    names = [name.strip("'\"") for name, kind in attrs]
    frame = pd.read_csv(BytesIO(data), header=None, dtype=str, na_filter=False, skipinitialspace=True,
                        quotechar="'", escapechar="\\")
    _require(frame.shape == (s.n, s.fields+1) and len(names) == len(set(names)) == s.fields+1,
             "Unexpected feature matrix")
    frame.columns = names
    label = frame.pop(s.target)
    _require(label.nunique() == 2 and s.positive in set(label) and "?" not in set(label), "Invalid target")
    y = label.eq(s.positive).to_numpy(np.int64)
    fields = []
    for name, (_, kind) in zip(names, attrs, strict=True):
        if name == s.target:
            continue
        v = frame[name]
        if name == "Dt_Customer":
            x = v.to_numpy("datetime64[D]").astype(np.float64)
        elif name == "experience":
            x = v.replace({"<1": "0", ">20": "21", "?": "nan"}).to_numpy(np.float64)
        elif kind in ("REAL", "INTEGER"):
            x = v.replace("?", "nan").to_numpy(np.float64)
        else:
            _require(kind.startswith("{") or kind == "STRING", "Unexpected attribute type")
            x = v.to_numpy(dtype=str)
        fields.append(x)
    # The first 3*n records of every checked split file are exactly repeat zero.
    splits = _read(*split_file).split(b"@data", 1)[1]
    a = pd.read_csv(BytesIO(splits), header=None, nrows=3*s.n, names=["part", "row", "rep", "fold"])
    _require(len(a) == 3*s.n and (a.rep == 0).all() and set(a.fold) == {0, 1, 2}
             and set(a.part) == {"TRAIN", "TEST"}, "Invalid OpenML split")
    outer = np.full(s.n, -1, dtype=np.int64)
    for j in range(3):
        fold = a[a.fold == j]
        _require(np.array_equal(np.sort(fold.row), np.arange(s.n)), "Invalid row ID")
        ids = fold.loc[fold.part == "TEST", "row"].to_numpy()
        _require((outer[ids] == -1).all(), "Repeated test ID")
        outer[ids] = j
    _require((outer >= 0).all(), "Missing test ID")
    return fields, y, outer


def _keys(x):
    z = np.array(x, order="C", dtype=np.float32, copy=True)
    z[z == 0] = 0.
    z[np.isnan(z)] = np.nan
    _require(not np.isinf(z).any(), "Overflow in binary32")
    key = z.view(f"V{z.strides[0]}").ravel()
    _, first, indices = np.unique(key, return_index=True, return_inverse=True)
    return np.argsort(first).argsort()[indices.ravel()]


def _raw_keys(fields):
    # Equality only, never use these full-file identifiers in the predictors.
    return _keys(np.column_stack([v if v.dtype.kind == "f" else pd.factorize(v, sort=False)[0]
                                  for v in fields]))


def _inner(keys, pool, seed):
    """A random prefix of complete profiles, closest in row count to 20 percent."""
    _, first, index, counts = np.unique(keys[pool], return_index=True, return_inverse=True,
                                        return_counts=True)
    order = np.random.default_rng(seed).permutation(np.argsort(first))
    sizes = np.cumsum(counts[order])
    stop = int(np.argmin(np.abs(5*sizes-len(pool))))+1
    is_valid = np.isin(index, order[:stop])
    return pool[~is_valid], pool[is_valid]


def _encode(fields, train):
    """Fit the entire coding rule and all missing-value sentinels on train."""
    blocks, groups = [], []
    for i, v in enumerate(fields):
        if v.dtype.kind == "f":
            observed = v[train][np.isfinite(v[train])]
            _require(len(observed) > 0, "Empty numerical training field")
            lo = observed.min()
            fill = lo-max(1., abs(lo)*.01)
            block = np.where(np.isnan(v), fill, v)[:, None]
        else:
            names, counts = np.unique(v[train], return_counts=True)
            rank = names[np.argsort(-counts, kind="stable")] if len(names) > 9 else names
            code = pd.Index(rank).get_indexer(v)+1
            if len(names) > 9:
                block = code[:, None]
            elif len(names) <= 2:
                block = (code == len(names))[:, None]
            else:
                block = code[:, None] == np.arange(1, len(names)+1)
        groups.extend([i]*block.shape[1])
        blocks.append(block)
    x = np.ascontiguousarray(np.column_stack(blocks), dtype=np.float64)
    _require(len(fields) >= 4 and x.shape[1] <= 140 and np.isfinite(x).all(), "Encoded matrix")
    return x, groups


def _prepare(fields, y, outer, fold, seed):
    raw = _raw_keys(fields)
    test = np.flatnonzero(outer == fold)
    pool = np.flatnonzero((outer != fold) & ~np.isin(raw, raw[test]))
    tr, va = _inner(raw, pool, seed)
    # Dropping extra collisions can change the fitted vocabulary. Refit until stable.
    for _ in range(16):
        x, groups = _encode(fields, tr)
        key = _keys(x)
        overlap = np.isin(key, key[test])
        new_va = va[~overlap[va]]
        new_tr = tr[~(overlap[tr] | np.isin(key[tr], key[new_va]))]
        if len(new_tr) == len(tr) and len(new_va) == len(va):
            break
        tr, va = new_tr, new_va
    else:
        raise ValueError("Unresolved profile collisions")
    roles = (tr, va, test)
    _require(all(len(ids) >= 100 and set(y[ids]) == {0, 1} for ids in roles), "Invalid role")
    rows = np.sort(np.concatenate(roles))
    ids = [np.searchsorted(rows, part).astype(np.int64) for part in roles]
    return np.ascontiguousarray(x[rows]), np.ascontiguousarray(y[rows]), *ids, groups


def load(t, j=0):
    """Return X, y, inner train, validation, official test, and column-to-field IDs."""
    if t not in TASKS or isinstance(j, bool) or not isinstance(j, Integral) or j not in (0, 1, 2):
        raise ValueError("Expected known TabArena task and fold 0, 1 or 2")
    s = SOURCES[t]
    fields, y, outer = _source(s)
    return _prepare(fields, y, outer, int(j), [SEED, s.task, int(j)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing verified files")
    if parser.parse_args().fetch:
        fetch()
    else:
        inventory()
    for t in TASKS:
        for j in range(3):
            x, y, a, b, c, groups = load(t, j)
            print(t, j, x.shape, len(set(groups)), [(len(v), int(y[v].sum())) for v in (a, b, c)],
                  flush=True)


if __name__ == "__main__":
    main()
