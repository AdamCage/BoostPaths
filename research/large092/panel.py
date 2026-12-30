"""092. New profiles from the four public sources capped in 088, without model fits."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from research.holdout088 import panel as previous
from research.hybrid071.data import _partition, _profile_keys


# Besides the full feature profile and the original row index, require these
# keys to be disjoint. The first and third are proxies, not person identifiers.
_KEYS = {
    "vehicleloan": ("date.of.birth", "current_pincode_id"),
    "kickfund": ("keywords",),
    "airservice": ("CustomerType", "Age", "TypeofTravel", "Class", "FlightDistance"),
    "motorcycle": ("rownames",),
}
_PROXIES = {"vehicleloan", "airservice"}
_NEW_SEED = 92000


def tasks() -> list[str]:
    return list(_KEYS)


def _eligible(name, source):
    """Repeat 088 up to, but excluding, its 20,000-row cap. Keep keys for the audit."""
    frame = previous._read(source)
    if not frame.index.is_unique:
        raise ValueError(f"{name}: ambiguous source row numbers")
    if name == "kickfund":
        for col in ("name", "desc"):
            key = frame[col].str.casefold().str.replace(r"\W+", "", regex=True)
            field = col + "_key"
            frame[field] = key.replace("", np.nan)
            frame = previous._one_per(frame, field)
        created = pd.to_datetime(frame.created_at, unit="s", utc=True)
        frame = frame.assign(year_created=created.dt.year, month_created=created.dt.month,
                             days_to_deadline=(frame.deadline - frame.created_at) // 86400)
        frame = frame[frame.days_to_deadline >= 0]
    elif name == "motorcycle":
        frame = frame[frame.duration > 0]
    frame = frame.dropna(subset=[source.label, *source.features])
    for key in {"vehicleloan": ("uniqueid",), "kickfund": ("name_key", "desc_key", "keywords"),
                "motorcycle": ("rownames",)}.get(name, ()):
        if not frame[key].is_unique or frame[key].isna().any():
            raise ValueError(f"{name}: unexpected non-unique or missing {key}")
    return frame


def _matches(candidate, previous_rows, cols):
    """Exact tuple comparison. Never hash or compare the label."""
    columns = list(cols)
    index = pd.MultiIndex.from_frame(candidate[columns])
    return index.isin(pd.MultiIndex.from_frame(previous_rows[columns]))


def _cohorts(name):
    key = _KEYS[name]
    source = previous._SOURCES[name]
    frame = _eligible(name, source)
    if frame[list(key)].isna().any().any():
        raise ValueError(f"{name}: missing exclusion key")
    old = frame.sample(n=20_000, random_state=previous._SAMPLE_SEED)
    rest = frame.drop(index=old.index)
    profile = _matches(rest, old, source.features)
    linked = _matches(rest, old, key)
    fresh = rest[~(profile | linked)]
    before = len(fresh)
    if name in _PROXIES:
        fresh = fresh.sample(frac=1, random_state=_NEW_SEED).drop_duplicates(list(key))
    single = len(fresh)
    if single <= 30_000:
        raise ValueError(f"{name}: fewer than 30,001 new rows")
    if single > 200_000:
        fresh = fresh.sample(n=200_000, random_state=_NEW_SEED)
    counts = dict(eligible=len(frame), remaining=len(rest), profile=int(profile.sum()),
                  key=int(linked.sum()), both=int((profile & linked).sum()),
                  repeated=before-single, capped=single-len(fresh), retained=len(fresh))
    return old, fresh, counts


def _encode(frame, old, train):
    """Learn levels on 092 training rows. Use the same coordinates for the 088 audit."""
    numeric = frame.select_dtypes(include=np.number).columns
    categories = frame.columns.difference(numeric, sort=False)
    x = frame[numeric].to_numpy(dtype=np.float64)
    prior = old[numeric].to_numpy(dtype=np.float64)
    if len(categories):
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoder.fit(frame[categories].iloc[train])
        x = np.column_stack((x, encoder.transform(frame[categories])))
        prior = np.column_stack((prior, encoder.transform(old[categories])))
    return x, prior


def load_split(name: str, seed: int):
    old, fresh, _ = _cohorts(name)
    source = previous._SOURCES[name]
    columns = list(source.features)
    frame = fresh[columns]
    values = fresh[source.label]
    positive = values > 0 if source.positive == ">0" else values == source.positive
    y = positive.to_numpy(dtype=np.int8)
    groups, _ = pd.factorize(pd.MultiIndex.from_frame(frame))
    train, test = _partition(groups, seed)
    x, previous_x = _encode(frame, old[columns], train)
    if x.shape[1] > 150 or not np.isfinite(x).all():
        raise ValueError(f"Bad feature matrix: {name}")
    keys = _profile_keys(x)
    if np.isin(keys, _profile_keys(previous_x)).any():
        raise ValueError(f"{name}: profile used in 088")
    if np.isin(keys[test], keys[train]).any():
        raise ValueError(f"{name}: profile on both sides of 092")
    return x[train], y[train], x[test], y[test]
