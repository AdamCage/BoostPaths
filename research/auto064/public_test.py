"""Rebuild 064 open profiles independently, without loading any estimator."""

import io
from hashlib import sha256

import numpy as np
import pandas as pd
import public64 as catalogue


def verify():
    panels = catalogue.panels()
    accepted = {name: (x, y) for name, x, y in panels}
    assert len(accepted) == len(panels) == 13
    compressed = []
    for spec in catalogue.SOURCES:
        raw = catalogue._bytes(spec)
        assert sha256(raw).hexdigest() == spec.sha256
        data = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
        assert data.rownames.is_unique and len(data) == spec.rows
        if "id" in data.columns:
            assert data.id.is_unique
        if spec.name == "k401ksubs":
            data = data.loc[data.e401k == "1"]
        allowed = [*spec.numeric.split(), *spec.categories]
        assert not {"id", "rownames", spec.label}.intersection(allowed)
        n_eligible = len(data)
        data = data.loc[
            ~data[[*allowed, spec.label]]
            .isin({"", "NA", "NA_NA", "NaN", "?"})
            .any(axis=1)
        ].reset_index(drop=True)
        features = [data[spec.numeric.split()].astype(float)]
        for field, categories in spec.categories.items():
            indicators = pd.get_dummies(data[field], dtype=float)
            assert set(indicators.columns).issubset(categories)
            columns = categories[1:] if len(categories) == 2 else categories
            features.append(indicators.reindex(columns=columns, fill_value=0.0))
        frame = pd.concat(features, axis=1, ignore_index=True)
        y = (data[spec.label] == spec.classes[1]).to_numpy(np.int64)
        # A separate grouping implementation, retaining the first after permutation.
        order = np.random.default_rng([640413, spec.index, 0]).permutation(len(frame))
        pos = np.flatnonzero(~frame.iloc[order].duplicated())
        keep = np.sort(order[pos])
        distinct = len(keep)
        groups = frame.groupby(list(frame.columns), sort=False).ngroup()
        conflict = (pd.Series(y).groupby(groups).nunique() > 1).sum()
        if distinct > 3000:
            rng = np.random.default_rng([640413, spec.index, 1])
            keep = np.sort(rng.choice(keep, size=3000, replace=False))
        x, y = frame.to_numpy(dtype=np.float64)[keep], y[keep]
        digest = sha256(
            x.astype("<f8").tobytes() + y.astype("i1").tobytes()
        ).hexdigest()
        report = (n_eligible, len(frame), distinct, conflict, *x.shape, y.sum(), digest)
        assert report == catalogue.EXPECTED[spec.name]
        if spec.name == "helprct":
            assert len(x) == 205 and spec.name not in accepted
            continue
        actual_x, actual_y = accepted[spec.name]
        assert actual_x.flags.c_contiguous and actual_x.dtype == np.float64
        assert actual_y.dtype == np.int64 and actual_y.shape == (len(x),)
        assert np.isfinite(actual_x).all() and len(x) == len(np.unique(x, axis=0))
        assert np.array_equal(x, actual_x) and np.array_equal(y, actual_y)
        if distinct < 0.8 * len(data):
            compressed.append(spec.name)
    assert compressed == ["smokeban", "caravan", "datacar"]
    print("verified", len(accepted), "open panels and one technical exclusion")


if __name__ == "__main__":
    verify()
