"""Source and profile cross-checks for the municipal 068 reserve, no model fits."""

import csv
from collections import Counter

import civic68 as civic
import numpy as np


def load(file):
    with (civic.HERE / file).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verify():
    sources = load("civic_sources.csv")
    stats = load("civic_stats.csv")
    tables = {name: (x, y) for name, x, y in civic.panels()}
    num = Counter()
    for i, (r, t) in enumerate(zip(sources, stats, strict=True), start=1):
        task = r["task"]
        assert t["task"] == task == civic.TASKS[i - 1]
        plan = "civic_plan.md" if i <= 16 else "civic_second.md"
        assert r["url"] in (civic.HERE / plan).read_text(encoding="utf-8")
        assert (task in tables) == (t["status"] == "include")
        if task not in tables:
            continue
        x, y = tables[task]
        assert x.dtype == np.float64 and x.flags.c_contiguous
        assert y.dtype == np.int64 and y.flags.c_contiguous
        assert np.isfinite(x).all() and set(np.unique(y)) == {0, 1}
        assert len(y) == int(t["n"]) and x.shape == (len(y), int(t["p"]))
        assert 256 <= len(y) <= 3000 and 2 <= x.shape[1] <= 600
        assert all(n >= 20 and n * 20 >= len(y) for n in Counter(y).values())
        assert np.unique(x, axis=0).shape == x.shape
        _, reason, a, b = civic._raw(i, task, civic._fetch(r))
        assert not reason and len(a) == int(t["complete"])
        picks = {}
        for j in np.random.default_rng([680117, i, 0]).permutation(len(a)):
            picks.setdefault(tuple(a[j]), j)
        assert len(picks) == int(t["unique"]) and len(picks) * 5 >= len(a)
        discord = {tuple(v) for j, v in enumerate(a) if b[picks[tuple(v)]] != b[j]}
        assert len(discord) == int(t["conflicts"])
        keep = sorted(picks.values())
        if len(keep) > 3000:
            keep = sorted(
                np.random.default_rng([680117, i, 1]).choice(keep, 3000, replace=False)
            )
        np.testing.assert_array_equal(x, a[keep])
        np.testing.assert_array_equal(y, b[keep])
        for z, label in ((a, b), (x, y)):
            for col in z.T:
                assert col[label == 0].max() >= col[label == 1].min()
                assert col[label == 1].max() >= col[label == 0].min()
        num[r["wave"]] += len(y)
    crane = set(map(tuple, tables["nycrane"][0][:, :2]))
    housing = set(map(tuple, tables["nyhousing"][0][:, :2]))
    assert len(crane & housing) == 84
    by_name = {r["task"]: r for r in sources}
    gardens = civic._fetch(by_name["nygarden"]).parksid.dropna()
    parks = civic._fetch(by_name["nyshore"]).gispropnum.dropna()
    assert not set(gardens) & set(parks)
    old = civic.HERE.parents[1] / "outputs/signal066/panel/camperm.csv"
    if old.is_file():
        with old.open(encoding="utf-8-sig", newline="") as raw:
            ids = {r["id"].lower().strip() for r in csv.DictReader(raw)}
        for task in ("camroof", "camsun"):
            assert not ids & set(civic._fetch(by_name[task]).id.dropna())
        print("No repeated permit IDs in Cambridge. Buildings not matched.")
    print("verified", len(sources), len(tables), sum(num.values()), dict(num))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify()
