"""Post-hoc diagnosis of the sole 032 disagreement across interpolation grids."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import expected_priority, worlds


def main():
    folder = Path("results/032")
    with (folder / "histories.csv").open(newline="", encoding="utf-8") as stream:
        d = np.array([float(r["gaussian"]) - float(r["expected"])
                      for r in csv.DictReader(stream)])
    with (folder / "precision.csv").open(newline="", encoding="utf-8") as stream:
        precision = list(csv.DictReader(stream))
    fine = d - np.array([float(s["loss_delta"]) for s in precision])
    idx = np.random.default_rng(32_009_999).integers(64, size=(3, 10000, 64))
    for v in (d, fine):
        sample = v.reshape(3, 64)[np.arange(3)[:, None, None], idx].mean(axis=(0, 2))
        print("Mean and 95% interval", v.mean(), np.quantile(sample, [.025, .975]))

    only, = [s for s in precision if int(s["same_structure"]) == 0]
    data = worlds.generate(only["world"], 550, int(only["data_seed"]))
    a = expected_priority.fit(data.X, data.y)
    b = expected_priority.fit(data.X, data.y, resolution=8192)
    tree = np.flatnonzero(((a.features != b.features) | (a.borders != b.borders)).any(axis=1))[0]
    node, = np.flatnonzero(a.features[tree] != b.features[tree])
    assert a.children[tree, node] == b.children[tree, node]
    child = a.children[tree, node]
    ids, increments = a.trace(data.X)
    alternative = b.trace(data.X)[0]
    margin = increments[:, :tree].cumsum(axis=1)[:, -1]
    p = expit(margin)
    left = ids[:, tree] == child
    right = ids[:, tree] == child+1
    other_left = alternative[:, tree] == child
    other_right = alternative[:, tree] == child+1
    np.testing.assert_array_equal(left | right, other_left | other_right)
    print("World/repeat, zero-based tree/node", only["world"], only["repeat"], tree, node)
    for group in (left & other_left, right & other_right):
        print("Exchanged rows: margins, labels", margin[group], data.y[group])
    for group in (left, right, other_left, other_right):
        g, h = np.sum(p[group] - data.y[group]), np.sum(p[group] * (1.-p[group]))
        print("Child n, G, H", group.sum(), g, h)


if __name__ == "__main__":
    main()
