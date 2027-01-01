"""Reproduce reviews/effects.csv using only D's published aggregate CSV files."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import io
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .. import statistics as stats


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results" / "consolidation" / "c01"
OUTPUT = HERE / "effects.csv"
STUDIES = ("D", "trajectory", "interactions", "field_refit", "maxbias_control", "catboost_guard")
INTERACTIONS = (
    ("local-2", "axis-local"), ("local-4", "local-2"), ("local-4", "shared-pool"),
    ("local-4", "global-FE"), ("common252", "axis252"), ("cycle252", "common252"),
    ("axis252", "axis-local"), ("catboost-FE", "catboost"), ("xgboost-FE", "xgboost"),
    ("lightgbm-FE", "lightgbm"),
)
FIELD_REFIT = (
    ("fresh255", "off255"), ("fee255", "off255"), ("energy255", "fresh255"),
    ("energy255", "off255"), ("frozen255", "fresh255"), ("energy255", "frozen255"),
    ("frozen238", "axis238"), ("shrink238", "axis238"), ("shrink238", "frozen238"),
    ("shrink238", "triple238"),
)
MAXBIAS = (
    ("max061_1", "fb061_1"), ("max061_3", "fb061_3"),
    ("max061_3", "max061_1"), ("fb061_3", "fb061_1"),
)
TRAJECTORY = (
    ("length", "standard"), ("curvature", "standard"), ("adaptive", "standard"),
    ("adaptive", "shrink"), ("shrink", "standard"), ("prior", "standard"),
    ("noisy_length", "noisy_standard"), ("noisy_length", "length"),
    ("noisy_standard", "standard"),
)
D_CONTEXT = (
    ("refit238", "axis237"), ("cycle252", "common252"), ("common252", "axis252"),
    ("clip252", "common252"), ("cycle252", "clip252"), ("cycle252", "axis252"),
    ("maxbias061", "symmetric060"), ("compact090", "symmetric060"),
    ("adaptive131", "axis131"), ("aligned198", "off198"),
    ("weave262", "bare262"), ("strand261", "tree261"), ("weave262", "strand261"),
    ("weave262", "local-4"), ("weave262", "compact090"),
    ("weave262", "catboost"), ("strand261", "catboost"), ("local-4", "catboost"),
    ("compact090", "catboost"), ("pursuit070", "off070"),
)


def read(study, table, keys):
    with (RESULTS / study / (table + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        result = {}
        for row in csv.DictReader(src):
            key = tuple(row[k] for k in keys)
            if row["panel"] != "D" or key in result:
                raise ValueError((study, table, key))
            result[key] = row
        return result


@lru_cache(maxsize=4)
def draws(n):
    return stats._frequency_matrix(n)


def check(a, b, where):
    # Input CSV fields have already been independently rounded to 15 significant digits.
    if not math.isclose(float(a), float(b), abs_tol=2e-12, rel_tol=2e-12):
        raise ValueError((where, a, b))


class Panel:
    def __init__(self, study):
        self.study = study
        if not (RESULTS / study / "scoring.json").is_file():
            raise ValueError(f"{study} scoring incomplete")
        self.rank = read(study, "ranking", ("mode", "method"))
        self.pairs = read(study, "pairs", ("mode", "candidate", "reference"))
        self.coverage = read(study, "coverage", ("mode", "method"))
        self.family = read(study, "families", ("mode", "method", "family"))
        tasks = read(study, "tasks", ("mode", "method", "task"))
        self.roster = {}
        if self.rank.keys() != self.coverage.keys():
            raise ValueError(study)
        for key, row in self.rank.items():
            group = [r for (mode, method, _), r in self.family.items() if (mode, method) == key]
            self.roster[key] = sorted(
                (r["family"], task, int(r["folds"]))
                for (mode, method, task), r in tasks.items() if (mode, method) == key
            )
            if len(group) != int(row["families"]) or len(self.roster[key]) != int(row["tasks"]):
                raise ValueError(key)
            for name in ("folds", "tasks", "failures"):
                check(row[name], sum(int(r[name]) for r in group), (*key, name))
            for name in ("loss", "cpu"):
                check(row[name], np.mean([float(r[name]) for r in group]), (*key, name))

    def contrast(self, kind, a, b, c=None, d=None):
        """Two arms mean a-b. Four arms mean (a-b)-(c-d), within each family."""
        arms = [a, b] if c is None else [a, b, c, d]
        if any(self.roster[a] != self.roster[key] for key in arms):
            raise ValueError(("mismatched tasks", arms))
        names = sorted({family for family, _, _ in self.roster[a]})

        def vector(key):
            return np.array([float(self.family[key + (name,)]["loss"]) for name in names])

        delta = vector(a) - vector(b)
        if c is not None:
            delta -= vector(c) - vector(d)
        if not np.isfinite(delta).all() or len(names) < 3:
            raise ValueError(arms)
        low, high = np.quantile(draws(len(names)) @ delta, [.025, .975])
        first, second = self.rank[a], self.rank[b]
        row = dict(study=self.study, kind=kind)
        for letter, key in zip("abcd", (a, b, c, d)):
            row[letter + "_mode"], row[letter] = key or ("", "")
        row.update(
            families=len(names), tasks=first["tasks"], folds=first["folds"],
            mean=delta.mean(), median=np.median(delta), low=low, high=high,
            **stats._signs(delta), **stats._sensitivity(delta, names),
        )
        for field in ("failures", "reference_failures", "cpu_delta", "cpu_ratio",
                      "common_folds", "common_families", "common_delta"):
            row[field] = ""
        if c is None:
            cpu_a, cpu_b = float(first["cpu"]), float(second["cpu"])
            row.update(
                failures=first["failures"], reference_failures=second["failures"],
                cpu_delta=cpu_a - cpu_b, cpu_ratio=cpu_a / cpu_b if cpu_b else "",
            )
            if a[0] == b[0]:
                pair = self.pairs[a[0], a[1], b[1]]
                for field in ("mean", "median", "low", "high", "best", "worst", "sign_p",
                              "wins", "ties", "losses", "without1_low", "without1_high",
                              "without2_low", "without2_high", "cpu_delta", "cpu_ratio"):
                    if pair[field] != "":
                        check(row[field], pair[field], (*arms, field))
                # Preserve published names of omitted families in the presence of exact ties.
                for field in ("best_family", "worst_family", "without1_low_omit",
                              "without1_high_omit", "without2_low_omit", "without2_high_omit"):
                    row[field] = pair[field]
                ca, cb = self.coverage[a], self.coverage[b]
                for field in ("common_folds", "common_families"):
                    check(ca[field], cb[field], (*arms, field))
                    row[field] = ca[field]
                if int(ca["common_folds"]):
                    row["common_delta"] = float(ca["common_loss"]) - float(cb["common_loss"])
        return row

    def compare(self, *methods, kind="control"):
        return self.contrast(kind, *((self.study, name) for name in methods))


def trajectory(panel):
    for suffix in ("_raw", "_cal"):
        for a, b in TRAJECTORY:
            yield panel.compare(a + suffix, b + suffix)
        yield panel.compare(*[arm + suffix for arm in
                             ("noisy_length", "noisy_standard", "length", "standard")],
                            kind="noise_interaction")
    for arm in sorted({s for pair in TRAJECTORY for s in pair}):
        yield panel.compare(arm + "_cal", arm + "_raw")
    for prefix in ("", "noisy_"):
        yield panel.compare(*(prefix + arm for arm in
                              ("length_cal", "standard_cal", "length_raw", "standard_raw")),
                            kind="calibration_interaction")


def context(panel):
    for mode in sorted({mode for mode, _ in panel.rank}):
        for a, b in D_CONTEXT:
            if (mode, a) in panel.rank and (mode, b) in panel.rank:
                yield panel.contrast("context", (mode, a), (mode, b))
    for mode, ref in [("fixed", "uncalibrated"), ("numeric", "fixed"), ("six", "fixed")]:
        for m, method in sorted(panel.rank):
            if m == mode:
                yield panel.contrast("between_modes", (m, method), (ref, method))


def collect():
    panels = {name: Panel(name) for name in STUDIES}
    numeric = panels["trajectory"].roster[("trajectory", "standard_raw")]
    for name in ("trajectory", "interactions", "field_refit", "maxbias_control"):
        if any(roster != numeric for roster in panels[name].roster.values()):
            raise ValueError("Numeric D roster mismatch")
    yield from trajectory(panels["trajectory"])
    for name, pairs in (("interactions", INTERACTIONS), ("field_refit", FIELD_REFIT),
                        ("maxbias_control", MAXBIAS),
                        ("catboost_guard", (("catboost_no_ctr", "catboost"),))):
        for pair in pairs:
            yield panels[name].compare(*pair)
    yield panels["interactions"].compare("local-4", "axis-local", kind="supplement")
    yield panels["maxbias_control"].compare(*MAXBIAS[1], *MAXBIAS[0], kind="paths_interaction")
    yield from context(panels["D"])


def render():
    with threadpool_limits(limits=1, user_api="blas"):
        rows = list(collect())
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate effects.csv")
    args = parser.parse_args()
    output = render()
    if args.write:
        OUTPUT.write_text(output, encoding="utf-8", newline="")
    elif output != OUTPUT.read_text(encoding="utf-8"):
        raise ValueError("effects.csv out of date")
    print(f"{output.count(chr(10))-1} D contrasts verified")
