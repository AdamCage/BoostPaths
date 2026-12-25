"""Experiment 025. Compare the same search with zero and shuffled history."""

import numpy as np

from .lgb_history import PREFIXES, History, Profile, grid, main


class Controls(History):
    stage = "025"
    methods = (*History.methods, "zero", "shuffle")
    comparisons = (
        ("history", "zero"), ("history", "shuffle"), ("history", "standard"),
        ("history", "matched_zero"), ("history", "matched_shuffle"),
        ("fixed_history", "fixed_zero"), ("fixed_history", "fixed_shuffle"),
        ("fixed_history", "fixed_standard"),
    )
    files = (*History.files, "src/boostpaths/lgb_controls.py", "research/protocols/025.md")

    @staticmethod
    def center(method, seed):
        if method == "zero":
            return np.zeros_like
        if method == "shuffle":
            return np.random.default_rng(seed + 3).permutation
        return History.center(method, seed)

    @staticmethod
    def picks(errors):
        selected = History.picks(errors)
        _, i, j = selected["history"]
        for method in ("zero", "shuffle"):
            selected["matched_" + method] = method, i, j
        for method in Controls.methods:
            p = Profile(.12, 15, 10, 1., 0., 0., 0. if method == "standard" else .5)
            selected["fixed_" + method] = method, grid(method).index(p), PREFIXES.index(80)
        return selected


if __name__ == "__main__":
    main(Controls)
