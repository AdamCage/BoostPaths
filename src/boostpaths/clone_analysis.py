"""Audit and aggregate the conditional root study. Run from the repository root."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from itertools import islice
from math import acos, cosh, isfinite, log, pi, sqrt
from pathlib import Path

from .clone_probability import probabilities
from .clone_study import PLAN, POLICIES, ROOT, TARGETS, encode, grid

BATCH = PLAN["batch"]
REPS = PLAN["reps"]
BLOCKS = REPS // BATCH
SUMMARY = ("selection.csv", "risk.csv")
FILES = (
    "experiments/058.json",
    "research/protocols/058.md",
    "research/058-theory.md",
    "research/058-order.md",
    "research/crosscheck_058.py",
    "research/figure_058.py",
    "research/example_058.py",
    "src/boostpaths/root_replica.py",
    "src/boostpaths/noise_kernel.py",
    "src/boostpaths/clone_study.py",
    "src/boostpaths/clone_probability.py",
    "src/boostpaths/clone_analysis.py",
    "env/regularization/uv.lock",
    "results/058/blocks.csv.gz",
    "results/058/selection.csv",
    "results/058/risk.csv",
    "results/058/selection.png",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"058 check failed: {label}")


def losses(w, rho, p, first):
    """Expected test losses from winner shares for B, A1 and null target laws."""
    base = log(2 * cosh(w / 2))
    effect = PLAN["delta"] * w
    return base - effect * (1 - p), base - effect * (first + rho * (p - first)), base


def cell(key, rows):
    n, r, m, strength, seed = key
    c = 2 if strength == "weak" else (n - r) // 4
    t, rho = r / (2 * n), 1 - r / n
    kappa = 2 * c / (PLAN["tau"] * sqrt(n))
    w = PLAN["eta"] * c / (2 * (n / 8 + PLAN["beta"]))
    base = {
        "n": n,
        "r": r,
        "m": m,
        "strength": strength,
        "c": c,
        "t": t,
        "rho": rho,
        "kappa": kappa,
        "w": w,
    }
    pl, pq, err = probabilities(m, t, kappa)
    prior = m / (m + 1)
    require(0 <= err < PLAN["quad_tol"], "integration error")
    if t == 0 or m == 1:
        require(pl == pq == 0.5, "boundary probabilities")
    else:
        require(0.5 < pl <= pq + err and pq < prior, "interior order")
    if m == 2:
        require(abs(pl - 0.5 - acos(1 - t) / (2 * pi)) < PLAN["quad_tol"], "orthant")
    require(len(rows) == BLOCKS, "missing block")
    mismatch = 0.0
    for j, b in enumerate(rows):
        require(
            (
                int(b["n"]),
                int(b["r"]),
                int(b["m"]),
                b["strength"],
                int(b["seed"]),
                int(b["c"]),
                int(b["block"]),
            )
            == (*key, c, j),
            "block key or order",
        )
        s, q, both, diff = (int(b[k]) for k in ("shared", "quadratic", "both", "different"))
        opposite = s + q - 2 * both
        require(
            0 <= s <= BATCH and 0 <= q <= BATCH and max(0, s + q - BATCH) <= both <= min(s, q),
            "winner counts",
        )
        require(opposite <= diff <= opposite + both, "disagreement counts")
        if t == 0 or m == 1:
            require(diff == opposite, "boundary disagreement")
        for mode in POLICIES:
            first, count = int(b[mode + "_first"]), int(b[mode])
            require(0 <= first <= count, "first wins")
            if t == 0 or m == 1:
                require(first == count, "tie convention")
            for target, expected in zip(
                TARGETS, losses(w, rho, count / BATCH, first / BATCH), strict=True
            ):
                gap = abs(float(b[mode + "_" + target]) - expected)
                require(isfinite(gap) and gap <= 1e-12, "risk reconstruction")
                mismatch = max(mismatch, gap)

    def rate(k):
        return sum(int(b[k]) for b in rows) / REPS

    result = dict(**base, seed=seed, reps=REPS, independent=prior, integration_error=err)
    risks = []
    baseline = losses(w, rho, prior, prior / m)
    for mode, exact in zip(POLICIES, (pl, pq), strict=True):
        observed = rate(mode)
        se = sqrt(exact * (1 - exact) / REPS)
        z = (observed - exact) / se
        require(abs(z) <= PLAN["mc_z_limit"], f"{mode} MC deviation {key}")
        for suffix, value in zip(
            ("theory", "observed", "first", "se", "z"),
            (exact, observed, rate(mode + "_first"), se, z),
            strict=True,
        ):
            result[mode + "_" + suffix] = value
        # With exact copies the deterministic tie-break selects A1 whenever A wins.
        exact_risk = losses(w, rho, exact, exact if r == 0 else exact / m)
        for target, predicted, reference in zip(TARGETS, exact_risk, baseline, strict=True):
            values = [float(b[mode + "_" + target]) for b in rows]
            mean = sum(values) / BLOCKS
            mc_se = sqrt(sum((v - mean) ** 2 for v in values) / (BLOCKS * (BLOCKS - 1)))
            # This expression avoids cancellation for equality cases.
            gamma = {"signal_B": -1.0, "signal_A": (1 + (m - 1) * rho) / m, "null": 0.0}[target]
            delta = PLAN["delta"] * w * (prior - exact) * gamma
            require(abs(predicted - reference - delta) < 1e-12, "risk difference")
            risks.append(
                dict(
                    **base,
                    mode=mode,
                    target=target,
                    independent=reference,
                    theory=predicted,
                    excess=delta,
                    observed=mean,
                    observed_excess=mean - reference,
                    block_se=mc_se,
                    max_block_error=mismatch,
                )
            )
    diff = rate("quadratic") - rate("shared")
    opposite = rate("shared") + rate("quadratic") - 2 * rate("both")
    result.update(
        id_disagreement=rate("different"),
        family_disagreement=opposite,
        q_minus_l_observed=diff,
        q_minus_l_theory=pq - pl,
        paired_se=sqrt((opposite - diff**2) / (REPS - 1)),
    )
    return result, risks


def aggregate(data):
    reader = csv.DictReader(io.StringIO(gzip.decompress(data).decode()))
    results, risks = [], []
    shared = {}
    for key in grid():
        rows = list(islice(reader, BLOCKS))
        item, by_target = cell(key, rows)
        # Shared winners ignore c. At r=0, adding exact copies also leaves Q unchanged.
        n, r, m, strength, _seed = key
        for mode in POLICIES:
            grouping = (n, r, m if r else None, strength if mode == "quadratic" else None, mode)
            counts = [(b[mode], b[mode + "_first"]) for b in rows]
            require(shared.setdefault(grouping, counts) == counts, "common draws")
        results.append(item)
        risks.extend(by_target)
    require(next(reader, None) is None, "extra block")
    return results, risks


def audit(action):
    results, risks = aggregate((ROOT / "blocks.csv.gz").read_bytes())
    for name, rows in zip(SUMMARY, (results, risks), strict=True):
        path = ROOT / name
        if action == "export":
            path.write_bytes(encode(rows))
        else:
            require(path.read_bytes() == encode(rows), name)
    info = {
        "cells": len(results),
        "paired_draws": len(results) * REPS,
        "kernel_winners": len(results) * PLAN["independent_draws"] * len(POLICIES),
        "max_z": max(abs(r[mode + "_z"]) for r in results for mode in POLICIES),
        "max_integration_error": max(r["integration_error"] for r in results),
        "max_block_error": max(r["max_block_error"] for r in risks),
    }
    print(info)
    if action != "export":
        info["sha256"] = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES}
        manifest = ROOT / "manifest.json"
        if action == "seal":
            manifest.write_bytes((json.dumps(info, indent=2) + "\n").encode())
        else:
            require(json.loads(manifest.read_bytes()) == info, "manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "seal", "verify"))
    audit(parser.parse_args().action)
