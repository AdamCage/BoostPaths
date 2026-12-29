"""062. Exhaustive first-step risk on a balanced binary factorial design.

Run from repository root with the regularization interpreter and -B.
Default: regenerate theory.csv. --check: compare without writing.
--kernel: also compare sufficient statistics against the unmodified 061 kernel.
"""

import argparse
import csv
import os
import sys
import tempfile
from itertools import product
from math import comb, tanh
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
TARGET = HERE / "theory.csv"
ETA = 0.04
STRONG = tanh(0.75) / 2  # P(Y=1 | correct sign) = sigmoid(1.5)
# Probabilities are 0.5 + strength * x1*x2, or 0.5 + strength * x1.
LAWS = [("null", 0.0)]
LAWS += [("interaction", d) for d in (0.005, 0.01, 0.025, 0.05, 0.07, 0.1, 0.2, STRONG)]
LAWS += [("main", d) for d in (0.1, STRONG)]
BUDGETS = ("cover", "3", "12")
SIGNS = np.array([(1, 1), (1, -1), (-1, 1), (-1, -1)])
FIELDS = (
    "probability", "fallback", "pair_structural", "gate_accepts_pair", "recovery",
    "recovery_after_missing_feature", "recovery_positive_j", "recovery_zero_j",
    "recovery_negative_j", "recovery_balanced", "recovery_beneficial",
    "recovery_cos_cost", "recovery_alignment", "gate_minus_early",
    "matched_gate_minus_early", "raw_from_zero_early", "gate_minus_fb",
    "loss_gate", "loss_early", "loss_fb",
)


def design(r, counts):
    """Integer contrasts, sign decisions, and Newton updates for all four cells."""
    pp, pm, mp, mm = counts
    n = 4 * r
    total = pp + pm + mp + mm
    a = pp + pm - mp - mm
    b = pp - pm + mp - mm
    j = pp - pm - mp + mm
    eligible = (total >= 3) & (total <= n - 3)
    numer = total * (n - total)
    root_a = (n - 1) * a**2 > numer
    root_b = (n - 1) * b**2 > numer
    after_a = (2*r - 1) * (b**2 + j**2) + a**2 > numer
    after_b = (2*r - 1) * (a**2 + j**2) + b**2 > numer
    # The first level considered both features and neither passed.
    rescued = ~root_a & ~root_b & (after_a | after_b)
    assert np.all((n - 1) * j[rescued]**2 > numer[rescued])
    p = (total + 0.5) / (n + 1)
    init = np.log(p / (1 - p))
    h = p * (1 - p)
    e = p - 0.5
    k0 = ETA / (1 + n*h)
    k1 = ETA / (2 + n*h)
    k2 = ETA / (4 + n*h)
    return (a, b, j, total, eligible, root_a, root_b, after_a, after_b,
            init, e, k0, k1, k2)


def branch(a, b, budget):
    """Weights of selecting A in the root, and of a valid second split."""
    tie_a = np.where(a*a == b*b, 0.5, (a*a > b*b).astype(float))
    only = 0.0 if budget == "cover" else 2.0**(-int(budget))
    return only + (1 - 2*only) * tie_a, 1 - only, only


def psi(z):
    return np.logaddexp(z/2, -z/2)


def integrate(r):
    n = 4*r
    result = {k: np.zeros((len(LAWS), len(FIELDS))) for k in BUDGETS}
    choose = np.array([comb(r, i) for i in range(r+1)], dtype=float)
    grid = np.indices((r+1, r+1, r+1), dtype=np.int64).reshape(3, -1)
    # Chunk by the first count. No simulation and no sampling of proposals.
    for pp in range(r+1):
        counts = np.vstack([np.full(len(grid[0]), pp), grid])
        (a, b, j, total, eligible, root_a, root_b, after_a, after_b,
         init, e, k0, k1, k2) = design(r, counts)
        mult = choose[counts].prod(axis=0)
        aligned = np.stack([e + x*a + y*b + x*y*j for x, y in SIGNS])
        raw0 = k0 * e
        raw2 = k2 * aligned
        rms2 = np.sqrt(np.mean(raw2**2, axis=0))
        rms0 = np.abs(raw0)
        shared = np.minimum(rms0, rms2)
        nonzero = (rms0 > 1e-15) & (rms2 > 1e-15)
        scale0 = np.divide(shared, rms0, out=np.ones_like(rms0), where=nonzero)
        scale2 = np.divide(shared, rms2, out=np.ones_like(rms2), where=nonzero)
        c0 = psi(init+raw0)
        c2 = psi(init+raw2).mean(axis=0)
        c1a, c1b = [
            (psi(init + k1*(e+x)) + psi(init + k1*(e-x))) / 2
            for x in (a, b)
        ]
        cost = c2 - c0
        matched_cost = psi(init+scale2*raw2).mean(axis=0) - psi(init+scale0*raw0)
        laws = []
        for law, strength in LAWS:
            contrast = a if law == "main" else j
            mass = mult * (0.5+strength)**(2*r+contrast) * (0.5-strength)**(2*r-contrast)
            alignment = strength*k2*contrast
            loss1a = c1a - (strength*k1*a if law == "main" else 0)
            laws.append((mass, alignment, loss1a))

        for budget in BUDGETS:
            p_a, pair, only = branch(a, b, budget)
            p_b = 1 - p_a
            pair_a = pair * after_a
            pair_b = pair * after_b
            after = p_a*pair_a + p_b*pair_b
            rescue = eligible * (p_a*pair_a*~root_a + p_b*pair_b*~root_b)
            single = eligible * only * (pair_a*~root_a + pair_b*~root_b)
            assert np.all(rescue >= single - 1e-15)
            fixed = np.stack([
                np.ones_like(rescue), ~eligible, pair*eligible, eligible*after, rescue,
                single, rescue*(j > 0), rescue*(j == 0), rescue*(j < 0),
                rescue*(total == 2*r),
            ])
            result[budget][:, :len(fixed)] += np.stack([x[0] for x in laws]) @ fixed.T
            for row, (mass, alignment, loss1a) in enumerate(laws):
                loss2 = c2 - alignment
                diff = cost - alignment
                loss_a = np.where(root_a, loss1a, c0)
                loss_b = np.where(root_b, c1b, c0)
                gate = after*loss2 + p_a*(1-pair_a)*loss_a + p_b*(1-pair_b)*loss_b
                fb = pair*loss2 + (1-pair)*(p_a*loss1a + p_b*c1b)
                gate = np.where(eligible, gate, psi(init))
                fb = np.where(eligible, fb, psi(init))
                early_a = np.where(root_a, pair_a*loss2 + (1-pair_a)*loss1a, c0)
                early_b = np.where(root_b, pair_b*loss2 + (1-pair_b)*c1b, c0)
                early = np.where(eligible, p_a*early_a+p_b*early_b, psi(init))
                assert np.max(np.abs(gate - early - rescue*diff)) < 1e-13
                extra = np.stack([
                    rescue*(diff < -1e-14), rescue*cost, rescue*alignment,
                    rescue*diff, rescue*(matched_cost - alignment*scale2)*nonzero,
                    rescue*diff*(total == 2*r),
                    gate-fb, gate, early, fb,
                ])
                result[budget][row, len(fixed):] += extra @ mass

    for budget in BUDGETS:
        for (law, strength), values in zip(LAWS, result[budget], strict=True):
            fields = dict(zip(FIELDS, map(float, values), strict=True))
            assert abs(fields.pop("probability")-1) < 2e-12
            assert abs(fields["gate_minus_early"] - fields["recovery_cos_cost"]
                       + fields["recovery_alignment"]) < 1e-13
            if budget == "cover":
                assert fields["recovery_zero_j"] == 0
                if law == "interaction" and strength >= 0.07:
                    assert fields["gate_minus_early"] < 0
            yield dict(n=n, budget=budget, law=law, strength=strength, **fields)


def check_kernel():
    """Compare every eligible count vector at n=16, all root and level-2 cases."""
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from boostpaths.maxbias_kernel import train
    from boostpaths.symmetric import prepare

    x = np.repeat(SIGNS.astype(float), 4, axis=0)
    prep = prepare(x)
    rng = np.random.default_rng(620777)
    draws = np.zeros((1, 3, 3, 2), dtype=np.int64)
    cases = 0
    worst = 0.0
    for raw in product(range(5), repeat=4):
        if not 3 <= sum(raw) <= 13:
            continue
        c = np.array(raw).reshape(4, 1)
        y = (np.arange(4)[None, :] < c).reshape(-1).astype(np.int64)
        (a, b, j, total, _, root_a, root_b, after_a, after_b,
         init, e, k0, k1, k2) = [v.item() for v in design(4, c)]
        numer = total*(16-total)
        for root, second in product(((0,0,0), (1,1,1), (0,1,0), (1,0,1)), (0,1)):
            draws[0, 0, :, 0] = root
            draws[0, 1, :, 0] = second
            chosen = max(root, key=lambda x: (a, b)[x]**2)
            split_two = second != chosen
            first_ok = (root_a, root_b)[chosen]
            second_ok = split_two and (after_a, after_b)[chosen]
            t = (a, b)[chosen]
            other = (b, a)[chosen]
            s1 = (t*t - numer/15) / 20
            s2 = (other**2 + j*j - (numer-t*t)/7) / 24
            for mode in (0, 1):
                splits, _, vals, _, _, trace = train(
                    *prep, y, draws, init, mode, 8, rng, np.zeros((1,3)))
                assert splits[0,0] == chosen
                assert splits[0,1] == (second if split_two else -1)
                assert splits[0,2] == -1
                ids = (SIGNS[:, chosen] > 0).astype(int)
                if split_two:
                    ids += 2*(SIGNS[:, second] > 0)
                if second_ok or (mode == 0 and split_two):
                    expected = k2*(e + a*SIGNS[:,0] + b*SIGNS[:,1] + j*SIGNS.prod(axis=1))
                elif first_ok or mode == 0:
                    expected = k1*(e + t*SIGNS[:, chosen])
                else:
                    expected = k0*e
                worst = max(worst, abs(trace[0,0,0]-s1),
                            abs(trace[0,1,0] - (s2 if split_two else 0.)),
                            np.max(np.abs(vals[0,ids] - expected)))
                if mode == 1:
                    assert trace[0,0,2] == first_ok and trace[0,1,2] == second_ok
                cases += 1
    assert worst < 1e-12
    print(f"061 kernel: {cases} cases, worst absolute difference {worst:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--kernel", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to retain consistency checks")
    if args.kernel:
        with tempfile.TemporaryDirectory() as cache:
            os.environ["NUMBA_CACHE_DIR"] = cache
            check_kernel()
    rows = [row for n in (8, 16, 32, 64, 128) for row in integrate(n//4)]
    if args.check:
        with TARGET.open(encoding="utf-8", newline="") as src:
            for saved, expected in zip(csv.DictReader(src), rows, strict=True):
                assert saved.keys() == expected.keys()
                for key, value in expected.items():
                    if isinstance(value, str):
                        assert saved[key] == value
                    else:
                        assert abs(float(saved[key]) - value) < 2e-12, key
    else:
        with TARGET.open("w", encoding="utf-8", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} settings {'verified' if args.check else 'written'}")


if __name__ == "__main__":
    main()
