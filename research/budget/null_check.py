"""Exact finite-population checks for literature_b.md, §4. No training data required."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb
from pathlib import Path
import os
import sys
import tempfile

import numpy as np


def mean(seq):
    return sum(seq, F(0)) / len(seq)


def formula(g, b):
    """Analytic expressions only. The permutation oracle does not call this."""
    n = len(g)
    c = n - b
    mu = mean(g)
    s2, s3, s4 = [sum((x - mu)**r for x in g) for r in (2, 3, 4)]
    v = s2 / n
    f1, f2, f3, f4 = [F(comb(b, r), comb(n, r)) if r <= b else F(0)
                      for r in range(1, 5)]
    m2 = (f1 - f2)*s2
    m3 = (f1 - 3*f2 + 2*f3)*s3
    m4 = (f1 - 7*f2 + 12*f3 - 6*f4)*s4 + 3*(f2 - 2*f3 + f4)*s2**2
    a = F(1, b + 2) + F(1, c + 2)
    d = 2*mu*(F(b, b + 2) - F(c, c + 2))
    var = a*a*(m4 - m2*m2) + 2*a*d*m3 + d*d*m2
    noise = b*c*v/(n-1) if n > 1 else F(0)
    left = ((b*mu)**2 + noise)/(b + 2)
    right = ((c*mu)**2 + noise)/(c + 2)
    return left, right, var, (m2, m3, m4), a, d


def score(total, n, z, b):
    """Score if b of n rows go left, with left gradient sum z."""
    return z*z/(b + 2) + (total - z)**2/(n - b + 2)


def populations(n):
    # All unordered multisets on a finite alphabet and one non-dyadic case.
    for values in combinations_with_replacement((-7, -2, 0, 3, 6), n):
        yield tuple(F(x, 8) for x in values)
    yield tuple(F(3*i - 10, 13) for i in range(n))


def one_parent(kernel):
    """Each index subset occurs b!(n-b)! times under all n! permutations."""
    ng = nb = nsub = 0
    worst = 0.
    for n in range(1, 9):
        for g in populations(n):
            ng += 1
            total = sum(g)
            total64 = sum(map(float, g))
            sq64 = sum(float(x)**2 for x in g)
            for b in range(n + 1):
                nb += 1
                # Multiplicities are preserved even when gradient values repeat.
                law = Counter(sum(part, F(0)) for part in combinations(g, b))
                nsub += law.total()
                assert law.total() == comb(n, b)
                prob = {z: F(count, law.total()) for z, count in law.items()}
                empirical_left = sum(p*z*z/(b+2) for z, p in prob.items())
                observed = {z: score(total, n, z, b) for z in law}
                expectation = sum(p*observed[z] for z, p in prob.items())
                variance = sum(p*(observed[z]-expectation)**2 for z, p in prob.items())
                location = sum(p*z for z, p in prob.items())
                moments = tuple(sum(p*(z-location)**r for z, p in prob.items())
                                for r in (2, 3, 4))
                left, right, var, predicted, a, d = formula(g, b)
                assert (empirical_left, expectation, variance, moments) == (
                    left, left+right, var, predicted), (g, b)
                centered = [a*((z-location)**2 - moments[0]) + d*(z-location) for z in law]
                assert all(observed[z]-expectation == q for z, q in zip(law, centered))
                assert sum(prob[z]*q for z, q in zip(law, centered)) == 0
                actual = kernel.null_term(n, total64, sq64, b)
                worst = max(worst, abs(actual - float(empirical_left)))
    assert worst < 2e-14
    print(f"populations={ng} cases={nb} subsets={nsub} max_null_term_error={worst:.3g}")


def multiple_parents():
    """Product of all within-parent index permutations, including repeated values."""
    blocks = [tuple(F(x, 8) for x in v) for v in [(1, -3, 5, 6), (0, 0, -7), (3, -2), (1,)]]
    permutations_by_parent = [list(permutations(g)) for g in blocks]
    ntests = nstates = 0
    for cuts in product(*(range(len(g)+1) for g in blocks)):
        ntests += 1
        tables = []
        expectation = variance = F(0)
        for g, b, orders in zip(blocks, cuts, permutations_by_parent):
            left, right, var = formula(g, b)[:3]
            expectation += left + right
            variance += var
            tables.append([score(sum(g), len(g), sum(u[:b], F(0)), b) for u in orders])
        vals = [sum(items) for items in product(*tables)]
        nstates += len(vals)
        empirical = mean(vals)
        assert empirical == expectation and mean([(v-empirical)**2 for v in vals]) == variance
    print(f"multi_parent_cases={ntests} joint_permutations={nstates}")


def maximum():
    """Exhaustively check the example in §4.4, including every ordered sequence."""
    scores = []
    for plus in combinations(range(4), 2):
        g = tuple(F(1 if i in plus else -1, 2) for i in range(4))
        scores.append(tuple(score(sum(g), 4, g[0]+g[i], 2) for i in (1, 2, 3)))
    null = tuple(map(mean, zip(*scores)))
    assert null == (F(1, 6),)*3
    centered = [tuple(v-m for v, m in zip(row, null)) for row in scores]
    assert all(sorted(row) == [F(-1, 6), F(-1, 6), F(1, 3)] for row in centered)
    maxima = tuple(map(max, centered))
    for obs in maxima:
        assert F(sum(v >= obs for v in maxima), len(maxima)) == 1
    nseq = 0
    for k in range(1, 10):
        for row in centered:
            hist = Counter(max(path) for path in product(row, repeat=k))
            nseq += hist.total()
            result = sum(z*m for z, m in hist.items()) / hist.total()
            assert result == F(1, 3) - F(1, 2)*F(2, 3)**k
    print(f"labelings={len(scores)} max={maxima[0]} p=1 ordered_draws={nseq}")


@lru_cache(maxsize=16384)
def average_partition(g, b):
    """Direct enumeration, independent of formula() and null_term()."""
    return mean([score(sum(g), len(g), sum(part, F(0)), b)
                 for part in combinations(g, b)])


def local_score(groups, mask, g, dev):
    """Exact raw, permutation mean and geometry for a shared split."""
    raw = null = penalty = F(0)
    children = {}
    for parent, rows in groups.items():
        left = [i for i in rows if not mask[i]]
        right = [i for i in rows if mask[i]]
        block = tuple(sorted(g[i] for i in rows))
        null += average_partition(block, len(left))
        for bit, child in enumerate((left, right)):
            if child:
                children[parent + (bit,)] = child
                raw += sum(g[i] for i in child)**2 / (len(child) + 2)
                penalty += sum(sum(v[i] for i in child)**2 for v in dev) / (3*(len(child) + 2))
    return raw, null, penalty, children


def joint_identity():
    """§4.5 on common cells, including a nonzero extra term."""
    groups = {(): list(range(6))}
    nested = {(0,): [0], (1,): [1, 2, 3, 4, 5]}
    base = tuple(F(i+1, 8) for i in range(6))
    d1 = tuple(F(1 if i % 2 else -1, 32) for i in range(6))
    d2 = tuple(F(1 if i % 3 else -1, 32) for i in range(6))
    dev = (d1, d2, tuple(-x-y for x, y in zip(d1, d2)))
    count = positive = 0
    for cells in (groups, nested):
        for mask in product((0, 1), repeat=6):
            extra = mean([local_score(cells, mask, d, dev)[1] for d in dev])
            assert extra >= 0
            for labels in ((0,)*6, (1, 1, 1, 0, 0, 0), (1, 0, 1, 0, 1, 1)):
                gbar = tuple(p-y for p, y in zip(base, labels))
                raw, null, _, _ = local_score(cells, mask, gbar, dev)
                terms = []
                for d in dev:
                    g = tuple(x+y for x, y in zip(gbar, d))
                    s, expected, c, _ = local_score(cells, mask, g, dev)
                    terms.append(s-expected-c)
                assert mean(terms) == raw-null-extra
                count += 1
                positive += extra > 0
    assert positive
    print(f"shared_candidate={count} extra_positive={positive}")


def replay(kernel):
    """Compare exact argmaxes with grow() on fixed binary-feature proposals."""
    n = 8
    # The first two masks can force three occupied parents out of four.
    masks = (15, 3, 1, 7, 17, 25, 32, 51, 54, 60, 67, 82, 85, 99, 120, 128)
    xt = np.array([[(v >> i) & 1 for i in range(n)] for v in masks], dtype=float)
    sizes = np.ones(len(xt), dtype=np.int64)
    gaps = np.full((len(xt), 1), .5)
    pools = (tuple(range(16)), (0,), (1,), tuple(reversed(range(16))))
    designs = ((pools[0],), (pools[1], pools[2], pools[3], (1, 0), pools[0]))
    zeros = (F(0),)*n
    offset = tuple(F(1 if i % 3 else -1, 16) for i in range(n))
    dev = (zeros, offset, tuple(-x for x in offset))
    ntrees = nlevels = changed = negative = ties = 0
    eps = F(1, 10**12)
    for plan in designs:
        depth = len(plan)
        draw = np.zeros((depth, 16, 2), dtype=np.int64)
        for j, cols in enumerate(plan):
            draw[j, :len(cols), 0] = cols
        fixed = np.array(list(map(len, plan)), dtype=np.int32)
        for labels in product((0, 1), repeat=n):
            for probs in ((F(1, 2),)*n, tuple(F(i % 6 + 1, 8) for i in range(n))):
                g = tuple(p-y for p, y in zip(probs, labels))
                # Both runs differ only in the use of geometry. B is on in both.
                for geometry in (False, True):
                    groups = {(): list(range(n))}
                    expected = [-1]*depth
                    counts = [0]*depth
                    for j, cols in enumerate(plan):
                        counts[j] = len(cols)
                        options = []
                        for col in cols:
                            raw, null, penalty, kids = local_score(groups, xt[col], g, dev)
                            if len(kids) > len(groups):
                                value = raw - (penalty if geometry else 0)
                                options.append((col, value-null, value, kids))
                        if not options:
                            break
                        selected = original = options[0]
                        for opt in options[1:]:
                            if opt[1] > selected[1] + eps:
                                selected = opt
                            if opt[2] > original[2] + eps:
                                original = opt
                        changed += selected[0] != original[0]
                        negative += selected[1] < 0
                        ties += sum(opt[1] == selected[1] for opt in options) > 1
                        expected[j], groups = selected[0], selected[3]
                        nlevels += 1
                    target = [0]*n
                    for bits, rows in groups.items():
                        for i in rows:
                            target[i] = sum(v << j for j, v in enumerate(bits))
                    ids = np.empty(n, dtype=np.int32)
                    chosen = np.full(depth, -1, dtype=np.int32)
                    cuts = np.zeros(depth)
                    attempts = np.zeros(depth, dtype=np.int32)
                    width = kernel.grow(
                        xt, sizes, gaps, draw, np.array(g, dtype=float), np.array(dev, dtype=float),
                        len(xt), .25, fixed, True, geometry, ids, chosen, cuts, attempts)
                    assert chosen.tolist() == expected and ids.tolist() == target
                    assert width == 2**sum(c >= 0 for c in expected)
                    assert attempts.tolist() == counts and np.all(cuts[chosen >= 0] == .5)
                    ntrees += 1
    assert min(changed, negative, ties) > 0
    print(f"grow_calls={ntrees} chosen_levels={nlevels} changed_by_B={changed} "
          f"negative={negative} ties={ties}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    with tempfile.TemporaryDirectory() as cache:
        os.environ["NUMBA_CACHE_DIR"] = cache
        from boostpaths import search_kernel as impl

        one_parent(impl)
        multiple_parents()
        maximum()
        joint_identity()
        replay(impl)
        print("PASS", "numba" if getattr(impl.grow, "signatures", ()) else "python")
