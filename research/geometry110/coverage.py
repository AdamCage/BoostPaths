"""Post hoc depth-two proposal bound for 112. Standard library only."""
import argparse
import csv
from fractions import Fraction
from io import StringIO
from math import comb, expm1, log, log1p
from pathlib import Path


TABLE = Path(__file__).resolve().parents[2] / "results/112/coverage.csv"


def hit_probability(total, pairs, draws):
    """Probability of selecting both members of some pair, for disjoint pairs."""
    if not (0 <= 2*pairs <= total and 0 <= draws <= total):
        raise ValueError("Invalid pair count or sample size")
    # Conditional on choosing 2*j specified candidates, all other draws are free.
    # Exact inclusion-exclusion avoids catastrophic cancellation near either end.
    q = Fraction(0)
    fixed = Fraction(1)
    for j in range(1, min(pairs, draws//2) + 1):
        a, b = draws-2*j+2, total-2*j+2
        fixed *= Fraction(a*(a-1), b*(b-1))
        q += (-1)**(j+1)*comb(pairs, j)*fixed
    return q


def opportunity(p, trees, cap=512, order=4):
    """Ideal iid lists for the depth-two mechanism, conditional on active columns."""
    if order < 1 or p < 2*order or cap < 0 or trees < 0:
        raise ValueError("Invalid dimension or budget")
    total = comb(p, order)
    pairs = comb(2*order, order)//2
    m = min(total, cap)
    q = hit_probability(total, pairs, m)
    chance = (0. if trees == 0 else
              1. if float(q) == 1 else -expm1(trees*log1p(-float(q))))
    union = min(Fraction(1), Fraction(trees*pairs*m*(m-1), total*(total-1)))
    return q, chance, union


def table():
    buf = StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(("active", "quadruples", "cap", "trees", "one_tree", "any_tree",
                  "union_bound", "min_expected_risk_u020"))
    def entropy(t):
        return -t*log(t)-(1.-t)*log1p(-t)
    bound = entropy(.7)
    oracle = (entropy(.9)+entropy(.5))/2
    for p in (12, 16, 24, 32, 50, 63, 100, 200):
        for trees in (16, 160, 768):
            q, prob, union = opportunity(p, trees)
            lower = bound - prob*(bound-oracle)
            out.writerow((p, comb(p, 4), 512, trees,
                          *(format(float(z), ".12g") for z in (q, prob, union, lower))))
    return buf.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    expected = table()
    if args.build:
        with TABLE.open("xb") as file:
            file.write(expected)
    if TABLE.read_bytes() != expected:
        raise ValueError("Changed depth-two coverage table")
    print("Verified 24 analytical bounds on depth-two proposal coverage.")


if __name__ == "__main__":
    main()
