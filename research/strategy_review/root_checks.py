"""Reproduce the supplemental 056–058 calculations from the project root.

Run with the env/regularization interpreter. No model is fitted. The optional
--kernel check calls the original selector on one synthetic root.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORLDS = ("null", "linear", "interaction", "additive", "rare", "proxy")
N = 128


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def min_tv(differences):
    """Move mass from the highest loss difference toward the lowest, or vice versa."""
    m = differences.mean()
    if m == 0:
        return 0.0
    costs = np.sort(differences * np.sign(m))
    if costs[0] > 0:
        return None
    target, distance, capacity = abs(m), 0.0, 1 / len(costs)
    for cost in costs[::-1]:
        reduction = cost - costs[0]
        if reduction > 0 and target <= capacity * reduction:
            return distance + target / reduction
        distance += capacity
        target -= capacity * reduction
    raise ArithmeticError("Unresolved TV radius")


def histories(stage):
    root = REPO / "results" / stage
    name = "shared" if stage == "056" else "adaptive"
    with (root / "gate.csv").open(encoding="utf-8") as file:
        gate = list(csv.DictReader(file))
    models = [name, *(line["right"] for line in gate)]
    raw = {m: np.full((6, 64, 2), np.nan) for m in models}
    with gzip.open(root / "histories.jsonl.gz", "rt", encoding="utf-8") as file:
        for line in file:
            for record in json.loads(line)["rows"]:
                m = record["method"]
                if m in raw and record["step"] == 40 and record["n"] == N:
                    coord = (WORLDS.index(record["world"]), record["repeat"],
                             (10, 100).index(record["d"]))
                    assert np.isnan(raw[m][coord])
                    raw[m][coord] = record["loss"]
    result = []
    for line in gate:
        method = line["right"]
        differences = (raw[name] - raw[method]).mean(axis=2)
        assert np.isfinite(differences).all()
        by_world = differences.mean(axis=1)
        se = np.sqrt(differences.var(axis=1, ddof=1).sum() / 64) / 6
        mean = by_world.mean()
        leave = (by_world.sum() - by_world) / 5
        family = line.get("family", "primary")
        passed = mean < 0 and (family == "mechanism" or
                               (leave.max() < 0 and by_world[4] <= 0.001))
        assert str(bool(passed)) == line["passed"]
        np.testing.assert_allclose(
            [mean, se, leave.max(), leave.min(), by_world[4]],
            [float(line[k]) for k in ("mean", "se", "leave_max", "leave_min", "rare")],
            rtol=0, atol=1e-14)
        result.append(dict(stage=stage, family=family, left=name, right=method, mean=mean, se=se,
                           passed=passed, tv_to_zero=min_tv(by_world),
                           **dict(zip(WORLDS, by_world, strict=True))))
    return result


def pair(a, b, corr):
    """P(choose A), conditional on two admitted balanced splits with signed shifts."""
    x = (a - b) / np.sqrt(2 * (1 - corr))
    y = (a + b) / np.sqrt(2 * (1 + corr))
    z = (a*a - b*b) / (2 * np.sqrt(a*a + b*b - 2*corr*a*b))
    linear = ndtr(z)
    quadratic = ndtr(x)*ndtr(y) + ndtr(-x)*ndtr(-y)
    return linear, quadratic


def draft_numbers():
    root = REPO / "results" / "058"
    with (root / "selection.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 72
    print("disagreements:", {k: sum(round(float(r[k])*int(r["reps"])) for r in rows)
                             for k in ("id_disagreement", "family_disagreement")})
    print("max z:", max(abs(float(r[k])) for r in rows for k in ("shared_z", "quadratic_z")))
    print("boundary cells:", sum(r["m"] == "1" or r["r"] == "0" for r in rows))
    risks = {}
    with (root / "risk.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = tuple(row[j] for j in ("n", "r", "m", "strength", "target"))
            risks.setdefault(key, {})[row["mode"]] = float(row["theory"])
    assert len(risks) == 216
    print("largest absolute Q-L risk:",
          max((abs(d["quadratic"] - d["shared"]), key) for key, d in risks.items()))


def crossing(kernel=False):
    def law(tau):
        return pair(4 / (np.sqrt(32)*tau), 2 / (np.sqrt(32)*tau), 0)
    critical = brentq(lambda t: law(t)[1] - law(t)[0], 0.25, 1.0, xtol=1e-14)
    print("tau* =", critical)
    for tau in (0.25, critical, 1.0):
        print("tau, P_L, P_Q =", tau, *law(tau))
    if not kernel:
        return
    sys.path.insert(0, str(REPO / "src"))
    from boostpaths.noise_kernel import MODES, select
    columns = np.repeat([[-1,-1],[-1,1],[1,-1],[1,1]], 32, axis=0)
    labels = np.concatenate([np.arange(32) < k for k in (14,16,17,17)]).astype(float)
    bins = np.asfortranarray((columns+1)//2, dtype=np.uint8)
    assert labels.sum() == 64 and list(columns.T @ labels) == [4,2]
    ids, h, draws = np.arange(N), np.full(N, .25), np.empty((0,0))
    noise = np.random.default_rng(58042).standard_normal((8192,N))
    scores = -noise @ columns / np.sqrt(N)
    for tau in (0.25, 1.0):
        shift = np.array([4, 2]) / (np.sqrt(32)*tau)
        for mode, value in (("shared", shift**2 + 2*shift*scores),
                            ("quadratic", (scores + shift)**2)):
            winner = value.argmax(axis=1)
            for index, vector in enumerate(noise):
                result = select(bins, ids, .5-labels, h, vector, 2, MODES.index(mode),
                                .85, tau, 3., 10, 1., draws)
                assert result[0] == winner[index] and result[5] == 2
            print(tau, mode, "matches", len(winner), "frequency", np.mean(winner == 0))


def label_law(disagree_each):
    # Counts in (--), (-+), (+-), (++). Both columns are perfectly balanced.
    counts = np.array([N//2-disagree_each, disagree_each, disagree_each, N//2-disagree_each])
    r = 1 - 4*disagree_each/N
    indices = np.indices(tuple(counts + 1), dtype=np.int64).reshape(4,-1)
    k = indices.sum(axis=0)
    ca, cb = np.array([[-1,-1,1,1],[-1,1,-1,1]]) @ indices
    h = k*(N-k)/N**2
    # Integer eligibility test for eps=.10+.75*(4*h)**2.
    low, high = np.minimum(ca**2,cb**2), np.maximum(ca**2,cb**2)
    both = ((N*h/2 >= 1) & (low > 0)
            & (20*N**4*low >= (18*N**4-15*(4*k*(N-k))**2)*high))
    split = (N*h/2 >= 1) & (high > 0)
    greedy = .5 + .5*np.sign(ca**2-cb**2)  # average both feature orders on ties
    pl, pq = greedy.copy(), greedy.copy()
    scale = (.25+3*h[both]) * np.sqrt(N*h[both])
    pl[both], pq[both] = pair(ca[both]/scale, cb[both]/scale, r)
    prob = np.where((k == 0) | (k == N), (k+.5)/(N+1), k / N)
    base = np.log(prob / (1-prob))
    factor = .07 * split / (N*h+6)
    wa, wb = factor*ca, factor*cb

    def symmetric_loss(w):
        return .5*(np.logaddexp(0.,base+w)+np.logaddexp(0.,base-w)-base)

    ra0, rb0, r_skip = symmetric_loss(wa), symmetric_loss(wb), symmetric_loss(0.)
    results = []
    for delta in (0., .025, .10, .25):
        weights = np.ones(k.shape)
        for j, nj in enumerate(counts):
            p = .5 + delta * (-1 if j < 2 else 1)
            weights *= binom.pmf(np.arange(nj+1), nj, p)[indices[j]]
        assert abs(weights.sum() - 1.) < 2e-13
        ra, rb = ra0 - delta*wa, rb0 - delta*r*wb

        def expectation(values):
            return float(np.sum(values*weights))

        def risk(q):
            return expectation(q*ra+(1-q)*rb)

        d = expectation((pq-pl)*(ra-rb))
        assert abs(d - (risk(pq)-risk(pl))) < 3e-15
        results.append(dict(n=N, corr=r, delta=delta, states=len(k),
                            p_split=expectation(split), p_both=expectation(both),
                            p_both_unequal=expectation(both & (low < high)),
                            p_label_signal_L=expectation(pl*split),
                            p_label_signal_Q=expectation(pq*split),
                            risk_skip=expectation(r_skip), risk_greedy_fair=risk(greedy),
                            risk_L=risk(pl), risk_Q=risk(pq), Q_minus_L=d,
                            Q_minus_skip=risk(pq)-expectation(r_skip)))
    return results


if __name__ == "__main__":
    save("root_mixture.csv", histories("056") + histories("057"))
    draft_numbers()
    crossing("--kernel" in sys.argv)
    save("root_labels.csv", [row for d in (32,8,1) for row in label_law(d)])
