"""Independent balanced-design audit of 217, conditional on the archived draws."""
from fractions import Fraction
from itertools import product
from math import comb, cosh, fsum, isclose, log, sqrt
from pathlib import Path
from statistics import stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.confirm143.check_bench import _csv
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, require, table
from research.share215.check import LAWS, COUNTS, REPS, _average, _gate, _registered, _slabs, _theta


PREFIX = tuple(2**j-1 for j in range(5))
FREE = tuple(range(16))
MODELS = ("local", "prefix", "free")


def _parts(mask):
    """Partition a mask into common single levels and maximal local runs."""
    start = 0
    for level in range(4):
        if mask & (1 << level):
            if start < level:
                yield (start, level)
            yield (level, level)
            start = level+1
    if start < 4:
        yield (start, 4)


PARTS = [tuple(_parts(mask)) for mask in FREE]


def _segments(counts, m):
    """Integrated step and log likelihood for every possible independent segment."""
    # Complete balanced table. At any parent the three estimable contrast
    # directions have equal curvature. Subtracting the parent mean removes
    # the constant -m/2 in the per-cell gradients.
    pieces, nodes = {}, {}
    totals = counts
    for j in reversed(range(4)):
        parents, block = 4**j, 4**(3-j)
        layer = []
        pooled = [0.]*4
        up = []
        for i in range(0, len(totals), 4):
            row = totals[i:i+4]
            total = sum(row)
            up.append(total)
            b = [v-total/4. for v in row]
            for k, v in enumerate(b):
                pooled[k] += v
            # Use the conditional local three-scale integral from the 215 audit.
            _, (z, factor) = _slabs(sum(v*v for v in b)/8., m*block/8.)
            layer.append((z, [v*factor for v in b]))
        nodes[j] = layer
        totals = up
        # The common slab always has fixed precision four and pooled curvature 8m.
        (z, factor), _ = _slabs(sum(v*v for v in pooled)/8., 8.*m)
        prob, evidence = _gate(z)
        parts = [v*prob*factor for v in pooled for _ in range(block)]
        pieces[j, j] = evidence, parts*parents

    for stop in range(1, 5):
        # A truncated local forest is independent of every lower common level.
        # Integrate each node only to the end of its run. A closed gate removes
        # both its own increment and the entire conditional descendant step.
        tail = [0.]*(4**stop)
        evidence = tail
        for start in reversed(range(stop)):
            width = 4**(stop-start-1)
            logs, fitted = [], []
            for i, (z, inc) in enumerate(nodes[start]):
                p, log_z = _gate(z + fsum(evidence[4*i:4*i+4]))
                logs.append(log_z)
                for k, v in enumerate(inc):
                    a = (4*i+k)*width
                    fitted.extend(p*(v+x) for x in tail[a:a+width])
            tail, evidence = fitted, logs
            pieces[start, stop] = (fsum(logs), [v for v in fitted for _ in range(4**(4-stop))])
    return .5*(totals[0]-128*m)/(4.+32*m), pieces


def _scores(counts, m, truth):
    base, pieces = _segments(counts, m)
    evidence = [fsum(pieces[part][0] for part in seq) for seq in PARTS]
    out = {}
    for model, masks in zip(MODELS, ((0,), PREFIX, FREE), strict=True):
        weights, _ = _average([evidence[mask] for mask in masks])
        # Average the full conditional segment estimates across the finite model list.
        mass = {}
        for mask, w in zip(masks, weights):
            for part in PARTS[mask]:
                mass[part] = mass.get(part, 0.) + w
        step = [base]*256
        for part, w in mass.items():
            step = [s+w*v for s, v in zip(step, pieces[part][1], strict=True)]
        mse = fsum((v-t)**2 for v, t in zip(step, truth, strict=True))/256
        loss = fsum(log(2*cosh(v/2.))-v*t/4. for v, t in zip(step, truth))/256
        out[model] = dict(mse=mse, loss=loss)
        if model != "local":
            levels = [fsum(w for mask, w in zip(masks, weights) if mask & (1 << j))
                      for j in range(4)]
            out[model].update(weights=weights, level=levels)
    return out


def _record(row, key, truth, seen):
    require(set(row) == {"law", "m", "j", "counts", "results"}
            and type(row["m"]) is type(row["j"]) is int
            and (row["law"], row["m"], row["j"]) == key
            and set(row["results"]) == set(MODELS), (217, key, "schema"))
    counts = bytes.fromhex(row["counts"])
    require(len(counts) == 256 and max(counts) <= row["m"] and counts.hex() == row["counts"]
            and counts not in seen, (217, key, "invalid or repeated draw"))
    seen.add(counts)
    scores = _scores(counts, row["m"], truth)
    for model, target in scores.items():
        saved = row["results"][model]
        require(saved.keys() == target.keys(), (217, key, model, "metrics"))
        for k, expected in target.items():
            actual = saved[k]
            if isinstance(expected, list):
                require(len(actual) == len(expected)
                        and all(0 <= v <= 1.+1e-14 and abs(v-u) <= 3e-12
                                for v, u in zip(actual, expected))
                        and (k != "weights" or abs(fsum(actual)-1.) <= 1e-13),
                        (217, key, model, k, actual, expected))
            else:
                require(abs(actual-expected) < 2e-12, (217, key, model, k, actual, expected))
    return scores


def _primary(wins, delta):
    # Symmetry turns the right tail into a lower tail. All 128 draws count,
    # including ties. Use exact rational arithmetic through the decision.
    p = Fraction(sum(comb(REPS, losses) for losses in range(REPS-wins+1)), 2**REPS)
    passed = p < Fraction(1, 20) and delta < 0
    row, = table(217, "primary", 1)
    require(set(row) == {"wins", "trials", "p", "delta", "passed"}
            and int(row["wins"]) == wins and int(row["trials"]) == REPS
            and row["passed"] == str(passed)
            and isclose(float(row["delta"]), delta, rel_tol=6e-12, abs_tol=1e-14),
            (217, "primary result", row))
    # No absolute tolerance. The CSV has twelve significant digits and p can be 2^-128.
    require(abs(Fraction(row["p"])-p) <= p*Fraction(5, 10**12),
            (217, "exact one-sided tail", row["p"], p))
    return float(p)


def check217():
    _registered()
    p = _protocol(217)
    require(set(p["files"]) == {"research/revisit217/plan.md", "research/revisit217/run.py",
                                "results/215/protocol.json", "results/215/effects.csv",
                                "src/boostpaths/projected_paths/kernel.py"}
            and p["order"] == list(LAWS) and p["counts"] == list(COUNTS)
            and p["repeats"] == REPS and p["seed"] == 217 and p["alpha"] == .05
            and p["primary"] == ["reverse", 2048], "217 protocol")
    count = len(LAWS)*len(COUNTS)*REPS
    seen = {bytes.fromhex(r["counts"]) for r in archive(215, count)}
    journal = iter(archive(217, count))
    means, primary = [], None
    for law, m in product(LAWS, COUNTS):
        truth = _theta(law)
        draws = [_record(next(journal), (law, m, j), truth, seen) for j in range(REPS)]
        # A return is any shared level preceded by a local one. Count shared
        # assignments regardless of the posterior on their activation gates.
        hist = [fsum(r["free"]["weights"][mask] for r in draws)/REPS for mask in FREE]
        returns = fsum(hist[mask] for mask in FREE if mask & (mask+1))
        shared = fsum(hist[mask]*mask.bit_count() for mask in FREE)
        for metric in ("mse", "loss"):
            avg = {model: fsum(r[model][metric] for r in draws)/REPS for model in MODELS}
            diff = [r["free"][metric]-r["prefix"][metric] for r in draws]
            delta, wins = fsum(diff)/REPS, sum(d < -1e-12 for d in diff)
            means.append(dict(law=law, n=m*256, metric=metric, **avg, delta=delta,
                              se=stdev(diff)/sqrt(REPS), wins=wins, returns=returns, shared=shared))
            if (law, m*256, metric) == ("reverse", 2048, "mse"):
                primary = _primary(wins, delta)
    _csv(217, "means", "law n metric", means)
    require(primary is not None, "Missing 217 primary")
    print(f"217 verified {count:,} new draws, local and both mask posteriors, "
          f"36 summaries and exact one-sided p={primary:.12g}.")


if __name__ == "__main__":
    check217()
