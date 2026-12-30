"""Independent balanced-design reconstruction of 215 from the archived binomial counts.

Uses only the Python standard library. The audit conditions on the observations
in the archive, without calling the original generator or any fitting kernels.
"""
from functools import lru_cache
from itertools import product
from math import cosh, exp, fsum, isclose, log, log1p, sqrt
from pathlib import Path
from statistics import stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.confirm143.check_bench import _csv
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, require


LAWS = ("shared", "flipped", "sparse", "switch", "reverse", "null")
COUNTS = (2, 8, 32)
REPS = 128
MODELS = ("local", "prefix", "common", "fixed", "blend", "separate")
PAIRS = (("common", "separate"), ("prefix", "local"), ("blend", "fixed"))
LEFT, RIGHT = (1., 0., 0., 0., 0.), (0., 0., 0., 0., 1.)


def _registered():
    p = _protocol(215)
    _protocol(214)
    require(set(p["files"]) == {"research/share215/plan.md", "research/share215/run.py",
                                "results/214/protocol.json", "src/boostpaths/prefix_paths/kernel.py",
                                "src/boostpaths/subtree_kernel.py"}
            and p["order"] == list(LAWS) and p["counts"] == list(COUNTS)
            and p["repeats"] == REPS and p["models"] == list(MODELS)
            and p["comparisons"] == list(map(list, PAIRS)), "215 protocol")


def _theta(law):
    out = []
    for address in product(range(4), repeat=4):
        a, b, c, d = (1 if branch >= 2 else -1 for branch in address)
        value = {"shared": 4*d, "flipped": 4*a*d, "sparse": 8*d*(address[0] == 0),
                 "switch": 3*(a+b)+5*c*(b+a*d), "reverse": 7*a*b+5*d, "null": 0}
        out.append(value[law]/10.)
    return out


def _gate(z):
    """Open probability and log integral for equally likely on and off states."""
    t = exp(-abs(z))
    return (1. if z >= 0 else t)/(1.+t), max(z, 0.) + log1p(t) - log(2.)


def _average(logs):
    top = max(logs)
    unnormalized = [exp(v-top) for v in logs]
    total = sum(unnormalized)
    return [v/total for v in unnormalized], top + log(total/len(logs))


@lru_cache(maxsize=8192)
def _slabs(energy, curvature):
    # Four equal child masses give three equal nonzero eigenvalues. Curvature
    # already includes power 1/2. Every precision gives a scalar times b.
    factors, logs = [], []
    for ridge in (4., 4.+curvature/4., 4.+2.*curvature):
        factors.append(.5/(ridge+curvature))
        logs.append(energy/(ridge+curvature) - 1.5*log1p(curvature/ridge))
    weights, z = _average(logs)
    return (logs[0], factors[0]), (z, sum(p*f for p, f in zip(weights, factors)))


def _steps(raw, m):
    # At switch L, the step is a sum of the first L common increments and
    # an independent forest rooted at depth L. Build full conditional steps
    # for every switch instead of propagating prefix posterior masses.
    intercept = .5*(sum(raw)-128*m)/(4.+32*m)
    prefix = [[intercept]*256]
    separate = prefix[0].copy()
    log_head, layers = [0.], []
    for parents in (1, 4, 16, 64):
        block = 64//parents
        curv = m*block/8.
        nodes = []
        pooled = [0.]*4
        for start in range(0, 256, 4*block):
            # The common -m/2 offset in each per-cell gradient cancels here.
            sums = [sum(raw[i:i+block]) for i in range(start, start+4*block, block)]
            center = sum(sums)/4.
            b = [v-center for v in sums]
            for j in range(4):
                pooled[j] += b[j]
            nodes.append((b, *_slabs(sum(v*v for v in b)/8., curv)))
        layers.append((block, nodes))
        # One gate on a product of independent fixed-scale priors.
        p, _ = _gate(fsum(fixed[0] for _, fixed, _ in nodes))
        for k, (b, (_, factor), _) in enumerate(nodes):
            for j, v in enumerate(b):
                inc = p*factor*v
                first = (4*k+j)*block
                for i in range(first, first+block):
                    separate[i] += inc
        # A single common vector has the same centered directions and
        # curvature summed over all parents. One gate controls this vector.
        (z, factor), _ = _slabs(sum(v*v for v in pooled)/8., curv*parents)
        p, log_z = _gate(z)
        log_head.append(log_head[-1]+log_z)
        add = [p*factor*v for v in pooled]
        prefix.append([v+add[(i//block) % 4] for i, v in enumerate(prefix[-1])])

    result = {"common": (prefix[-1], RIGHT), "separate": (separate, None)}
    for index, local, blend in ((1, "fixed", "blend"), (2, "local", "prefix")):
        tail = [0.]*256
        integrals = [0.]*256
        scores, fits = [log_head[-1]], [prefix[-1]]
        for level in reversed(range(4)):
            block, nodes = layers[level]
            parents = []
            for k, node in enumerate(nodes):
                z, scale = node[index]
                p, log_z = _gate(z + sum(integrals[4*k:4*k+4]))
                parents.append(log_z)
                for j, v in enumerate(node[0]):
                    inc = scale*v
                    first = (4*k+j)*block
                    for i in range(first, first+block):
                        # A closed local node removes its entire subtree.
                        tail[i] = p*(inc + tail[i])
            integrals = parents
            scores.append(log_head[level]+fsum(parents))
            fits.append([x+y for x, y in zip(prefix[level], tail)])
        weights, _ = _average(scores[::-1])
        result[local] = (fits[-1], LEFT)
        a, b, c, d, e = weights
        result[blend] = ([a*v0+b*v1+c*v2+d*v3+e*v4
                          for v0, v1, v2, v3, v4 in zip(*reversed(fits))], weights)
    return result


def _check_record(row, key, truth):
    require(set(row) == {"law", "m", "j", "counts", "results"}
            and type(row["m"]) is type(row["j"]) is int
            and (row["law"], row["m"], row["j"]) == key
            and set(row["results"]) == set(MODELS), (215, key, "schema"))
    counts = bytes.fromhex(row["counts"])
    require(len(counts) == 256 and max(counts) <= row["m"] and counts.hex() == row["counts"],
            (215, key, "binomial counts"))
    record = {}
    for model, (step, weights) in _steps(counts, row["m"]).items():
        mse = fsum((v-t)**2 for v, t in zip(step, truth, strict=True))/256
        # E[logistic loss] with P(Y=1) = 1/2 + theta/4.
        loss = fsum(log(2*cosh(v/2.))-v*t/4. for v, t in zip(step, truth))/256
        saved = row["results"][model]
        fields = {"mse", "loss"} if weights is None else {"mse", "loss", "weights"}
        require(saved.keys() == fields, (215, key, model, "score schema"))
        for name, value in (("loss", loss), ("mse", mse)):
            require(isclose(value, saved[name], rel_tol=0., abs_tol=2e-12),
                    (215, key, model, name, value, saved[name]))
        avg = None
        if weights is not None:
            logged = saved["weights"]
            require(len(logged) == 5 and abs(fsum(logged)-1.) < 1e-13
                    and all(0 <= p <= 1 and abs(p-q) < 2e-12 for p, q in zip(logged, weights)),
                    (215, key, model, "prefix posterior", logged, weights))
            avg = sum(j*p for j, p in enumerate(weights))
        record[model] = dict(mse=mse, loss=loss, prefix=avg)
    return record


def check215():
    _registered()
    journal = iter(archive(215, len(LAWS)*len(COUNTS)*REPS))
    means, effects = [], []
    for law, m in product(LAWS, COUNTS):
        truth = _theta(law)
        records = [_check_record(next(journal), (law, m, j), truth) for j in range(REPS)]
        for model in MODELS:
            avg = {k: fsum(r[model][k] for r in records)/REPS if value is not None else None
                   for k, value in records[0][model].items()}
            means.append(dict(law=law, n=m*256, model=model, **avg))
        for (a, b), metric in product(PAIRS, ("mse", "loss")):
            d = [r[a][metric]-r[b][metric] for r in records]
            effects.append(dict(law=law, n=m*256, model=a, rival=b, metric=metric,
                                delta=fsum(d)/REPS, se=stdev(d)/sqrt(REPS),
                                wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d)))
    _csv(215, "means", "law n model", means)
    _csv(215, "effects", "law n model rival metric", effects)
    print("215 verified 2,304 count vectors, 13,824 step risks, 11,520 switch posteriors, "
          "108 means and 108 paired effects.")


if __name__ == "__main__":
    check215()
