"""144. Compression bounds and exhaustive reference games."""
from math import comb
from pathlib import Path

from research.joint115 import run as source
from boostpaths.concentrated import ConcentratedTableBoost
from boostpaths.streamed import StreamedTableBoost
from boostpaths.table_snapshot import TableSnapshot
import numpy as np
import pandas as pd
from scipy.special import expit


OUT = Path("results/144")
BUDGETS = (0., 1e-6, .01, .1)
GROUPS = np.array([4, 0, 3, 0, 5, 1, 2, 1])
METHODS = {"stream": StreamedTableBoost, "concentrated": ConcentratedTableBoost}
MECHANISMS = ("smooth", "parity", "mixed")


def jobs():
    return [(method, family, seed) for method in METHODS for family in MECHANISMS
            for seed in range(144001, 144013)]


def estimator(method, seed):
    return METHODS[method](n_estimators=64, patience=15, random_state=seed)


def signature():
    files = ("research/stream144/plan.md", "research/stream144/run.py", "research/joint115/run.py",
             "src/boostpaths/table_snapshot.py", "src/boostpaths/compiled.py", "src/boostpaths/streamed.py",
             "results/142/manifest.json", "env/regularization/uv.lock")
    return dict(jobs=list(map(list, jobs())), budgets=list(BUDGETS), groups=GROUPS.tolist(),
                defaults={m: estimator(m, 0).get_params() for m in METHODS},
                files={f: source.hash_file(f) for f in files})


def inputs(family, seed):
    a, b = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    x = a.normal(size=(1024, 8))
    test = b.normal(size=(256, 8))
    smooth = 1.4*x[:, 0]-.75*x[:, 3]+1.6*np.tanh(x[:, 4]*x[:, 2])
    sign = np.where(x[:, :4] > 0., 1., -1.).prod(1)*1.75
    mixed = np.where(x[:, 7] > 0., smooth, sign)
    raw = dict(smooth=smooth, parity=sign, mixed=mixed)[family]
    y = (a.random(len(x)) < expit(raw)).astype(int)
    return x, y, test


def coalitions(test, refs):
    players = GROUPS.max()+1
    ids = np.arange(2**players)
    switched = ((ids[:, None] >> GROUPS) & 1).astype(bool)
    matrix = np.zeros((len(ids), players))
    for j in range(players):
        for i in range(len(ids)):
            if (i >> j) & 1:
                continue
            c = 1./(players*comb(players-1, i.bit_count()))
            matrix[i, j] -= c
            matrix[i+(1 << j), j] += c
    hybrids = np.where(switched[None, :, :], test[:, None, :], refs[:, None, :])
    return hybrids.reshape(-1, test.shape[1]), matrix


def check(m, test, refs, scores, matrix):
    f = scores.reshape(len(refs), len(matrix))
    phi = f @ matrix
    errors, terms = [], []
    for i, ref in enumerate(refs):
        base, effects = m.explain(test[i:i+1], reference=ref, groups=GROUPS)
        terms.append(effects[0])
        errors.extend([abs(base-f[i, 0]), abs(base+effects.sum()-f[i, -1]),
                       abs(effects[0]-phi[i]).max()])
    return np.array(terms), float(max(errors))


def near_cuts(m, x):
    extra = []
    for s in m.estimators_[0].steps_[:4]:
        for j, t in zip(s.tree.columns, s.tree.cuts, strict=True):
            block = x[:3].copy()
            block[:, j] = [np.nextafter(t, -np.inf), t, np.nextafter(t, np.inf)]
            extra.append(block)
    return np.vstack(extra) if extra else x[:0]


def fit(job):
    method, family, seed = job
    x, y, test = inputs(family, seed)
    refs = x[:8]
    games, matrix = coalitions(test[:8], refs)
    opts = {"groups": GROUPS} if method == "concentrated" else {}
    m = estimator(method, seed).fit(x, y, **opts)
    probe = np.vstack([games, test, test[:32]*1e6, near_cuts(m, test)])
    original = m.decision_function(probe)
    phi, err = check(m, test, refs, original[:len(games)], matrix)
    results = []
    for b in BUDGETS:
        snap = TableSnapshot(budget=b).capture(m)
        z = snap.decision_function(probe)
        effects, error = check(snap, test, refs, z[:len(games)], matrix)
        results.append(dict(budget=b, paths=len(snap.retained_), steps=int(sum(snap.rounds_)),
                            radius=snap.radius_, delta=float(abs(original-z).max()),
                            delta_p=float(abs(expit(original)-expit(z)).max()),
                            delta_phi=float(abs(effects-phi).max()), error=max(err, error),
                            digest=source.digest(z, effects)))
    return dict(method=method, family=family, seed=seed, probes=len(probe), paths=len(m.estimators_),
                steps=int(sum(m.rounds_)), results=results, original=source.digest(original, phi))


def validate(a):
    r = a["radius"]
    if not (0 <= r <= a["budget"] and 0 <= a["error"] <= 1e-9 and 0 <= a["delta"] <= r+1e-9
            and 0 <= a["delta_p"] <= r/4+1e-9 and 0 <= a["delta_phi"] <= 2*r+1e-9):
        raise ValueError("Exceeded uniform tolerance")


def tables(rows):
    results = []
    for key, row in zip(jobs(), rows, strict=True):
        if (row["method"], row["family"], row["seed"]) != key:
            raise ValueError("Unexpected job")
        k, n = row["paths"], row["steps"]
        for b, a in zip(BUDGETS, row["results"], strict=True):
            if (b != a["budget"] or not 1 <= a["paths"] <= k or not 1 <= a["steps"] <= n
                    or (not b and (a["paths"], a["steps"]) != (k, n))):
                raise ValueError("Unexpected pruning")
            validate(a)
            k, n = a["paths"], a["steps"]
            results.append(dict(method=key[0], family=key[1], seed=key[2], saved=1-n/row["steps"],
                                **{name: v for name, v in a.items() if name != "digest"}))
    frame = pd.DataFrame(results)
    means = frame.groupby(["method", "budget"]).agg(
        {**dict.fromkeys(("saved", "paths", "steps"), "mean"),
         **dict.fromkeys(("radius", "delta", "delta_p", "delta_phi", "error"), "max")})
    return dict(tasks=frame, means=means.reset_index())


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
