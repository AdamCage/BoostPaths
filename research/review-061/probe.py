"""Matched-logit synthetic controls in probe_plan.md. No real data."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from timing import (
    HERE,
    PROFILE,
    BoostPath,
    StratifiedKFold,
    _margin,
    calibration_params,
    expit,
    np,
    pd,
    prepare,
    proposals,
    schedules,
    sim,
    t,
    train,
)

from boostpaths.maxbias_kernel import blend, njit, split

N = 32
MODES = ["fb", "gate", "max", "local_vec", "scale"]


@njit(cache=True)
def proxy(xt, sizes, gaps, y, draws, init, rng, coefficient):
    # Diagnostic implementation for n<=128 and three levels only.
    rounds, depth = draws.shape[:2]
    n = len(y)
    assert n <= 128 and depth == 3
    splits = np.full((rounds, depth), -1, np.int32)
    cuts = np.zeros((rounds, depth))
    values = np.zeros((rounds, 1 << depth))
    z = np.full(n, init)
    g, h = np.empty(n), np.empty(n)
    trace = np.zeros(5)
    for it in range(rounds):
        for i in range(n):
            p = 1.0 / (1.0 + np.exp(-z[i]))
            g[i] = p - y[i]
            h[i] = p * (1.0 - p)
        ids = np.zeros(n, np.int32)
        width = 1
        w = blend(ids, g, h, width, np.zeros(1), 1.0)
        for d in range(depth):
            col, cut, _ = split(
                xt, sizes, gaps, draws[it, d], g, ids, width, 1, 8, rng, 0.0, trace
            )
            if col < 0:
                break
            splits[it, d], cuts[it, d] = col, cut
            b = coefficient * np.sqrt(width) * np.var(g)
            a = max(0.0, 1.0 - b / trace[0]) if trace[0] > 1.0e-12 else 0.0
            width *= 2
            w = blend(ids, g, h, width, w, a)
        delta = 0.04 * w[ids]
        assert (
            np.sum(np.logaddexp(0.0, z + delta) - np.logaddexp(0.0, z) - delta * y)
            <= 1.0e-11
        )
        z += delta
        values[it, :width] = 0.04 * w
    return splits, cuts, values


def fit(x, y, test, seed, check):
    prep = prepare(x)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    paths = {name: [] for name in MODES}
    for m in range(3):
        draws = np.ascontiguousarray(
            proposals(prep, PROFILE, seed if m == 0 else [seed, 48307, m])[:, :, :3]
        )
        rng = np.random.default_rng([seed, 61201, m])
        ref = None
        for mode, tag in enumerate(MODES[:4]):
            weights = np.zeros((512, 3))
            if mode == 3:
                assert ref is not None
                weights = schedules(ref, seed, m)["local_vec"]
            params = train(*prep, y, draws, init, mode, 8, rng, weights)
            if mode == 2:
                ref = params[-1][:, :, 2].copy()
            if mode == 1 and check:
                for a, b in zip(proxy(*prep, y, draws, init, rng, 0.0), params[:3]):
                    np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-12)
            paths[tag].append(BoostPath(init, x.shape[1], *params[:4]))
        params = proxy(*prep, y, draws, init, rng, 1.0)
        paths["scale"].append(BoostPath(init, x.shape[1], *params, np.zeros((512, 5))))
    return {k: _margin(paths[k], test) for k in MODES}


def one(job):
    j, shape, interaction = job

    def rng(stream):
        return np.random.default_rng([619073, j, stream])

    x = rng(0).standard_normal((128, 12))
    xt = rng(1).standard_normal((2048, 12))

    def signal(u):
        z = np.sign(u[:, 0]) if shape == "step" else u[:, 0]
        return 1.5 * z * (np.sign(u[:, 1]) if interaction else 1.0)

    y = (rng(2).random(128) < expit(signal(x))).astype("int64")
    truth = signal(xt)
    p = expit(truth)

    def risk(z):
        return np.mean(np.logaddexp(0.0, z) - p * z)

    seed = int(rng(3).integers(1 << 30))
    cvseed = int(rng(4).integers(1 << 30))
    assert min(y.sum(), len(y) - y.sum()) >= 3
    folds = list(StratifiedKFold(3, shuffle=True, random_state=cvseed).split(x, y))
    oof = {k: np.full(len(y), np.nan) for k in MODES}
    for k, (a, v) in enumerate(folds):
        for tag, z in fit(x[a], y[a], x[v], seed + 8192 * k, j == 0).items():
            oof[tag][v] = z
    out = []
    for tag, z in fit(x, y, xt, seed + 24576, j == 0).items():
        assert np.isfinite(oof[tag]).all()
        a, b = calibration_params(oof[tag], y)
        if j == 0 and tag in ("fb", "gate", "max"):
            obj = sim.MaxBiasBoost(mode=tag, seed=seed).fit(x, y, folds=folds)
            np.testing.assert_allclose(
                obj.decision_function(xt), a * z + b, atol=1e-11, rtol=0.0
            )
        out.append(
            {
                "shape": shape,
                "interaction": interaction,
                "repeat": j,
                "seed": seed,
                "cvseed": cvseed,
                "model": tag,
                "bayes": risk(truth),
                "raw": risk(z),
                "cal": risk(a * z + b),
                "slope": a,
                "intercept": b,
            }
        )
    return out


def summarize(data):
    out = []
    assert len(data) == N * 4 * 5
    for shape, df in data.groupby("shape"):
        assert df.groupby("repeat").bayes.std().max() < 1.0e-12
        for metric in ("raw", "cal"):
            z = df.pivot(
                index="repeat", columns=["interaction", "model"], values=metric
            )
            assert z.shape == (N, 10) and z.notna().all().all()

            def record(term, kind, u, shape=shape, metric=metric):
                e = t.ppf(0.975, N - 1) * u.std() / np.sqrt(N)
                out.append(
                    {
                        "shape": shape,
                        "metric": metric,
                        "term": term,
                        "kind": kind,
                        "mean": u.mean(),
                        "lo": u.mean() - e,
                        "hi": u.mean() + e,
                    }
                )

            for model in MODES:
                for k, kind in enumerate(["main", "interaction"]):
                    record(model, kind, z[k, model])
                if model == "max":
                    continue
                a = z[0, "max"] - z[0, model]
                b = z[1, "max"] - z[1, model]
                for kind, d in zip(["main", "interaction", "change"], [a, b, b - a]):
                    record("max-" + model, kind, d)
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    jobs = [(j, s, k) for j in range(N) for s in ("step", "linear") for k in (0, 1)]
    one(jobs[0])
    with ProcessPoolExecutor(args.workers) as pool:
        data = pd.DataFrame([row for block in pool.map(one, jobs) for row in block])
    summary = summarize(data)
    for name, df in [("probe_runs", data), ("probe_summary", summary)]:
        path = HERE / (name + ".csv")
        if args.check:
            pd.testing.assert_frame_equal(
                df, pd.read_csv(path), check_exact=False, atol=1e-10, rtol=0.0
            )
        else:
            df.to_csv(path, index=False, lineterminator="\n")
    print(
        summary.query("metric=='cal' and term.str.startswith('max-')").to_string(
            index=False
        )
    )
