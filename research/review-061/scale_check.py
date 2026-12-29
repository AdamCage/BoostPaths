"""Descriptive transfer check after the synthetic probe. Only published 061 splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from controls import HERE, calibration_params, np, pd, study
from probe import PROFILE, BoostPath, _margin, prepare, proposals, proxy


def fit_scale3(x, y, test, seed, coefficient):
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    prep = prepare(x)
    paths = []
    for m in range(3):
        draws = np.ascontiguousarray(
            proposals(prep, PROFILE, seed if m == 0 else [seed, 48307, m])[:, :, :3]
        )
        rng = np.random.default_rng([seed, 61201, m])
        params = proxy(*prep, y, draws, init, rng, coefficient)
        paths.append(BoostPath(init, x.shape[1], *params, np.zeros((512, 5))))
    return _margin(paths, test)


def one(job):
    _, _, _, n, x, y, tr, te, folds, seed = job
    meta = study.metadata(job)
    assert len(folds) == 3 or meta["fallback"]
    rows = []
    for name, c in [("Scale3", 1.0), ("Gate3", 0.0)]:
        oof = np.full(n, np.nan)
        for k, (a, v) in enumerate(folds):
            oof[v] = fit_scale3(x[tr[a]], y[tr[a]], x[tr[v]], seed + 8192 * k, c)
        if folds:
            assert np.isfinite(oof).all()
            a, b = calibration_params(oof, y[tr])
            z = fit_scale3(x[tr], y[tr], x[te], seed + 24576, c)
        else:
            a, b = 1.0, 0.0
            z = np.full(len(te), np.log((y[tr].sum() + 0.5) / (n - y[tr].sum() + 0.5)))
        rows.append(
            dict(
                **meta,
                model=name,
                slope=a,
                intercept=b,
                **study.metrics(y[te], a * z + b),
                **{"raw_" + k: val for k, val in study.metrics(y[te], z).items()},
            )
        )
    return rows


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers", type=int, default=3)
    arg.add_argument("--check", action="store_true")
    arg.add_argument("--dev", action="store_true")
    args = arg.parse_args()
    batch = "development" if args.dev else "new"
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = pool.map(one, list(study.jobs(batch)))
        data = pd.DataFrame([row for block in blocks for row in block])
    assert len(data) == (336 if args.dev else 288)
    ref = study.read(HERE.parent / "maxbias" / (batch + ".csv")).query(
        "model=='Gate' and binary_any==0"
    )
    check = data.query("model=='Gate3'").merge(ref, on=study.KEY, validate="1:1")
    assert len(check) == len(ref) == (152 if args.dev else 132)
    for m in ["loss", "raw_loss", "auc", "brier"]:
        np.testing.assert_allclose(
            check[m + "_x"], check[m + "_y"], atol=1.0e-11, rtol=0.0
        )
    print(data.groupby(["B", "model"])[["loss", "raw_loss", "auc"]].mean())
    path = HERE / ("scale_dev.csv" if args.dev else "scale_check.csv")
    if args.check:
        pd.testing.assert_frame_equal(data, study.read(path), atol=1e-10, rtol=0.0)
    else:
        data.to_csv(path, index=False, lineterminator="\n")
