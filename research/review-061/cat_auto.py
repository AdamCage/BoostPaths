"""Post hoc depth-3 CatBoost check with automatic learning rate, 1000 rounds."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from controls import CAT_GRID, HERE, _cat, calibration_params, np, pd, study


def margins(x, y, test, seed):
    z = [_cat(x, y, test, seed + m, CAT_GRID[1]) for m in range(3)]
    return np.vstack([z[0], np.mean(z, axis=0)])


def one(job):
    _, _, _, n, x, y, tr, te, folds, seed = job
    meta = study.metadata(job)
    assert len(folds) == 3 and not meta["fallback"]
    oof = np.full((2, n), np.nan)
    for k, (a, v) in enumerate(folds):
        oof[:, v] = margins(x[tr[a]], y[tr[a]], x[tr[v]], seed + 8192 * k)
    assert np.isfinite(oof).all()
    result = []
    for name, u, z in zip(
        ["CatAuto", "CatAutox3"], oof, margins(x[tr], y[tr], x[te], seed + 24576)
    ):
        a, b = calibration_params(u, y[tr])
        result.append(
            dict(
                **meta,
                model=name,
                slope=a,
                intercept=b,
                **study.metrics(y[te], a * z + b),
                **{"raw_" + k: val for k, val in study.metrics(y[te], z).items()},
            )
        )
    return result


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers", type=int, default=4)
    arg.add_argument("--check", action="store_true")
    args = arg.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = pool.map(one, list(study.jobs("new")))
        df = pd.DataFrame([row for block in blocks for row in block])
    assert len(df) == 288
    ref = study.read(HERE.parent / "maxbias/competitors.csv").query(
        "model == 'CatCV' and choice == 1"
    )
    check = df.query("model == 'CatAuto'").merge(ref, on=study.KEY, validate="1:1")
    assert len(check) == len(ref) == 74
    for m in ["loss", "raw_loss", "auc", "brier"]:
        np.testing.assert_allclose(
            check[m + "_x"], check[m + "_y"], atol=1.0e-11, rtol=0.0
        )
    print(df.groupby(["B", "model"])[["loss", "raw_loss", "auc"]].mean())
    path = HERE / "cat_auto.csv"
    if args.check:
        pd.testing.assert_frame_equal(df, study.read(path), atol=1e-10, rtol=1e-10)
    else:
        df.to_csv(path, index=False, lineterminator="\n")
