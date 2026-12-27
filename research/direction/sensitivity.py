"""Paired tuning and pilot averaging on the two known 054 panels."""
import run as core
from run import db, np, pd, HERE, real_data, expit, sha256

PROFILES = ((.1, 3.), (.1, 10.), (.2, 1.), (.2, 10.))
STEPS = (16, 32, 64, 96)
COLUMNS = len(STEPS)*len(PROFILES)


def pilot_and_bag(x, y, test, seed):
    """Same draws and subsets as pilot_factor. Queries are never used in a split."""
    result = np.zeros((len(x), 12))
    probs = []
    for j, (val, pairs) in enumerate(db.pilot_blocks(len(x), seed)):
        d = np.empty((len(val), 4))
        query = np.vstack([x[val], test])
        for k, (a, b, s) in enumerate(pairs):
            draws = np.random.default_rng(s).random((64, 7, x.shape[1]))
            left, right = [db.pilot(x[i], y[i].astype(float), query, draws, False) for i in (a, b)]
            d[:, k] = (left-right)[:len(val)]
            probs.extend([expit(left[len(val):]), expit(right[len(val):])])
        c = d-d.mean(axis=0)
        result[val, 4*j:4*j+4] = np.linalg.solve(np.linalg.cholesky(c.T@c+np.eye(4)), c.T).T
    return result, np.mean(probs, axis=0)


def fit(x, y, test, mode, f, seed, j):
    rate, beta = PROFILES[j]
    return db.DirectionBoost(seed=seed, rate=rate, beta=beta, rounds=max(STEPS),
                             strength=float(mode=="direction"))._fit(
                                 x, y, factor=f if mode=="direction" else None
                             ).predict_prefixes(test, STEPS)


def select(x, y, test, folds, seed):
    oof = {k:np.full((len(y), COLUMNS), np.nan) for k in core.NAMES}
    for b, (tr, va) in enumerate(folds):
        idx = seed+8192*b
        f = db.pilot_factor(x[tr], y[tr], seed=idx)
        for k in core.NAMES:
            for j in range(len(PROFILES)):
                oof[k][va, j*4:j*4+4] = fit(x[tr], y[tr], x[va], k, f, idx, j)
    assert all(np.isfinite(z).all() for z in oof.values())
    chosen = {k:int((np.logaddexp(0., z)-y[:,None]*z).sum(0).argmin()) for k,z in oof.items()}
    idx = seed+8192*3
    f, p = pilot_and_bag(x, y, test, idx)
    pred, details = dict(pilots=np.log(p)-np.log1p(-p)), {}
    for key, mode, i in [("tuned_zero","zero",chosen["zero"]),
                         ("tuned_direction","direction",chosen["direction"]),
                         ("matched","direction",chosen["zero"])]:
        j, t = divmod(i, 4)
        scores = fit(x, y, test, mode, f, idx, j)[:,t]
        a, b = db.calibration_params(oof[mode][:,i], y)
        pred[key] = scores
        pred["cal_"+key] = a*scores+b
        details["profile_"+key] = j
        details["rounds_"+key] = STEPS[t]
    return pred, details


def one(job):
    series, task, r, B, x, y, tr, te, folds, seed = job
    assert series=="base" and B==128 and folds
    p, d = select(x[tr], y[tr], x[te], folds, seed)
    row = dict(task=task, repeat=r, train_hash=real_data.index_hash(tr), **d)
    for k, z in p.items():
        core.metrics(row, z, y[te].astype(float), k)
    return row


if __name__ == "__main__":
    parser = core.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    jobs = [job for job in real_data.jobs() if job[0] == "base"]
    assert len(jobs)==336
    sig = core.signature()
    rows = []
    with core.ProcessPoolExecutor(args.jobs) as pool:
        for i, record in enumerate(pool.map(one, jobs), 1):
            rows.append(record)
            if i%48 == 0:
                print(i, "of", len(jobs), flush=True)
    assert core.signature()==sig
    sig["sensitivity.py"] = sha256(core.Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    (HERE/"sensitivity_inputs.json").write_text(core.json.dumps(sig, indent=2)+"\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(HERE/"sensitivity_runs.csv", index=False, lineterminator="\n")
