"""Exploratory follow-up. See mixture_design.md, run from repository root."""
import bridge as br
from bridge import b, OUT, REF, STEPS, expit, softmax, smooth, features, pd, np
from catboost import CatBoostClassifier
from scipy.optimize import minimize

GRID = [8, 16, 32, 64, 128, 256, 512, 1000]


def fit(kind, x, y, test, seed):
    if kind == 'cat':
        return b.predict("cat_random", x, y, test, seed, steps=STEPS)[0]
    m = CatBoostClassifier(random_seed=seed, thread_count=1, verbose=False,
                           allow_writing_files=False).fit(x, y)
    assert m.tree_count_ == GRID[-1]
    return np.column_stack([m.predict(test, ntree_end=t, prediction_type="RawFormulaVal",
                                      thread_count=1) for t in GRID])


def calibrate(z, y, pred):
    def objective(ab):
        margin = ab[0]*z+ab[1]
        shift = ab-[1., 0.]
        e = expit(margin)-y
        loss = (np.logaddexp(0., margin)-margin*y).sum()+4*(shift @ shift)
        return loss, np.array([e @ z, e.sum()])+8*shift
    opt = minimize(objective, [1., 0.], jac=True, bounds=[(0, None), (None, None)],
                   options={"ftol": 1.e-13, "gtol": 1.e-9, "maxls": 50})
    assert opt.success, opt.message
    return expit(opt.x[0]*pred+opt.x[1])


def predict(kind, x, y, xt, seed, folds):
    oof = np.full((len(y), 8), np.nan)
    finals = []
    for k, (a, v) in enumerate(folds):
        scores = fit(kind, x[a], y[a], np.vstack([x[v], xt]), seed+k*8192)
        oof[v] = scores[:len(v)]
        finals.append(expit(scores[len(v):, -1]))
    z = fit(kind, x, y, xt, seed+3*8192)
    assert np.isfinite(oof).all()
    loss = np.logaddexp(0., oof)-y[:, None]*oof
    f = features(oof)
    curves = smooth(f, features(z), loss)
    w = softmax(-32*curves, axis=1)
    train_w = softmax(-32*smooth(f, f, loss), axis=1)
    amp = softmax(-32*smooth(abs(oof[:, -1:]), abs(z[:, -1:]), loss), axis=1)
    p = expit(z)
    finals.append(p[:, -1])
    return dict(full=p[:, -1], cv=p[:, loss.mean(0).argmin()],
                hard=p[np.arange(len(z)), curves.argmin(1)],
                soft=p @ softmax(-32*loss.mean(0)), local=(p*w).sum(1),
                batch=p @ w.mean(0), train=p @ train_w.mean(0), amp=(p*amp).sum(1),
                cal=calibrate(oof[:, -1], y, z[:, -1]), bag=np.mean(finals, axis=0))


def one(job):
    panel, name, x, y, r = job
    i = b.NAMES.index(name)
    tr, te, folds = b.partition(i, r, y)
    seed = b.model_seed(i, r, 0, 0)
    row = dict(panel=panel, task=name, repeat=r,
               train_hash=br.sha256(tr.astype("<i8").tobytes()).hexdigest())
    with br.threadpool_limits(limits=1):
        for kind in ("cat", "std"):
            pred = predict(kind, x[tr], y[tr], x[te], seed, folds)
            for key, p in pred.items():
                assert np.all((0 < p) & (p < 1))
                row[kind+"_"+key] = -np.where(y[te], np.log(p), np.log1p(-p)).mean()
                row["bs_"+kind+"_"+key] = np.mean((p-y[te])**2)
    return row


def verify(raw):
    keys = ["panel", "task", "repeat", "train_hash"]
    s = pd.read_csv(OUT/"bridge_runs.csv")
    v = raw.merge(s, on=keys, suffixes=["", "_ref"], validate="1:1")
    assert len(v) == len(raw) == 336
    for m in ("cv", "soft", "hard", "full", "local"):
        ref = "cat_soft_local" if m == "local" else "cat_"+m+"_ref"
        np.testing.assert_allclose(v["cat_"+m], v[ref], rtol=0, atol=1e-11)
    c = pd.read_csv(REF/"choices.csv").query("cap == 640 and draw == 0 and method == 'cat_default'")
    d = raw.merge(c, on=keys[:3], validate="1:1")
    assert len(d) == 336
    np.testing.assert_allclose(d.std_full, d.logloss, atol=1e-11, rtol=0)
    print("Maximum default CatBoost replay error", (d.std_full-d.logloss).abs().max())
    return raw.drop(columns=["repeat", "train_hash"]).groupby(["panel", "task"]).mean()


def summarize(task):
    lines = []
    ids = np.random.default_rng(81571).integers(len(task), size=(20000, len(task)))
    for metric in ("", "bs_"):
        for kind in ("cat_", "std_"):
            k = metric + kind
            pairs = [(k+"local", k+m) for m in ("soft", "batch", "train", "amp", "cv", "cal", "bag", "full")]
            pairs += [(k+m, metric+"std_full") for m in ("local", "hard", "soft", "train", "cv", "cal", "bag", "amp")]
            for a, c in dict.fromkeys(pairs):
                delta = (task[a]-task[c]).values
                lo, hi = np.quantile(delta[ids].mean(1), [.025, .975])
                lines.append(dict(left=a, right=c, left_mean=task[a].mean(), right_mean=task[c].mean(),
                                  delta=delta.mean(), sd=delta.std(ddof=1), low=lo, high=hi,
                                  median=np.median(delta), wins=(delta < -1e-12).sum(),
                                  harm01=(delta > .01).sum()))
    return pd.DataFrame(lines)


def main():
    parser = br.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    file = OUT/"mixture_runs.csv"
    if args.refit:
        jobs = [(*data, r) for data in b.panels() for r in range(8)]
        records = []
        with br.ProcessPoolExecutor(args.jobs) as pool:
            for j, row in enumerate(pool.map(one, jobs), 1):
                records.append(row)
                if j % 16 == 0:
                    print(j, "of", len(jobs), flush=True)
        raw = pd.DataFrame(records)
        verify(raw)
        raw.to_csv(file, index=False, lineterminator="\n")
    task = verify(pd.read_csv(file))
    summary = summarize(task)
    for name, df in (("tasks", task.reset_index()), ("effects", summary)):
        f = OUT / f"mixture_{name}.csv"
        if args.refit:
            df.to_csv(f, index=False, lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(df, pd.read_csv(f), atol=1e-12, rtol=0)
    print(summary[~summary.left.str.startswith("bs_")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
