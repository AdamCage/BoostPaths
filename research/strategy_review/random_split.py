"""Random outer draws, no prevalence information in sampling. See random_split_design.md."""
import mixture as m
from mixture import br, b, pd, np, expit, OUT
from sklearn.model_selection import StratifiedKFold


def adjust(x, y, z, kind):
    def objective(ab):
        margin = ab[0]*x+ab[1]
        shift = ab-[1., 0.]
        e = expit(margin)-y
        return ((np.logaddexp(0., margin)-margin*y).sum()+4*(shift @ shift),
                np.array([e @ x, e.sum()])+8*shift)
    bounds = [(1., 1.) if kind == "offset" else (0., None),
              (0., 0.) if kind == "slope" else (None, None)]
    opt = m.minimize(objective, [1., 0.], jac=True, bounds=bounds,
                     options={"ftol":1.e-13,"gtol":1.e-9,"maxls":50})
    assert opt.success
    return expit(opt.x[0]*z+opt.x[1]), opt.x


def model(x, y, query, seed, split):
    if np.bincount(y, minlength=2).min() < 3:
        p = np.full(len(query), (y.sum()+.5)/129)
        return dict.fromkeys(["full","cv","hard","local","amp","cal","offset","slope","cvcal"], p), (1., 0.), 1
    folds = StratifiedKFold(3, shuffle=True, random_state=split+10000)
    oof = np.full((len(y), 8), np.nan)
    for k, (a, v) in enumerate(folds.split(x, y)):
        oof[v] = m.fit("std", x[a], y[a], x[v], seed+k*8192)
    z = m.fit("std", x, y, query, seed+3*8192)
    loss = np.logaddexp(0., oof)-y[:, None]*oof
    curves = m.smooth(m.features(oof), m.features(z), loss)
    amp = m.smooth(abs(oof[:, -1:]), abs(z[:, -1:]), loss)
    i = loss.mean(0).argmin()
    p = expit(z)
    out = dict(full=p[:, -1], cv=p[:, i], hard=p[np.arange(len(z)), curves.argmin(1)],
               local=(p*m.softmax(-32*curves, axis=1)).sum(1),
               amp=(p*m.softmax(-32*amp, axis=1)).sum(1))
    out["cal"], ab = adjust(oof[:, -1], y, z[:, -1], "cal")
    np.testing.assert_allclose(out["cal"], m.calibrate(oof[:, -1], y, z[:, -1]))
    for k in ("offset","slope"):
        out[k], _ = adjust(oof[:, -1], y, z[:, -1], k)
    out["cvcal"], _ = adjust(oof[:, i], y, z[:, i], "cal")
    return out, ab, 0


def one(job):
    panel, task, x, y, r = job
    i = b.NAMES.index(task)
    split = 8157400+100*i+r
    perm = np.random.default_rng(split).permutation(len(y))
    tr, te = perm[:128], perm[128:]
    with br.threadpool_limits(limits=1):
        p, ab, fallback = model(x[tr], y[tr], x[te], b.model_seed(i, r, 0, 0), split)
    row = dict(panel=panel, task=task, repeat=r, n_pos=y[tr].sum(), fallback=fallback,
               a=ab[0], b=ab[1], train_hash=br.sha256(tr.astype("<i8").tobytes()).hexdigest())
    for k, prob in p.items():
        assert np.all((0 < prob) & (prob < 1))
        row[k] = -np.where(y[te], np.log(prob), np.log1p(-prob)).mean()
        row["bs_"+k] = np.mean((y[te]-prob)**2)
    return row


def summary(data):
    assert len(data) == 168 and set(data.task) == set(b.NAMES)
    assert data.train_hash.nunique() == len(data)
    task = data.groupby("task").mean(numeric_only=True)
    print("Fallback", data.fallback.sum(), "mean slope", data.a.mean(), "mean offset", data.b.mean())
    ids = np.random.default_rng(81571).integers(42, size=(20000, 42))
    rows = []
    for metric in ("", "bs_"):
        for l, c in [("cal","full"),("cal","cv"),("cal","hard"),("cal","local"),
                     ("hard","cv"),("local","amp"),("slope","full"),("offset","full"),
                     ("cvcal","cal"),("cal","slope"),("cv","full")]:
            x, y = task[metric+l], task[metric+c]
            d = (x-y).values
            lo, hi = np.quantile(d[ids].mean(1), [.025, .975])
            rows.append(dict(left=metric+l, right=metric+c, A=x.mean(), B=y.mean(), delta=d.mean(),
                             low=lo, high=hi, wins=(d < -1e-12).sum(), ties=(abs(d)<=1e-12).sum()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = br.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", default=5, type=int)
    args = parser.parse_args()
    file = OUT/"random_runs.csv"
    dest = OUT/"random_effects.csv"
    if args.refit:
        tasks = [(*p, r) for p in b.panels() for r in range(4)]
        rows = []
        with br.ProcessPoolExecutor(args.jobs) as pool:
            for j, row in enumerate(pool.map(one, tasks), 1):
                rows.append(row)
                if j % 16 == 0:
                    print(j, "of", len(tasks), flush=True)
        pd.DataFrame(rows).to_csv(file, index=False, lineterminator="\n")
    s = summary(pd.read_csv(file))
    if args.refit:
        s.to_csv(dest, index=False, lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(s, pd.read_csv(dest), atol=1e-12, rtol=0)
    print(s.round(6).to_string(index=False))
