"""Matched stress test for variance-based selection. See stress_design.md."""
import local_probe as lp
from local_probe import np, pd, HERE, student
from threadpoolctl import threadpool_limits

R, SEED = 128, 81572
WORLDS = ("contrast", "equal", "null")


def law(w, a):
    x = a[:, :12]
    s, u, v = ((np.sign(a[:, j])+.6*np.sign(a[:, j+1]))/np.sqrt(1.36) for j in (0, 12, 14))
    high = x[:, 4] > 0
    strength = np.where(high, 1.8, .1)
    f = strength*s
    noise = a[:, -1]
    floor = np.ones(len(x))
    if w == "equal":
        other = np.where(high, .1, 1.8)
        return x, f+other*u+noise, f, floor+other**2, 4.25
    if w == "null":
        return x, strength*np.where(high, u, v)+noise, f*0, floor+strength**2, 2.625
    assert w == "contrast"
    return x, f+noise, f, floor, 2.625


def one(key):
    w, r = key
    rng = np.random.default_rng([SEED, r])
    x, y, _, _, scale = law(w, rng.normal(size=(128, 17)))
    test, _, truth, floor, _ = law(w, rng.normal(size=(512, 17)))
    with threadpool_limits(limits=1):
        p, aux = lp.learn(x, y, test, SEED+100*r)
    p["constant"] = np.full(len(test), y.mean())
    risks = {k:np.mean((v-truth)**2+floor)/scale for k, v in p.items()}
    return dict(world=w, r=r, var_y=scale, **aux, **risks)


def summarize(data):
    lines = []
    assert len(data) == R*3 and np.isfinite(data.drop(columns="world")).all().all()
    for w in WORLDS:
        s = data.query("world == @w")
        assert sorted(s.r) == list(range(R))
        for a, b in [("hard", "cv"), ("post", "post_global"), ("post", "end_post"),
                     ("post", "cat"), ("group_energy", "cv"), ("group_loss", "cv"),
                     ("group_energy", "post"), ("group_loss", "post"),
                     ("post", "constant"), ("cat", "constant"), ("hard", "constant"),
                     ("post", "bag"), ("direct_soft", "direct_global")]:
            d = s[a]-s[b]
            width = student.ppf(.975, R-1)*d.std(ddof=1)/np.sqrt(R)
            lines.append(dict(world=w, left=a, right=b, mean_a=s[a].mean(), mean_b=s[b].mean(),
                              delta=d.mean(), low=d.mean()-width, high=d.mean()+width,
                              delta_raw=(d*s.var_y).mean(), wins=(d < -1e-12).sum(),
                              loss5=(s.j_loss == 5).sum(), energy5=(s.j_energy == 5).sum()))
    return pd.DataFrame(lines)


if __name__ == "__main__":
    parser = lp.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", default=3, type=int)
    args = parser.parse_args()
    file = HERE/"stress_runs.csv"
    dest = HERE/"stress_effects.csv"
    if args.refit:
        tasks = [(w, r) for r in range(R) for w in WORLDS]
        with lp.ProcessPoolExecutor(args.jobs) as pool:
            rows = []
            for j, row in enumerate(pool.map(one, tasks), 1):
                rows.append(row)
                if j % 48 == 0:
                    print(j, "of", len(tasks), flush=True)
        pd.DataFrame(rows).to_csv(file, index=False, lineterminator="\n")
    s = summarize(pd.read_csv(file, keep_default_na=False))
    if args.refit:
        s.to_csv(dest, index=False, lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(s, pd.read_csv(dest, keep_default_na=False), atol=1e-12, rtol=0)
    print(s.round(6).to_string(index=False))
