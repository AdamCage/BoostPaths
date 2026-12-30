"""089. Separate threshold accuracy from group screening and accepted updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

# Set numerical thread limits before NumPy and Numba imports.
from research.hybrid071 import laws, run
from research.hybrid071.analyze import interval
from research.recovery084 import run as screen
from boostpaths.compact import CompactBoost
from boostpaths.compact_kernel import move_cuts
from boostpaths.contrast import _dictionary
from boostpaths.contrast_kernel import best_products, bin_columns
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.model_selection import train_test_split


ROOT = Path("results/089")
SOURCES = ["results/072/laws.csv", "results/077/laws.csv", "results/084/screen.csv"]
SCENARIOS = ("truth", "injected", "natural")
CONTROL = ("pulse", "trees", *laws.BASELINES)
KEY = ["width", "order", "shift", "repeat"]


def grid(x):
    bins, thresholds = bin_columns(x, 64)
    sizes = np.array(list(map(len, thresholds)), dtype=np.int64)
    initial = np.zeros(len(sizes), dtype=np.int64)
    medians = np.zeros(len(sizes))
    for j in np.flatnonzero(sizes):
        mass = np.bincount(bins[j], minlength=sizes[j]+1).cumsum()[:-1]
        initial[j] = np.argmin(abs(mass-len(x)/2))
        medians[j] = thresholds[j][initial[j]]
    return bins, thresholds, sizes, initial, medians


def product(x, cols, cuts):
    return np.prod(np.where(x[:, cols] > cuts, 1, -1), axis=1)


def agreement(truth, proposed):
    """Population equality probability of two sign products for independent N(0,1)."""
    mean = 1.
    for col in sorted(truth.keys() | proposed.keys()):
        if col in truth and col in proposed:
            mean *= 1 - 2*abs(ndtr(truth[col]) - ndtr(proposed[col]))
        else:
            mean *= 1 - 2*ndtr(truth.get(col, proposed.get(col)))
    return (1 + mean) / 2


def first(case):
    """Repeat the design of 084. No comparison labels or downstream tree choice."""
    width, repeat = case
    n, m = screen.N, screen.M
    rng = np.random.default_rng([84011, width, repeat])
    x = rng.normal(size=(n, width))
    cols = rng.permutation(width)
    flip = rng.random(n) < .1
    seed = int(rng.integers(2**30))
    rg, extra = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    a = rg.choice(n, n, replace=False)[:int(0.7*n)]
    active = np.arange(width)
    extra.permutation(active)
    candidates = _dictionary(extra, active, 4, screen.B)
    bins, thresholds, sizes, initial, medians = grid(x)
    signs = np.ascontiguousarray(np.where(x[a[:m]] > medians, 1, -1).T, dtype=np.int8)
    test = np.random.default_rng([89011, width, repeat]).normal(size=(laws.TEST, width))
    rows = []
    for k in (3, 4):
        groups = candidates[(candidates >= 0).sum(axis=1) == k]
        truth = np.sort(cols[:k])
        included = (groups[:, :k] == truth).all(axis=1).any()
        injected = groups.copy()
        if not included:
            injected[-1, :k] = truth
        for shift in (0., .65):
            cuts = shift * (-1.)**np.arange(k)
            actual = dict(zip(cols[:k], cuts))
            latent = product(x, cols[:k], cuts)
            target = product(test, cols[:k], cuts)
            y = np.logical_xor(latent > 0, flip).astype(float)
            p = (y.sum()+0.5)/(n+1)
            r = y[a]-p
            h = np.full(len(a), max(1e-6, p*(1-p)))

            def best(g):
                idx = best_products(signs, g, r[:m], h[:m], 6.)[k-2]
                if idx < 0:
                    raise ValueError("Missing candidate")
                return g[idx, :k]

            for mode, group in zip(SCENARIOS, (truth, best(injected), best(groups)), strict=True):
                indices, start, end = move_cuts(bins, sizes, a, group, initial[group], r, h, 6., 2)
                base = medians[group]
                tuned = np.array([thresholds[c][idx] for c, idx in zip(group, indices)])
                row = dict(width=width, order=k, shift=shift, repeat=repeat, seed=seed,
                           mode=mode, included=int(included), correct=int(np.array_equal(group, truth)),
                           truth=laws.encode([truth]), selected=laws.encode([group]),
                           start=start, end=end, moved=int(np.count_nonzero(tuned != base)))
                for name, value in (("median", base), ("refine", tuned)):
                    row[name] = np.mean(product(test, group, value) == target)
                    row["exact_" + name] = agreement(actual, dict(zip(group, value)))
                rows.append(row)
    return rows


def full(case):
    i, law = case
    x, y, test, p, truth = laws.generate(i, law)
    seed = 710810 + i
    tr, val = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    order = np.concatenate((tr, val))
    x, y = x[order], y[order]
    val = np.arange(len(tr), len(y))
    medians = grid(x)[-1]
    rows = []
    for method, params in (("median", {"refine": False}), ("refine", {})):
        model = CompactBoost(random_state=seed, **params)
        if model.refine != (method == "refine"):
            raise ValueError("Unexpected constructor default")
        model.fit(x, y, validation_indices=val)
        q = model.predict_proba(test)[:, 1]
        tree, path = model.estimators_
        products = [s.challenger for s in path.steps_ if s.challenger is not None
                    and s.challenger.kind.startswith("product")]
        changed = [c for c in products if not np.array_equal(c.weights, medians[c.columns])]
        # Exploratory diagnostics added after seeing aggregate results. No test-based selection.
        score = None
        matched = [c for c in products if tuple(sorted(c.columns)) in truth and c.slope != 0.]
        if matched and (law.startswith("xor") or law == "shifted3"):
            top = max(matched, key=lambda c: abs(c.slope))
            # The design assigns p=.9 to odd parity. For even orders, odd parity has sign -1.
            target = np.where(p > .5, 1, -1) * (1 if len(top.columns) % 2 else -1)
            score = np.mean(product(test, top.columns, top.weights) == target)
        qt, qh = tree.predict_proba(test)[:, 1], path.predict_proba(test)[:, 1]
        rows.append(dict(law=law, repeat=i, seed=seed, method=method, loss=laws.loss(p, q),
                         oracle=laws.loss(p, p), truth=laws.encode(sorted(truth)),
                         rounds1=model.rounds_[0], rounds2=model.rounds_[1],
                         weight2=model.weights_[1], probes=sum(s.searched for s in path.steps_),
                         products=len(products), changed=len(changed),
                         changed_true=sum(tuple(sorted(c.columns)) in truth for c in changed),
                         tree_loss=laws.loss(p, qt), hybrid_loss=laws.loss(p, qh),
                         tree_hash=run.digest(qt), top_agreement=score,
                         data_hash=run.digest(x, y, val, test, p), pred_hash=run.digest(q),
                         **laws.recovery(path, truth)))
    return rows


def screen_report(table):
    old = pd.read_csv(SOURCES[2]).set_index(KEY).sort_index()
    if len(table) != 3840 or set(table["mode"]) != set(SCENARIOS):
        raise ValueError("Missing design")
    for mode in SCENARIOS:
        part = table[table["mode"] == mode].set_index(KEY).sort_index()
        pd.testing.assert_index_equal(part.index, old.index)
        for key in ("seed", "included"):
            np.testing.assert_array_equal(part[key], old[key])
        np.testing.assert_array_equal(part.correct, 1 if mode == "truth" else old[mode])
        np.testing.assert_array_equal(part.correct, part.truth == part.selected)
    values = table[["median", "refine", "exact_median", "exact_refine"]].to_numpy()
    if (not ((0 <= values) & (values <= 1)).all() or (table.end < table.start).any()
            or ((table.moved > 0) != (table.end > table.start)).any()
            or (table.moved > table.order).any()):
        raise ValueError("Invalid accuracy or gain")
    df = table.assign(gain=table.end-table.start, delta=table.refine-table["median"],
                      exact_delta=table.exact_refine-table.exact_median)
    df["improved"] = df.delta > 0
    df["worse"] = df.delta < 0
    features = ["mode", "order", "shift", "correct"]
    cols = ["median", "refine", "delta", "exact_median", "exact_refine", "exact_delta",
            "gain", "moved", "improved", "worse"]

    def aggregate(by):
        groups = df.groupby(by)
        return groups[cols].mean().assign(cases=groups.size()).reset_index()

    return aggregate(features), aggregate(["width", *features])


def laws_report(table):
    key = ["law", "repeat"]
    prior = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"truth": str})
                       for f in SOURCES[:2]], ignore_index=True)
    cols = [*key, "method", "seed", "truth", "oracle", "loss"]
    df = pd.concat([prior.loc[prior.method.isin(CONTROL), cols], table[cols]], ignore_index=True)
    methods = ["median", "refine", *CONTROL]
    expected = {(law, i, m) for law in laws.LAWS for i in laws.REPEATS for m in methods}
    if len(df) != len(expected) or set(zip(df.law, df["repeat"], df.method)) != expected:
        raise ValueError("Unexpected law, seed or method")
    groups = df.groupby(key)
    if (not (df.seed == 710810+df["repeat"]).all() or (groups.truth.nunique() != 1).any()
            or (groups.oracle.max() - groups.oracle.min() > 1e-10).any()
            or (df.loss < df.oracle-1e-10).any() or not np.isfinite(df.loss).all()
            or (table.groupby(key)[["data_hash", "tree_hash", "rounds1"]].nunique() != 1).any().any()):
        raise ValueError("Invalid paired comparison")
    for r in table.itertuples():
        if (not 0 <= r.changed_true <= r.changed <= r.products <= r.probes <= r.rounds2 <= 768
                or r.products != r.product2+r.product3+r.product4
                or (r.method == "median" and r.changed != 0)):
            raise ValueError("Invalid product counts")
        if r.truth:
            truth = set(r.truth.split("|"))
            ranked = r.ranked.split("|")
            if (int(r.hits) != len(truth.intersection(ranked)) or
                    int(r.top_hits) != len(truth.intersection(ranked[:len(truth)]))):
                raise ValueError("Invalid recovery")
    results = []
    for law in laws.LAWS:
        scores = df[df.law == law].pivot(index="repeat", columns="method", values="loss")
        d = scores.refine - scores["median"]
        low, high = interval(d, .95)
        result = dict(law=law, **{m: scores[m].mean() for m in methods},
                      delta=d.mean(), low=low, high=high, wins=(d < -1e-12).sum(),
                      ties=(abs(d) <= 1e-12).sum(), losses=(d > 1e-12).sum())
        results.append(result)
    return pd.DataFrame(results)


def diagnostics(table):
    base = table.assign(accepted=table.changed > 0, accepted_true=table.changed_true > 0)
    for field in ("hits", "top_hits", "top_agreement"):
        base[field] = pd.to_numeric(base[field].replace("", np.nan))
    grouped = base.groupby(["law", "method"])
    fields = ["weight2", "loss", "tree_loss", "hybrid_loss", "hits", "top_hits", "top_agreement"]
    counts = ["products", "changed", "changed_true", "accepted", "accepted_true"]
    result = grouped[fields].mean().join(grouped[counts].sum())
    return result.assign(scored=grouped.top_agreement.count()).reset_index()


def encode(df):
    return df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()


def digest():
    files = ["research/threshold089/plan.md", "research/threshold089/run.py",
             "research/hybrid071/laws.py", "research/hybrid071/run.py", "research/hybrid071/analyze.py",
             "research/recovery084/run.py", "env/regularization/uv.lock", *SOURCES]
    files += [f"src/boostpaths/{m}.py" for m in (
        "compact", "compact_kernel", "pulse", "pulse_kernel", "shapley", "pathcontrast",
        "contrast", "contrast_kernel", "direction_kernel")]
    files += [f"results/089/{m}.csv" for m in (
        "screen", "laws", "effects", "groups", "widths", "diagnostics")]
    hashes = {}
    for name in files:
        blob = Path(name).read_bytes()
        if not name.endswith(".csv"):
            blob = blob.replace(b"\r\n", b"\n")
        hashes[name] = sha256(blob).hexdigest()
    return dict(sha256=hashes, defaults=CompactBoost().get_params())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    manifest = ROOT / "manifest.json"
    if args.build:
        ROOT.mkdir(exist_ok=True, parents=True)
        if manifest.exists():
            raise FileExistsError("Use --replay to verify the existing run")
    elif json.loads(manifest.read_bytes()) != digest():
        raise ValueError("Source or result changed")

    def save(name, table):
        path = ROOT / (name + ".csv")
        blob = encode(table)
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError(f"Mismatch for {name}")

    if args.build or args.replay:
        with ProcessPoolExecutor(args.workers) as pool:
            cases = [(i, law) for i in laws.REPEATS for law in laws.LAWS]
            save("laws", pd.DataFrame([row for part in pool.map(full, cases) for row in part]))
            print("Finished both fits for all laws", flush=True)
            cases = [(w, i) for w in screen.WIDTHS for i in range(64)]
            save("screen", pd.DataFrame([row for part in pool.map(first, cases) for row in part]))
    full_table = pd.read_csv(ROOT / "laws.csv", keep_default_na=False, dtype={"truth": str})
    effects = laws_report(full_table)
    groups, widths = screen_report(pd.read_csv(ROOT / "screen.csv"))
    save("effects", effects)
    save("groups", groups)
    save("widths", widths)
    save("diagnostics", diagnostics(full_table))
    if args.build:
        manifest.write_bytes((json.dumps(digest(), sort_keys=True, indent=2)+"\n").encode())
    print(effects.round(6).to_string(index=False))
    print(groups.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
