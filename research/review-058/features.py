"""Post hoc early-feature audit on the same histories as replicate.py and fast_control.py."""
from concurrent.futures import ProcessPoolExecutor
from math import erf, exp, pi, prod, sqrt
from types import SimpleNamespace
import numpy as np
import pandas as pd
from phases import fit, truth, loss
from replicate import R, OUT, TEST_X

TARGET = np.array([[1., 0., -1.], [0., 1., -1.]])


def cdf(x):
    return .5 * (1. + erf(x / sqrt(2.)))


def phi(x):
    return exp(-.5*x*x) / sqrt(2.*pi)


def signed_mass(lo, hi):
    return abs(cdf(hi) - .5) - abs(cdf(lo) - .5)


def audit_tree(tree, world):
    """E[basis_j(X) * vector_tree(X)] for independent N(0,1) under real thresholds."""
    additive = world == "additive"
    features = ({0}, {1}) if additive else ({0, 2}, {1, 3})
    signal = set.union(*features)
    seen = np.zeros(2, dtype=bool)
    coef = np.zeros((2, 3))
    total = 0.

    def walk(k, box):
        nonlocal total
        if tree.children_left[k] < 0:
            masses = {a: cdf(h)-cdf(l) for a, (l,h) in box.items()}
            total += prod(masses.values())
            for j, group in enumerate(features):
                if not group.issubset(box):
                    continue
                seen[j] = True
                weight = prod(v for a,v in masses.items() if a not in group)
                for a in sorted(group):
                    l, h = box[a]
                    weight *= (phi(l)-phi(h)) if additive else signed_mass(l,h)
                coef[j] += weight*tree.value[k].ravel()
            return
        a, cut = tree.feature[k], tree.threshold[k]
        lo, hi = box.get(a, (-np.inf, np.inf))
        assert lo < cut < hi
        walk(tree.children_left[k], {**box, a:(lo,cut)})
        walk(tree.children_right[k], {**box, a:(cut,hi)})

    walk(0, {})
    assert abs(total-1) < 1e-12
    splits = [a for a in tree.feature if a >= 0]
    return seen, coef, sum(a not in signal for a in splits), len(splits)


def check():
    # Analytic sanity checks. No fitting or dependency on the observed performance.
    t = SimpleNamespace(children_left=[1,3,5,-1,-1,-1,-1], children_right=[2,4,6,-1,-1,-1,-1],
                        feature=[0,2,2,-2,-2,-2,-2], threshold=[0.]*7,
                        value=np.outer([0,0,0,1,-1,-1,1], TARGET[0]))
    seen, a, bad, n = audit_tree(t, "interaction")
    np.testing.assert_array_equal(seen, [True, False])
    np.testing.assert_allclose(a, [TARGET[0], np.zeros(3)])
    assert bad == 0 and n == 3
    t.value = np.outer([0,0,0,-1,-1,1,1], TARGET[0])
    np.testing.assert_allclose(audit_tree(t,"interaction")[1], np.zeros_like(a))
    np.testing.assert_allclose(audit_tree(t,"additive")[1], sqrt(2/pi)*a)


def run(job):
    world, mode = job
    p = truth(TEST_X, world)
    rows, z = [], []
    for r in range(R):
        rng = np.random.default_rng([732172, r])
        x = rng.normal(size=(128,8))
        y = (rng.random((128,1)) > truth(x,world).cumsum(axis=1)).sum(axis=1)
        seen = np.full(2, 34)
        a = np.zeros_like(TARGET)
        good = bad = total = 0
        cosine = []
        def hook(t, tree, v, prev):
            nonlocal good, bad, total
            use, coef, off, count = audit_tree(tree, world)
            a[:] += coef
            seen[use] = np.minimum(seen[use],t)
            good += int(use.any())
            bad += off
            total += count
            if t > 1:
                norm = np.linalg.norm(v,axis=1)*np.linalg.norm(prev,axis=1)
                ok = norm > 1.e-12
                cosine.extend(((v*prev).sum(axis=1)[ok]/norm[ok]).tolist())

        out, geom = fit(x,np.eye(3)[y],TEST_X,p,mode,r+1000,audit=hook)
        z.append(out[3])
        rows.append(dict(world=world, mode=mode, r=r, first=seen.min(), both=seen.max(),
                         hit=int(seen.min()<=33), complete=int(seen.max()<=33), count=good,
                         noise=bad/total, H=geom[0,0], S=geom[0,3], step=geom[0,6],
                         turn=1-np.mean(cosine), comparisons=len(cosine),
                         coverage=(a*TARGET).sum()/4, err=((a-TARGET)**2).sum()/4,
                         **{f"c{j}{k}":a[j,k] for j in range(2) for k in range(3)}))
    df = pd.DataFrame(rows)
    df["risk33"] = loss(np.stack(z),p)
    df["bias33"] = loss(np.mean(z,axis=0),p)+(p*np.log(p)).sum(1).mean()
    return df


def main():
    check()
    jobs = [(w,m) for w in ("additive","interaction") for m in ("late_mix","fast_mix","push_mix")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        frame = pd.concat(pool.map(run,jobs),ignore_index=True)
    ref = pd.read_csv(OUT/"fast_control.csv")
    keys = ["first","both","hit","complete","count","noise","H","S","step","turn",
            "coverage","err","risk33","bias33"]
    rows = []
    for world, df in frame.groupby("world"):
        by = {m: g.set_index("r")[keys] for m,g in df.groupby("mode")}
        print(world, df.groupby("mode")[keys].mean().T)
        for a,b in (("push_mix","fast_mix"),("fast_mix","late_mix")):
            d = by[a]-by[b]
            check_row = ref[(ref.world==world)&(ref.a==a)&(ref.b==b)&(ref.measure=="bias33")]
            np.testing.assert_allclose(d.bias33.mean(),check_row.delta.item(),atol=1.e-12,rtol=0.)
            for key in keys:
                se = check_row.se.item() if key=="bias33" else d[key].sem()
                rows.append(dict(world=world,a=a,b=b,measure=key,delta=d[key].mean(),se=se))
    contrasts = pd.DataFrame(rows)
    print(contrasts[contrasts.a=="push_mix"].to_string(index=False))
    frame.to_csv(OUT/"features.csv",index=False,lineterminator="\n")
    contrasts.to_csv(OUT/"feature_contrasts.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    main()
