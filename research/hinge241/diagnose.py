"""Audit moved thresholds on fixed 128-step prefixes before group projection.

The score panel never reads this module. Only the optional extraction stage
imports the training dependencies. The release includes sufficient moments
for checking the two-field variance calculation and the summary from scratch.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from io import StringIO
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/241"
EPS = 1.e-12
ARMS = ("free", "hinge")
N = 128


def require(ok, message):
    if not ok:
        raise ValueError(message)


def groups():
    return json.loads((OUT/"protocol.json").read_bytes())["cohorts"]["cap"]


def moved(tree, sizes):
    """Recover (bit index, X, Y, cut, lower, upper) from the stored routes."""
    import numpy as np
    axes, changes = [], []
    offset, width = 0, 1
    for radix in tree.fanout:
        typ, j, k = map(int, tree.nodes[offset, :3])
        if radix == 4:
            if typ == 1:
                axes.extend((j, j))
            else:
                require(typ == 2, "expected a binary grid")
                row = tree.routes[offset]
                cx = tree.coords[j, :sizes[j]]//4
                cy = tree.coords[k, :sizes[k]]//4
                a = int(np.sum(row[4*cx+cy[0]] < 2))-1
                u = int(np.sum(row[4*cx[0]+cy] % 2 == 0))-1
                v = int(np.sum(row[4*cx[-1]+cy] % 2 == 0))-1
                if u != v:
                    changes.append((len(axes), j, k, a, u, v))
                axes.extend((j, k))
        else:
            require(radix == 2 and typ == 1, "expected a binary axis")
            if len(axes)%2:
                # The last pair can expand to two binary levels.
                prev = offset-width//2
                x = axes[-1]
                a = int(np.sum(tree.routes[prev, :sizes[x]] == 0))-1
                u, v = (int(np.sum(r[:sizes[j]] == 0))-1 for r in tree.routes[offset:offset+2])
                if u != v:
                    changes.append((len(axes)-1, x, j, a, u, v))
            axes.append(j)
        offset += width
        width *= int(radix)
    require(width == len(tree.values) == 1 << len(axes), "tree depth")
    return axes, changes


def summarize_tree(tree, grid, sizes, step):
    """Integrate the other bits over their joint empirical distribution."""
    import numpy as np
    axes, changes = moved(tree, sizes)
    summaries = []
    ids = None
    for pos, x, y, a, u, v in changes:
        if axes.count(x) != 1 or axes.count(y) != 1:
            continue
        if ids is None:
            ids = tree.indices(grid)
        bit = 1 << (len(axes)-pos-2)
        high = grid[x] > a
        second = grid[y] > np.where(high, v, u)
        require(np.array_equal(ids//bit%4, 2*high + second), "independent address decode")
        n = len(ids)
        counts = np.bincount(ids & ~(3*bit), minlength=len(tree.values))
        z = np.flatnonzero(counts)
        prob = counts[z]/n
        lo = tree.values[z+bit]-tree.values[z]
        hi = tree.values[z+3*bit]-tree.values[z+2*bit]
        summaries.append(dict(step=step, pos=pos, high=int(high.sum()),
                              p0=int((grid[y]>u).sum()), p1=int((grid[y]>v).sum()),
                              m00=float(prob@(lo*lo)), m01=float(prob@(lo*hi)),
                              m11=float(prob@(hi*hi))))
    return len(changes), summaries


def extract(job):
    from research.cube240.run import inputs
    from boostpaths.hinge_paths.model import _train
    from boostpaths.scale_paths.trajectory import prepare
    x, y = inputs(job)[2][:2]
    enc = prepare(x,96)
    result = []
    for mode in ARMS:
        (_, _, sizes, trees), _, _, tr = _train(enc, y, job[1]+1, N, mode)
        items, count = [], 0
        for step, tree in enumerate(trees):
            num, rows = summarize_tree(tree, enc[0], sizes, step)
            count += num
            items.extend(rows)
        require(tr["moved"] == count, "extracted and training movements disagree")
        result.append(dict(task=job[0], seed=job[1], model=mode, n=len(y),
                           blocks=tr["pairs"], moved=count, items=items))
    return result


def energies(item, n):
    """Return T, lower bound on J, J, upper bound on J."""
    a, b, c = item["m00"], item["m11"], item["m01"]
    require(all(isfinite(z) for z in (a,b,c)) and min(a,b) >= 0. and
            max(a,b) <= .64+EPS and c*c <= a*b+EPS, "jump moments")
    w, p, q = (item[k]/n for k in ("high","p0","p1"))
    require(0. < w < 1. and 0. < min(p,q) <= max(p,q) < 1., "one-sided cut")
    u, v = p*(1.-p), q*(1.-q)
    joint = min(p,q)*(1.-max(p,q))
    # This form avoids cancellation for nearly common thresholds.
    decorrelation = abs(q-p)/(max(p,q)*(1.-min(p,q)))
    disc = max(0., 1.-4*w*(1.-w)*decorrelation)
    hi = .5*(1.+sqrt(disc))
    lo = w*(1.-w)*decorrelation/hi
    t = (1.-w)*a*u+w*b*v
    j = w*(1.-w)*(a*u+b*v-2.*c*joint)
    require(lo*t-EPS <= j <= hi*t+EPS, "two-field interaction bound")
    return (t, lo*t, max(0.,j), hi*t)


def aggregate(rows):
    tasks = groups()
    old = list(map(json.loads, (ROOT/"results/240/runs.jsonl").read_bytes().splitlines()))
    expected = [(r["task"],r["seed"],m,r["records"]["axis"].get(
                 "retained",r["records"]["axis"]["n_train"])) for r in old
                if r["task"] in tasks+["jannis"] for m in ARMS]
    require(len(rows) == len(expected) == 48, "diagnostic jobs")
    stats = {}
    for r, key in zip(rows, expected, strict=True):
        t, s, m, n = key
        require(r.keys() == {"task","seed","model","n","blocks","moved","items"} and
                (r["task"],r["seed"],r["model"],r["n"]) == key, "input identity")
        require(0 <= len(r["items"]) <= r["moved"] <= r["blocks"] <= 3*N,
                "admissible pair counts")
        where = [(d["step"],d["pos"]) for d in r["items"]]
        require(where == sorted(set(where)) and all(0 <= i < N and pos in (0,2,4)
                                                   for i,pos in where), "pair locations")
        for d in r["items"]:
            require(d.keys() == {"step","pos","high","p0","p1","m00","m01","m11"} and
                    all(type(d[k]) is int for k in ("step","pos","high","p0","p1")),
                    "domain counts")
        quantities = [energies(item, n) for item in r["items"]]
        stats.setdefault((t,m), []).append((r["blocks"], r["moved"], len(quantities),
                                             *[fsum(e[k] for e in quantities) for k in range(4)]))
    out = StringIO()
    wr = csv.writer(out, lineterminator="\n")
    wr.writerow("panel model trees pairs moved eligible total lower joint upper".split())
    for name in [*tasks,"jannis","cap"]:
        for m in ARMS:
            records = [a for t in (tasks if name == "cap" else [name]) for a in stats[t,m]]
            sums = [sum(col) if k < 3 else format(fsum(col), ".14g")
                    for k,col in enumerate(zip(*records, strict=True))]
            wr.writerow([name,m,len(records)*N,*sums])
    return out.getvalue().encode()


def verify():
    rows = [json.loads(row) for row in (OUT/"moments.jsonl").read_bytes().splitlines()]
    result = aggregate(rows)
    require(result == (OUT/"interaction.csv").read_bytes(), "interaction summary")
    print("Conditional thresholds:", len(rows)*N, "tables,",
          sum(len(r["items"]) for r in rows), "eligible pairs, bounds verified.")


def main():
    parser = ArgumentParser()
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--build", action="store_true")
    args.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    cfg = parser.parse_args()
    if cfg.build or cfg.replay:
        from research.cube240.run import jobs
        tasks = groups()+["jannis"]
        with ProcessPoolExecutor(cfg.workers) as pool:
            selected = [job for job in jobs() if job[0] in tasks]
            rows = [v for part in pool.map(extract, selected) for v in part]
        blob = "".join(json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
                       for r in rows).encode()
        summary = aggregate(rows)
        for name, result in [("moments.jsonl",blob),("interaction.csv",summary)]:
            if cfg.build:
                with (OUT/name).open("xb") as f:
                    f.write(result)
            else:
                require((OUT/name).read_bytes() == result, name)
    verify()


if __name__=="__main__":
    main()
