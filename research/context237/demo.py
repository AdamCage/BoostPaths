"""An inspectable single update on the full cube, separate from the benchmark."""
from itertools import product
import json
from pathlib import Path
import sys


OUT = Path(__file__).resolve().parents[2]/"results/237/example.json"


def example():
    import numpy as np
    from boostpaths.context_paths.model import _train
    from boostpaths.partition_table import _encode
    from boostpaths.scale_paths.trajectory import prepare

    points = np.array(list(product((-1., 1.), repeat=8)))
    x = np.tile(points, (16, 1))
    switch = x[:,0]*x[:,1]
    margin = 1.35*switch + np.where(switch>0, x[:,2:5]@[.9,.7,.5], x[:,5:8]@[.9,.7,.5])
    y = (np.arange(len(x))//256+.5)/16 < 1./(1.+np.exp(-margin))
    (base, cuts, _, tables), _, trace = _train(prepare(x, 96), y, 0, 1, "joint")
    if len(tables)!=2 or not trace["pair"] or not trace["wide"] or base!=0.:
        raise ValueError("Unexpected update")
    grid = _encode(points, cuts)
    a, b = tables
    if tuple(a.nodes[0,:3])!=(2,0,1) or not np.array_equal(a.routes[0], b.routes[0]):
        raise ValueError("Unexpected gate")
    route = a.routes[0,4*(a.coords[0,grid[0]]//4)+a.coords[1,grid[1]]//4]
    if not np.array_equal(route, points[:,0]==points[:,1]):
        raise ValueError("Unexpected binary map")
    phi = np.zeros_like(points)
    score = np.zeros(len(points))
    for side, tree in enumerate(tables):
        val = tree.values[tree.indices(grid)]
        if np.any(val[route!=side]):
            raise ValueError("Inactive side")
        score += val
        tree.contribute(phi, grid, grid[:,0], np.arange(8))
    return dict(fields=[t.fields.tolist() for t in tables], step=score.tolist(), phi=phi.tolist())


def encode():
    return (json.dumps(example(), sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


if __name__=="__main__":
    if sys.argv[1:] == ["--write"]:
        with OUT.open("xb") as file:
            file.write(encode())
    elif sys.argv[1:] or OUT.read_bytes()!=encode():
        raise ValueError("Changed illustration")
    print("All 256 step values and 2048 attributions reproduced.")
