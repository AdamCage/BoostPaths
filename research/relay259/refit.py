"""Reproduce the 259 library trajectories in a separate training/validation cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256

from research.relay259 import common as c


ARM = "libraries"
OUT = c.location(ARM, "refit.json")


def _paths(doc, trials):
    c.require(tuple(doc["modes"]) == c.LIBS, "Unexpected library roster")
    return {(*key, i): path for key in c.keys(doc)
            for i, path in enumerate(trials[key]["paths"])}


def _receipt(lock, paths):
    c.require(len(paths) == 23*3*3*6, "Incomplete library refit")
    digest = sha256()
    for key in sorted(paths):
        digest.update(c.encode(dict(key=list(key), path=paths[key])))
    return dict(plan=lock["plan"], lock=sha256(c.encode(lock)).hexdigest(),
                validation=lock["validation"], source=c.hash_file(__file__),
                paths=len(paths), trajectories=digest.hexdigest())


def receipt():
    """Reconstruct the expected receipt from the public lock and validation log only."""
    doc, trials, lock = c.locked(ARM)
    return _receipt(lock, _paths(doc, trials))


def run(workers):
    from research.relay259 import libraries

    doc, trials, lock = c.locked(ARM)
    c.require(c.encode(libraries.design()) == c.encode(doc), "Library design changed")
    expected = _paths(doc, trials)
    before = _receipt(lock, expected)
    root = libraries.folder() / "refit"
    root.mkdir(exist_ok=True, parents=True)
    c.require(root.resolve() != root.parent.resolve(), "Refit needs a separate cache")
    order = sorted(expected, key=lambda k: trials[k[:3]]["clocks"][0][k[3]], reverse=True)
    checked = {}
    with ProcessPoolExecutor(workers, initializer=libraries.warm) as pool:
        jobs = {pool.submit(libraries.train, root, (t, j, m, i), doc["meta"][t][j],
                            doc["grid"][t][j][m][i]): (t, j, m, i) for t, j, m, i in order}
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                row = job.result()
            except Exception as exc:
                raise RuntimeError(f"Failed library refit {key}") from exc
            c.require(row["key"] == list(key) and c.encode(row["path"]) == c.encode(expected[key]),
                      f"Library refit trajectory mismatch {key}")
            checked[key] = row["path"]
            print("refit", len(checked), *key, flush=True)
    actual = _receipt(lock, checked)
    c.require(actual == before == receipt(), "Changed refit inputs or trajectories")
    c.save(OUT, c.encode(actual))
    print("Verified", actual["paths"], "library refits", c.hash_file(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    run(parser.parse_args().workers)
