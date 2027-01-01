"""Launch the frozen native jobs twice in parallel, ordering only work assignment by CPU cost."""
from concurrent.futures import ProcessPoolExecutor, as_completed

from research.energy255 import native as n


def main():
    doc = n.protocol()
    trials = n.l.read(n.TRIALS)
    n.require(n.encode(doc) == n.PLAN.read_bytes(), "Native protocol changed")
    n.require(n.encode(n.decisions(doc, trials)) == n.LOCK.read_bytes(), "Invalid decision lock")
    token = n.hash_file(n.LOCK)
    print("Native decisions", token, flush=True)
    order = sorted(n.keys(doc), key=lambda k: -sum(trials[k]["clock"][0]["train"]))
    print("Dispatch", order, flush=True)
    jobs = {}
    records = {"score": {}, "replay": {}}
    with ProcessPoolExecutor(11) as score, ProcessPoolExecutor(11) as replay:
        for phase, pool in (("score", score), ("replay", replay)):
            for k in order:
                t, j, m = k
                f = pool.submit(n._job, k, doc["meta"][t][j], doc["cats"][t],
                                doc["grid"][t][j][m], trials[k])
                jobs[f] = phase, k
        for f in as_completed(jobs):
            phase, k = jobs[f]
            r = f.result()
            n.validate_fit(r, trials[k])
            records[phase][k] = n.encode(r)
            if phase == "score":
                folder = n.CACHE / token
                folder.mkdir(parents=True, exist_ok=True)
                n.save(folder / f"{k[0]}-{k[1]}.json", records[phase][k])
            print(phase, len(records[phase]), *k, flush=True)
    n.require(n.hash_file(n.LOCK) == token and n.encode(n.protocol()) == n.PLAN.read_bytes(),
              "Native protocol or lock changed")
    blobs = {k: b"".join(v[key] for key in n.keys(doc)) for k, v in records.items()}
    n.save(n.FITS, blobs["score"])
    receipt = n.verify()
    n.require(blobs["replay"] == n.FITS.read_bytes(), "Native replay mismatch")
    n.save(n.REPLAY, n.encode(receipt))
    print(n.verify())


if __name__ == "__main__":
    main()
