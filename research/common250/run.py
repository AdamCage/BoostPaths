"""The registered external measurement and its independent rebuild."""
from research.common250 import ledger as l,search,records,audit


def calculate(workers,replay):
    search.check()
    doc,rows = records.verify_lock()
    token = l.hash_file(l.LOCK)
    saved = records.verify()[2] if replay else None
    if not replay and l.FITS.exists():
        raise FileExistsError("Use --replay")
    def args(k):
        t,j,m = k
        return doc["grid"][t][j][m],doc["meta"][t][j],rows[k]
    result = search.execute(search.order(doc,True),audit.evaluate,args,
                            lambda r:records.validate(r,doc,rows),l.CACHE/token/l.hash_file(search.native.DLL),workers,saved)
    records.verify_lock()
    l.require(token==l.hash_file(l.LOCK),"Lock changed")
    if not replay:
        l.save(l.FITS,b"".join(l.encode(result[k]) for k in l.keys(doc)))
    print("Replicated" if replay else "Stored",len(records.verify()[2]),l.FITS)


if __name__=="__main__":
    a = search.options()
    if a.freeze:
        search.check()
        if l.LOCK.exists():
            raise FileExistsError(l.LOCK)
        receipt,_,_ = records.lock()
        l.save(l.LOCK,l.encode(receipt))
        records.verify_lock()
        print("Registered",len(receipt["jobs"]),l.hash_file(l.LOCK))
    elif a.build or a.replay:
        calculate(a.workers,a.replay)
    else:
        search.check()
        print("Checked",len(records.verify()[2]),l.FITS)
