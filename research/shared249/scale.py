"""Two synthetic laws at one million training observations. No data downloads."""
from research.shared249 import ledger as l
from research.shared249.ledger import require

FILE = l.OUT/"scale.jsonl"
LAWS = ("smooth","parity")
METHODS = (*l.CORE,"selective","scout")
N = 1_000_000
CAP = 64


def sample(law,n=N):
    import numpy as np
    require(law in LAWS,"Unknown synthetic law")
    rng = np.random.default_rng([l.SEED,197])
    x = rng.uniform(-1.,1.,(n+2*(n//10),16))
    if law=="smooth":
        f = 2.*x[:,0]+1.5*x[:,1]-.8*x[:,2]+1.1*np.sin(3.*x[:,3])+x[:,4]**2-.35
    else:
        f = np.where((x[:,11]>0.)^(x[:,14]>0.),1.,-1.)*(2.+.9*np.sign(x[:,6]))
    y = (rng.random(len(x))<1./(1.+np.exp(-f))).astype(np.int64)
    return [(x[i:j],y[i:j]) for i,j in ((0,n),(n,n+n//10),(n+n//10,len(x)))]


def job(k):
    from research.shared249 import search,data
    from research.guarded247 import audit
    from time import process_time_ns
    law,method = k
    train,valid,test = sample(law)
    hp = search.parameters(method,N,CAP)[0]
    row,clf,native,_,elapsed = search.path(method,hp,train,valid,CAP)
    start = process_time_ns()
    f = clf.decision_function(test[0])
    pred = process_time_ns()-start
    base,phi,design,err,times,_ = audit.games(law,method,train[0],test[0],list(range(16)),[clf],[native])
    display = audit.explanation(law,base[:,0],phi[:,:,:,0],f,design,err[0])
    root = None
    if method not in l.LIBS:
        root = clf.rules_[0,0].tolist()
    return dict(key=list(k),valid=row,score=audit.score(test[1],f),display=display,root=root,
                hashes=[data.digest(x,y) for x,y in (train,valid,test)],
                clock=[dict(train=[elapsed],predict=pred,explain=times[0])])


def keys():
    return [(t,m) for t in LAWS for m in METHODS]


def verify():
    from research.guarded247.records import check_game
    rows = l.read(FILE)
    require(list(rows)==keys(),"Synthetic panels")
    by_law = {}
    for (t,m),z in rows.items():
        p = z["valid"]
        curve = p["curve"]
        i = curve.index(min(curve))
        require(1<=len(curve)<=CAP and len(curve)==min(CAP,i+51) and
                p["rounds"]==i+1 and p["best"]==curve[i] and p["hash"]==l.path_hash(curve)
                and abs(p["best"]-p["checked"])<2.e-5 and l.digest(p["digest"]),"Synthetic prefix")
        check_game(m,z["display"],16)
        info = (z["hashes"],z["display"]["design"])
        require(by_law.setdefault(t,info)==info and len(info[0])==3 and
                all(l.digest(x) for x in info[0]),"Synthetic design")
        v = z["score"]
        require(l.digest(v["digest"]) and l.finite(v["loss"]) and v["loss"]>=0.
                and 0.<=v["auc"]<=1. and 0.<=v["brier"]<=1.,"Synthetic metric")
        a, = z["clock"]
        require(all(l.integer(t,0,10**16) for t in (a["predict"],a["explain"],*a["train"])),
                "Synthetic clock")
    return rows


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor,as_completed
    from research.shared249 import search,records
    a = search.options()
    if a.build or a.replay:
        search.check()
        records.verify_lock()
        saved = verify() if a.replay else None
        if not a.replay and FILE.exists():
            raise FileExistsError(FILE)
        search.init()
        with ProcessPoolExecutor(max_workers=a.workers,initializer=search.init) as pool:
            jobs = {pool.submit(job,k):k for k in keys()}
            rows = {}
            for f in as_completed(jobs):
                k = jobs[f]
                rows[k] = f.result()
                if saved is not None:
                    search.same(rows[k],saved[k])
                print("Verified",*k,flush=True)
        if not a.replay:
            l.save(FILE,b"".join(l.encode(rows[k]) for k in keys()))
    print("Synthetic records",len(verify()))
