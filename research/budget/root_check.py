"""Post-hoc first-root diagnostic. Known training probabilities enter evaluation only."""
from run import all_jobs, unpack
from panel import HERE
import numpy as np
import pandas as pd
import sim_data
from boostpaths.search import SearchBoost
from boostpaths.search_kernel import budget
from boostpaths.symmetric import prepare, proposals, Profile


K = np.arange(2, 17)
M = 1 << 30
N_ORDERS = 4096
TOL = 1.e-12


def mass(n):
    """Law of floor(U*n/2^30) for discrete uniform U."""
    m = np.diff((np.arange(n+1, dtype=np.int64)*M+n-1)//n)/M
    assert m.sum() == 1 and np.all(m > 0)
    return m


def dictionary(prepared, g, u):
    xt, sizes, cuts = prepared
    active = np.flatnonzero(sizes)
    weights = mass(len(active))
    count, obs, sig, weight = [], [], [], []
    for j,w in zip(active,weights):
        order = np.argsort(xt[j])
        m = sizes[j]
        left = np.searchsorted(xt[j,order],cuts[j,:m],side="right")
        assert np.all((left>0)&(left<len(g)))
        count.append(left)
        weight.append(w*mass(m))
        obs.append(g[order].cumsum()[left-1])
        sig.append(u[order].cumsum()[left-1])
    n = np.concatenate(count)

    def score(parts,v):
        l = np.concatenate(parts)
        return l**2/(n+2)+(v.sum()-l)**2/(len(g)-n+2)

    weights = np.concatenate(weight)
    assert abs(weights.sum()-1)<1e-13
    return score(obs,g),np.sqrt(score(sig,u)),weights


def exact_curve(score, signal, weights):
    """Expected regret over iid ordered proposals. Check ties form isolated groups."""
    i = np.argsort(score)
    vals = score[i]
    starts = np.r_[0,np.flatnonzero(np.diff(vals)>TOL)+1]
    ends = np.r_[starts[1:],len(i)]-1
    assert np.max(vals[ends]-vals[starts])<=TOL
    w = np.add.reduceat(weights[i],starts)
    regret = np.add.reduceat(weights[i]*(signal.max()-signal[i]),starts)/w
    cdf = np.cumsum(w)
    assert abs(cdf[-1]-1)<2e-12
    cdf[-1]=1.
    prob = np.diff(np.r_[0.,cdf][:,None]**K,axis=0)
    assert prob.min()>=0 and np.allclose(prob.sum(axis=0),1.)
    return regret@prob


def simulate(prepared, score, signal, seed, p):
    sample = proposals(prepared,Profile(1,16,1.,N_ORDERS),[seed,319726,p])[:,0]
    sizes = prepared[1]
    j = sample[:,:,0]
    pos = (sample[:,:,1]*sizes[j])//M
    offset = np.r_[0,sizes.cumsum()[:-1]]
    ids = offset[j]+pos
    winner = ids[:,0].copy()
    regret = []
    for t in range(1,16):
        new = ids[:,t]
        better = score[new]>score[winner]+TOL
        winner[better] = new[better]
        regret.append(signal.max()-signal[winner])
    return np.array(regret)


def one(job):
    info,x,y,_,_,folds,_ = unpack(job)
    world,r,p,seed = (info[key] for key in ("task","repeat","p","seed"))
    key = dict(task=world,repeat=r,p=p,seed=seed,n_positive=int(y.sum()),
               fallback=int(not folds))
    n = len(y)
    p0 = (y.sum()+.5)/(n+1)
    g = p0-y
    prepared = prepare(x)
    active = np.count_nonzero(prepared[1])
    assert active>0  # all simulated matrices have varying columns
    ka = budget(np.sum(g*g),1,active,n,.25)
    q0,amp = 1/(1+np.sqrt(active)),.25*np.linalg.norm(g)
    penalty = .5*np.sqrt(2+2*np.sqrt(2*np.log(K))+2*np.log(K))
    costs = amp*(1-q0)**K+penalty
    assert K[costs.argmin()]==ka
    if folds:
        # Compare actual first-round budgets in the three full-data paths.
        _,attempts=SearchBoost(rounds=1)._run(x,y,seed+24576)
        assert np.all(attempts[:,0,0]==ka)
    u = p0-sim_data._law(world,x)[0]
    observed,a,w = dictionary(prepared,g,u)
    span = np.ptp(a)
    flat = span<1.e-12
    if flat:
        a = np.full_like(a,a.max())
        span=0.
    eps = .1*span
    q = w[a>=a.max()-eps].sum() if not flat else 1.
    true_amp = span-eps
    exact = exact_curve(observed,a,w)
    # Evaluation-only comparison: would exact q and A make the bound tight?
    k_bound = K[np.argmin(true_amp*(1-q)**K+penalty)]
    mc = simulate(prepared,observed,a,seed,p)
    avg = mc.mean(axis=1)
    se = mc.std(axis=1,ddof=1)/np.sqrt(N_ORDERS)
    assert np.all(abs(avg-exact)<7*se+1.e-10)
    best = exact.min()
    opt = K[exact<=best+1.e-12]
    summary = dict(**key,p0=p0,flat=int(flat),pairs=len(a),a_min=a.min(),a_max=a.max(),
                   epsilon=eps,q=q,q_proxy=q0,A=true_amp,A_proxy=amp,k=ka,
                   k_opt=int(opt[0]) if not flat else None,
                   distance=np.abs(opt-ka).min() if not flat else None,
                   matches=int(ka in opt) if not flat else None,
                   regret=exact[ka-2],regret3=exact[1],regret16=exact[-1],
                   optimum=best,excess=exact[ka-2]-best,k_bound=k_bound,
                   regret_bound=exact[k_bound-2],
                   relative=(exact[ka-2]-best)/span if not flat else None)
    curves = [dict(**key,k=k,exact=exact[i],mc=avg[i],mc_se=se[i])
              for i,k in enumerate(K)]
    return summary,curves


def run():
    rows,curves=[],[]
    for job in all_jobs("sim"):
        row,block=one(job)
        rows.append(row)
        curves.extend(block)
    data=pd.DataFrame(rows)
    curve=pd.DataFrame(curves)
    assert len(data)==512 and len(curve)==512*15
    check=pd.read_csv(HERE/"sim_runs.csv",keep_default_na=False)
    key=["task","repeat","p","seed","n_positive","fallback"]
    assert len(data.merge(check[check.model=="A"][key],on=key,validate="1:1"))==512
    summary=[]
    for (world,p),f in data.groupby(["task","p"]):
        valid=f[(f.fallback==0)&(f.flat==0)]
        summary.append(dict(task=world,p=p,rows=len(f),usable=len(valid),
                            **valid[["q","q_proxy","A","A_proxy","k","k_opt","matches",
                                     "distance","regret","regret3","regret16","optimum",
                                     "excess","relative","k_bound","regret_bound"]].mean().to_dict()))
    for name,frame in [("rows",data),("curve",curve),("summary",pd.DataFrame(summary))]:
        frame.to_csv(HERE/("root_"+name+".csv"),index=False,lineterminator="\n")
    print(pd.DataFrame(summary).round(5).to_string(index=False))
    print("Maximum MC discrepancy",abs(curve.mc-curve.exact).max())
    print("Flat, fallback",data.flat.sum(),data.fallback.sum())


if __name__=="__main__":
    run()
