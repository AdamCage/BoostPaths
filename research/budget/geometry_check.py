"""Replay A at fixed states and ask which level decisions C alone would change.

Run from the repository root in env/regularization. No fitting of inner folds is
needed: calibration is not part of any gradient in the final training run.
"""
from panel import HERE, jobs, index_hash
from boostpaths.search import SearchBoost
from boostpaths.symmetric import prepare, proposals, Profile
from boostpaths.direction_kernel import njit
import numpy as np
import pandas as pd

EPS = 1.e-12


@njit
def replay(xt, sizes, gaps, y, init, draws, splits, cuts, values, attempts):
    members, rounds, depth = splits.shape
    n = len(y)
    z = np.full((members, n), init)
    probabilities = np.empty_like(z)
    dev = np.empty_like(z)
    ids = np.empty(n, np.int32)
    cells = np.empty((1 << depth, 5))
    score = np.empty(16)
    corrected = np.empty(16)
    penalty = np.empty(16)
    border = np.empty(16)
    # depth index, round, winner, changed, distinct alternative, tied,
    # raw gap to runner-up, winner penalty, absolute differential/gap, max adverse ratio
    data = np.zeros((members*rounds*depth,10))
    at = 0
    for t in range(rounds):
        for i in range(n):
            avg = 0.
            for m in range(3):
                probabilities[m,i] = 1./(1.+np.exp(-z[m,i]))
                avg += probabilities[m,i]/3.
            for m in range(3):
                dev[m,i] = probabilities[m,i]-avg
        for m in range(3):
            ids.fill(0)
            used = 1
            for d in range(depth):
                width = 1 << d
                k = attempts[m,t,d]
                assert k >= 2
                a, c = -1, -1
                next_used = used
                for j in range(k):
                    col = draws[m,t,d,j,0]
                    threshold = gaps[col,(sizes[col]*draws[m,t,d,j,1])//(1<<30)]
                    border[j] = threshold
                    cells[:width*2,:] = 0.
                    for i in range(n):
                        leaf = ids[i]+width*int(xt[col,i]>threshold)
                        cells[leaf,0] += 1.
                        cells[leaf,1] += probabilities[m,i]-y[i]
                        for b in range(3):
                            cells[leaf,2+b] += dev[b,i]
                    count = 0
                    s, sc, delta = 0., 0., 0.
                    for leaf in range(2*width):
                        if cells[leaf,0] == 0:
                            continue
                        count += 1
                        denom = cells[leaf,0]+2.
                        part = cells[leaf,1]**2/denom
                        sub = (cells[leaf,2]**2+cells[leaf,3]**2+cells[leaf,4]**2)/(3.*denom)
                        s += part
                        sc += part
                        sc -= sub
                        delta += sub
                    if count <= used:
                        score[j] = -np.inf
                        continue
                    score[j], corrected[j], penalty[j] = s, sc, delta
                    if a < 0 or s > score[a]+EPS:
                        a, next_used = j, count
                    if c < 0 or sc > corrected[c]+EPS:
                        c = j
                row = data[at]
                at += 1
                row[0], row[1] = d, t
                if a < 0:
                    assert splits[m,t,d] == -1 and c < 0
                    for rest in range(d+1,depth):
                        assert attempts[m,t,rest] == 0 and splits[m,t,rest] == -1
                    break
                col = draws[m,t,d,a,0]
                cut = border[a]
                assert splits[m,t,d] == col and cuts[m,t,d] == cut
                assert c >= 0
                row[2] = 1.
                row[3] = float(int(draws[m,t,d,c,0] != col or border[c] != cut))
                row[7] = penalty[a]
                alt = -1
                for j in range(k):
                    if score[j] == -np.inf or (draws[m,t,d,j,0] == col and border[j] == cut):
                        continue
                    if alt < 0 or score[j] > score[alt]:
                        alt = j
                    gap = score[a]-score[j]
                    if gap > EPS:
                        row[9] = max(row[9],(penalty[a]-penalty[j])/gap)
                if alt >= 0:
                    row[4] = 1.
                    gap = score[a]-score[alt]
                    row[5] = float(int(gap <= EPS))
                    if gap > EPS:
                        row[6] = gap
                        row[8] = abs(penalty[a]-penalty[alt])/gap
                        assert (row[9] >= 1.-1.e-6 or row[3]==0.)
                else:
                    assert row[3] == 0.
                if t == 0:
                    assert row[3] == 0. and row[7] < 1.e-25
                used = next_used
                for i in range(n):
                    ids[i] += width*int(xt[col,i]>cut)
            # Continue on A, even after a local counterfactual change.
            for i in range(n):
                z[m,i] += values[m,t,ids[i]]
    return data[:at], z


def collect():
    ref = pd.read_csv(HERE/"budget_runs.csv")
    ref = ref[ref.model=="A"].set_index(["task","repeat"])
    assert ref.index.is_unique and len(ref)==168
    records, blocks = [], []
    for _, task, rep, _, x, y, tr, te, folds, seed in jobs():
        row = ref.loc[(task,rep)]
        assert row.train_hash == index_hash(tr) and row.seed == seed
        assert bool(row.fallback) == (not folds)
        if not folds:
            for part in ("root","deeper"):
                records.append(dict(task=task,repeat=rep,part=part,fallback=1))
            continue
        xtrain = np.ascontiguousarray(x[tr],dtype=float)
        ytrain = np.ascontiguousarray(y[tr],dtype=float)
        full_seed = seed+24576
        model = SearchBoost(calibrate=False, seed=full_seed).fit(xtrain,ytrain)
        k = model.attempts_
        assert k.sum() == row.trials and np.count_nonzero(k) == row.reached
        assert model.depth_ == row.depth
        raw = model.raw_margin(x[te])
        loss = np.mean(np.logaddexp(0.,raw)-y[te]*raw)
        assert abs(loss-row.raw) < 1.e-12
        profile = Profile(model.depth_,16,1.,512)
        prepared = prepare(xtrain)
        draws = np.stack([proposals(prepared,profile,full_seed if b==0 else [full_seed,48307,b])
                          for b in range(3)])
        arrays = [np.stack([getattr(p,key) for p in model.paths_])
                  for key in ("splits","cuts","values")]
        data,z = replay(*prepared,ytrain,model.paths_[0].init,draws,*arrays,k)
        assert len(data) == row.reached
        assert np.allclose(z.mean(axis=0),model.raw_margin(xtrain),rtol=0.,atol=1.e-12)
        blocks.append(data)
        for part,mask in (("root",data[:,0]==0),("deeper",data[:,0]>0)):
            records.append(dict(task=task,repeat=rep,part=part,fallback=0,
                                **describe(data[mask])))
    assert len(records) == 2*len(ref) == 336
    df = pd.DataFrame(records)
    assert not df.duplicated(["task","repeat","part"]).any()
    df.to_csv(HERE/"geometry.csv",index=False,lineterminator="\n")
    all_data = np.vstack(blocks)
    print("full fits",len(blocks),"fallback",168-len(blocks))
    for part,mask in (("root",all_data[:,0]==0),("deeper",all_data[:,0]>0),
                      ("all",all_data[:,0]>=0)):
        print(part,describe(all_data[mask]))
        if part != "all":
            sub = df.loc[(df.part==part)&(df.fallback==0)]
            print("task-average",sub.groupby("task").rate.mean().mean(),
                  "tasks with flips",sub.groupby("task").changed.sum().gt(0).sum())
    for i in range(0,512,128):
        print(i,describe(all_data[(all_data[:,1]>=i)&(all_data[:,1]<i+128)]))


def describe(data):
    ok = data[:,2]>0
    alt = data[:,4]>0
    tie = data[:,5]>0
    positive = alt & ~tie
    changed = data[:,3]>0
    v = data[positive]
    def q(col,f=.5):
        return float(np.quantile(v[:,col],f)) if len(v) else np.nan
    ratio = v[:,7]/v[:,6]
    return dict(reached=len(data),selected=int(ok.sum()),competitive=int(alt.sum()),
                tied=int(tie.sum()),positive_gap=len(v),changed=int(changed.sum()),
                changed_tie=int((changed & tie).sum()),
                rate=float(changed.sum()/ok.sum()) if ok.any() else np.nan,
                competitive_rate=float(changed.sum()/alt.sum()) if alt.any() else np.nan,
                gap50=q(6),penalty50=q(7),ratio50=q(8),ratio95=q(8,.95),ratio99=q(8,.99),
                absolute50=float(np.median(ratio)) if len(v) else np.nan,
                absolute95=float(np.quantile(ratio,.95)) if len(v) else np.nan,
                max_adverse95=q(9,.95),max_adverse99=q(9,.99),
                adverse_over_one=int((v[:,9]>1.).sum()))


if __name__ == "__main__":
    collect()
