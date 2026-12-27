"""Post hoc real-data control. Rebuild the reference within each calibration fold."""
import run
from run import db, np, pd, HERE
from decomp import matched
import summarize as stats


def evaluate(job):
    series, task, r, B, x, y, tr, te, folds, seed = job
    assert series=="base" and B==128 and folds
    oof = np.full((B,2),np.nan)
    record = dict(task=task, repeat=r, train_hash=run.real_data.index_hash(tr),
                  test_hash=run.real_data.index_hash(te))
    logs=[]
    for k,(a,v) in enumerate([*((tr[a],tr[v]) for a,v in folds), (tr,te)]):
        ref = db.DirectionBoost(seed=seed+8192*k).fit(x[a],y[a])
        z,log = matched(x[a],y[a],x[v],ref)
        logs.append(log)
        output = np.column_stack((ref.decision_function(x[v]),z))
        if k<3:
            oof[folds[k][1]] = output
    assert np.isfinite(oof).all()
    for j,key in enumerate(["direction","rms"]):
        a,b = db.calibration_params(oof[:,j],y[tr])
        run.metrics(record,output[:,j],y[te].astype(float),key)
        run.metrics(record,a*output[:,j]+b,y[te].astype(float),"cal_"+key)
    for name in logs[0]:
        op = max if name=="max_error" else sum
        record[name]=op(log[name] for log in logs)
    return record


def summary(data):
    main = stats.read("real_runs").query('series=="base"')
    keys = ["task","repeat","train_hash","test_hash"]
    assert len(main)==len(data)==336
    joined = main.merge(data,on=keys,validate="1:1",suffixes=("","_new"))
    assert len(joined)==336
    for name in ("direction","cal_direction"):
        for prefix in ("","bs_","auc_"):
            k=prefix+name
            np.testing.assert_allclose(joined[k],joined[k+"_new"],rtol=0.,atol=1.e-11)
    means = joined.groupby("task").mean(numeric_only=True)
    ids=np.random.default_rng(72104).integers(42,size=(20000,42))
    rows=[]
    for pre in ("","cal_"):
        for a,b in (("direction","rms"),("rms","zero")):
            x,y = means[pre+a],means[pre+b]
            rows.append(dict(left=pre+a,right=pre+b,mean_left=x.mean(),mean_right=y.mean(),
                             **stats.paired(x-y,ids)))
    print(data[["capped","zero_steps","post_steps","changed","rate_sum"]].sum())
    print("Maximum RMS difference",data.max_error.max())
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    return pd.DataFrame(rows)


if __name__=="__main__":
    args = run.argparse.ArgumentParser(description=__doc__)
    args.add_argument("--refit",action="store_true")
    args.add_argument("--jobs",type=int,default=3)
    options=args.parse_args()
    if options.refit:
        jobs = [j for j in run.real_data.jobs() if j[0]=="base"]
        with run.ProcessPoolExecutor(options.jobs) as pool:
            rows = list(pool.map(evaluate,jobs))
        stats.write("rms_runs",pd.DataFrame(rows),False)
    stats.write("rms_effects",summary(stats.read("rms_runs")),not options.refit)
