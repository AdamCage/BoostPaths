"""Cross-check classification metrics through the public, single-prefix API."""
import run
import summarize as stats
from verify import check_model
from run import np, pd


def audit(pair):
    job,row=pair
    if len(job)==4:
        world,r,B,p=job
        x,y,xt,t,_,folds,seed=run.sim_data.draw(*job)
        key=dict(series="sim",task=world,repeat=r,B=B)
    else:
        series,task,r,B,x,y,tr,te,folds,seed=job
        x,y,xt,t=x[tr],y[tr],x[te],y[te].astype(float)
        key=dict(series=series,task=task,repeat=r,B=B)
    loss,coef,events=check_model(x,y,xt,t,folds,seed,row)
    return dict(**key,max_metric_error=loss,max_coef_error=coef,solver_changes=events)


def main():
    parser=run.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    real=stats.read("real_runs").set_index(stats.KEY)
    raw=stats.read("sim_runs").set_index(stats.SM)
    jobs=[(j,real.loc[j[:4]]) for j in run.real_data.jobs()]
    jobs.extend((j,raw.loc[j]) for j in run.sim_jobs() if j[2:]==(128,12))
    assert len(jobs)==944
    if args.refit:
        with run.ProcessPoolExecutor(args.jobs) as pool:
            rows=[]
            for item in pool.map(audit,jobs):
                rows.append(item)
                if len(rows)%128==0:
                    print(len(rows),flush=True)
        stats.write("api_runs",pd.DataFrame(rows),False)
    saved=stats.read("api_runs")
    assert len(saved)==len(jobs)
    keys=[j[:4] if len(j)>4 else ("sim",*j[:3]) for j,_ in jobs]
    assert list(saved[stats.KEY].itertuples(index=False,name=None))==keys
    assert np.isfinite(saved[["max_metric_error","max_coef_error"]]).all().all()
    assert saved.max_metric_error.max()<1.e-7 and saved.max_coef_error.max()<1.e-6
    print(saved.groupby("series").agg({"max_metric_error":"max","max_coef_error":"max","solver_changes":"sum"}))
    print(saved.nlargest(3,"max_metric_error").to_string(index=False))


if __name__=="__main__":
    main()
