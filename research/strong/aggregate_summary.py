"""Verify aggregate RMS runs against the original fresh series."""
from aggregate import (KEY,HERE,META,RUNS,ALL,MODES,argparse,np,pd,t,json,
                       signature,fresh_data,one)


def summarize(replay):
    assert json.loads(META.read_text())==signature()
    data=pd.read_csv(RUNS)
    ref=pd.read_csv(HERE/"fresh_runs.csv")
    merged=data.merge(ref,on=KEY,validate="1:1",suffixes=("","_ref"))
    assert len(merged)==len(data)==len(ref)==168
    assert data.groupby("task").size().eq(4).all()
    assert data.task.nunique()==42
    for p in ("","cal_"):
        z=[p+k for k in MODES]
        err=abs(merged[z].values-merged[[k+"_ref" for k in z]].values).max()
        print(p or "raw","max archive dev",err)
        assert err<1.e-10
    print("fallback",data.fallback.sum())
    if replay:
        for i,j in enumerate(fresh_data.jobs()):
            if i in (0,69,117,166):
                row=one(j)
                for k,v in row.items():
                    if k in KEY:
                        assert data.iloc[i][k]==v
                    else:
                        np.testing.assert_allclose(data.iloc[i][k],v,rtol=0.,atol=1.e-10)
    fitted=data[data.fallback==0]
    for k in ("angle","shuffle"):
        a=fitted.filter(regex="^"+k+"_").rename(columns=lambda s:s[len(k)+1:])
        assert np.isfinite(a).all().all() and (a.steps==4*496).all() and a.maxerr.max()<1.e-12
        print(k,a.agg({"steps":"sum","maxerr":"max","lo":"min","hi":"max","mult":"mean",
                       "before":"mean","zeros":"sum"}).to_dict())
    means=data.groupby("task")[[p+k for p in ("","cal_") for k in ALL]].mean()
    assert np.isfinite(means).all().all()
    print(means.mean().to_string())
    rows=[]
    for p in ("","cal_"):
        for a,b in [("angle","base"),("shuffle","base"),("angle","shuffle"),
                    ("scaled_angle","base"),("scaled_shuffle","base"),
                    ("scaled_angle","scaled_shuffle"),("scaled_angle","angle"),
                    ("scaled_shuffle","shuffle")]:
            x,y=means[p+a],means[p+b]
            v=x-y
            half=t.ppf(.975,41)*v.std(ddof=1)/np.sqrt(42)
            rows.append(dict(left=p+a,right=p+b,n=42,first=x.mean(),second=y.mean(),
                             delta=v.mean(),lo=v.mean()-half,hi=v.mean()+half,
                             median=v.median(),wins=(v< -1.e-12).sum(),harm01=(v>.01).sum()))
    result=pd.DataFrame(rows)
    print(result.round(7).to_string(index=False))
    return dict(tasks=means.reset_index(),effects=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    for key,df in summarize(args.replay).items():
        path=HERE/("aggregate_"+key+".csv")
        if args.write:
            df.to_csv(path,index=False,lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(df,pd.read_csv(path),rtol=0.,atol=1.e-12)
