"""Rebuild paired effects and every decision rule from the development run tables."""
import experiment as ex
from experiment import np, pd, HERE, OLD, read, argparse, json
from scipy.stats import t,norm
from summarize import paired

IDS=["series","task","repeat","B"]
KEY=[*IDS,"train_hash","test_hash","seed","n_positive","n_eval","fallback"]
STYLES=["base","penalty","matched","angle","shuffle"]
TAG=["","adapt_","one_"]
NAMES=[tag+k for tag in TAG for k in STYLES]+["old"]
MAIN=["base","angle","adapt_base","adapt_angle"]


def effects(tags):
    pairs=[]
    for tag in tags:
        pairs.extend((tag+a,tag+b) for a,b in [("penalty","base"),("matched","base"),
            ("penalty","matched"),("angle","base"),("angle","shuffle"),("angle","penalty")])
    if "one_" in tags:
        pairs.extend([("base","one_base"),("angle","one_angle")])
    if "adapt_" in tags:
        pairs.extend([("adapt_base","base"),("adapt_angle","angle")])
    return pairs+[(tag+"base","old") for tag in tags]


def read_runs(family):
    assert json.loads((HERE/(family+"_inputs.json")).read_text())==ex.signature()
    d=read(HERE/(family+"_runs.csv"))
    assert not d.duplicated(ex.KEY).any()
    assert d.shape[0]==dict(base=336,sizes=352,fresh=168,sim=512)[family] and d.series.eq(family).all()
    assert d.loc[d.fallback==0,"steps"].gt(0).all() and (d.n_eval>0).all()
    for col in ("","cal_"):
        assert np.isfinite(d[[col+k for k in NAMES]]).all().all()
    return d


def real(family,bag):
    d=read_runs(family)
    cat=read(HERE/"fresh_cat_runs.csv" if family=="fresh" else OLD/"real_cat_runs.csv")
    cat=cat.loc[cat.series==family].rename(columns={"n_features":"p"})
    assert len(d)==len(cat)
    common=KEY+["p"]
    cols=[pre+k for k in ["std_cal","std_full"] for pre in ("","bs_","auc_")]
    s=d.merge(cat[common+cols],on=common,validate="1:1")
    assert len(s)==len(d) and s.task.nunique()==(22 if family=="sizes" else 42)
    if family!="fresh":
        old=read(OLD/"real_runs.csv").query('series==@family')
        both=s.merge(old[KEY+["zero","cal_zero"]],on=KEY,validate="1:1")
        assert len(both)==len(d)
        np.testing.assert_allclose(both.old,both.zero,atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(both.cal_old,both.cal_zero,atol=1.e-7,rtol=0.)
    if family=="base":
        sel=read(HERE/"screen_runs.csv").query("config==2")
        both=s.merge(sel[["task","repeat","train_hash","test_hash","loss","raw"]],
                     on=["task","repeat","train_hash","test_hash"],validate="1:1")
        assert len(both)==len(d)
        np.testing.assert_allclose(both.one_base,both.raw,rtol=0.,atol=1.e-11)
        np.testing.assert_allclose(both.cal_one_base,both.loss,rtol=0.,atol=1.e-7)
        if bag:
            extra=read(HERE/"bag_runs.csv")
            s=s.merge(extra[KEY+["bag_cal","bs_bag_cal","auc_bag_cal","std_cal"]],
                      on=KEY,validate="1:1",suffixes=("","_check"))
            assert len(s)==len(d)
            np.testing.assert_allclose(s.std_cal,s.std_cal_check,atol=1.e-7,rtol=0.)
    assert s.groupby(["B","task"]).size().eq(8 if family=="base" else 4).all()
    if family=="sizes":
        assert s.groupby(["task","repeat"]).test_hash.nunique().eq(1).all()
    meta=pd.read_csv(OLD.parent/"development-registry.csv")
    meta=meta.loc[meta.kind.str.startswith("uci-"),["task","kind","family_id"]]
    result=s.merge(meta,on="task",validate="m:1")
    assert len(result)==len(s) and result.family_id.nunique()==s.task.nunique()
    return result


def estimate(group,pairs,label,B,metric):
    # Counts encode exactly the same 20,000 paired task resamples for every column.
    n=len(group)
    indices=np.random.default_rng(72104).integers(n,size=(20000,n))
    weights=np.zeros((len(indices),n))
    np.add.at(weights,(np.arange(len(indices))[:,None],indices),1.)
    prefix=dict(logloss="",brier="bs_",auc="auc_")[metric]
    x=group[[prefix+a for a,b in pairs]].to_numpy()
    y=group[[prefix+b for a,b in pairs]].to_numpy()
    diff=x-y if metric!="auc" else y-x
    assert np.isfinite(diff).all()
    mean=diff.mean(0)
    se=diff.std(0,ddof=1)/np.sqrt(n)
    h=t.ppf(.975,n-1)*se
    lo,hi=np.quantile(weights@diff/n,[.025,.975],axis=0)
    leave=(diff.sum(0)-diff)/(n-1)
    out=pd.DataFrame(dict(subset=label,B=B,metric=metric,left=[a for a,b in pairs],
          right=[b for a,b in pairs],mean_left=x.mean(0),mean_right=y.mean(0),n=n,delta=mean,
          se=se,low=mean-h,high=mean+h,boot_low=lo,boot_high=hi,median=np.median(diff,axis=0),
          wins=(diff< -1.e-12).sum(0),ties=(abs(diff)<=1.e-12).sum(0),harm01=(diff>.01).sum(0),
          best=diff.min(0),worst=diff.max(0),q90=np.quantile(diff,.9,axis=0),
          loo_min=leave.min(0),loo_max=leave.max(0)))
    for k,value in paired(diff[:,0],indices).items():
        np.testing.assert_allclose(out.loc[0,k],value,rtol=0.,atol=1.e-12)
    return out.to_dict("records")


def task_analysis(frames,bag):
    rows,summary=[],[]
    for family,s in frames.items():
        avg=s.drop(columns=["repeat","seed","seconds"]).groupby(
            ["series","task","kind","family_id","B"]).mean(numeric_only=True).copy().reset_index()
        for B,g in avg.groupby("B"):
            g=g.sort_values("task").copy()
            g["delta_base"]=g.cal_base-g.std_cal
            g["delta_adapt"]=g.cal_adapt_base-g.std_cal
            g["delta_angle"]=g.cal_angle-g.cal_base
            g["delta_adapt_angle"]=g.cal_adapt_angle-g.cal_adapt_base
            summary.append(g)
            slices=[(family,g)]
            if family!="sizes":
                assert g.binary.isin([0,1]).all() and g.binary.sum()==4 and (g.kind=="uci-observed").sum()==34
                slices.extend([(family+"_observed",g[g.kind=="uci-observed"]),
                               (family+"_numeric",g[g.binary==0]),(family+"_binary",g[g.binary==1])])
            for label,group in slices:
                pairs=[]
                for prefix,cat in [("","std_full"),("cal_","std_cal")]:
                    pairs.extend((prefix+k,cat) for k in NAMES)
                    pairs.extend((prefix+l,prefix+r) for l,r in effects(TAG))
                pairs.extend([("cal_"+k,k) for k in NAMES]+[("std_cal","std_full")])
                pairs.extend([(k,"std_cal") for k in MAIN])
                if family=="base" and bag:
                    pairs.extend([("cal_"+k,"bag_cal") for k in MAIN]+[("bag_cal","std_cal")])
                assert len(set(pairs))==len(pairs)
                for metric in ("logloss","brier","auc"):
                    rows+=estimate(group,pairs,label,B,metric)
    tasks=pd.concat(summary,ignore_index=True)
    s=tasks.query("series=='sizes'").set_index(["task","B"]).sort_index()
    ids=np.random.default_rng(72104).integers(22,size=(20000,22))
    for a,b in [("cal_"+k,"std_cal") for k in MAIN]+[("cal_angle","cal_base"),
                                                      ("cal_adapt_angle","cal_adapt_base")]:
        g=(s[a]-s[b]).unstack()
        rows.append(dict(subset="interaction",B=128,metric="logloss",left=a,right=b,
                         mean_left=g[128].mean(),mean_right=g[512].mean(),**paired(g[128]-g[512],ids)))
    return tasks,pd.DataFrame(rows)


def get_sim():
    d=read_runs("sim")
    key=["task","repeat","B","p","seed","n_positive","fallback","n_group"]
    cat=read(OLD/"sim_cat_runs.csv").rename(columns={"world":"task","r":"repeat","positives":"n_positive"})
    reference=cat[key+["test_rate"]+[pre+k for k in ["std_full","std_cal"] for pre in ("","bs_","group_")]]
    d=d.merge(reference,on=key,validate="1:1",how="left",suffixes=("","_other"))
    small=d[d.p==12]
    assert len(small)==len(cat)==256 and d.groupby(["p","task"]).size().eq(32).all()
    assert d.groupby(["task","repeat"]).n_positive.nunique().eq(1).all()
    np.testing.assert_allclose(small.test_rate,small.test_rate_other,rtol=0.,atol=1.e-12)
    return d


def simulation(d):
    rows=[]
    for p in (12,128,0):
        s=d[d.p==p] if p else d.groupby(["task","repeat"]).mean(numeric_only=True).copy().reset_index()
        for metric,pr in [("expected",""),("brier","bs_"),("group","group_")]:
            for pre,cat in [("","std_full"),("cal_","std_cal")]:
                pairs=[(pre+a,pre+b) for a,b in effects(["","one_"])]
                if p==12:
                    pairs+=[(pre+k,cat) for k in STYLES+["old"]]
                for a,b in pairs:
                    x,y=pr+a,pr+b
                    estimates=[]
                    assert np.isfinite(s[[x,y]]).all().all()
                    for world,v in s.groupby("task"):
                        if metric=="group" and world not in ("rare","contrast","reversal"):
                            continue
                        delta=(v[x]-v[y]).to_numpy()
                        assert len(delta)==32
                        se=delta.std(ddof=1)/np.sqrt(32)
                        estimates.append((delta.mean(),se))
                        half=se*t.ppf(.975,31)
                        rows.append(dict(metric=metric,p=p,world=world,left=a,right=b,n=32,
                             mean_left=v[x].mean(),mean_right=v[y].mean(),delta=delta.mean(),
                             low=delta.mean()-half,high=delta.mean()+half,wins=(delta< -1.e-12).sum()))
                    if metric=="group":
                        continue
                    effect,se=np.asarray(estimates).T
                    half=norm.ppf(.975)*np.linalg.norm(se)/8
                    assert len(effect)==8
                    rows.append(dict(metric=metric,p=p,world="mean",left=a,right=b,n=len(s),
                        mean_left=s[x].mean(),mean_right=s[y].mean(),delta=effect.mean(),
                        low=effect.mean()-half,high=effect.mean()+half,
                        wins=(s[x]<s[y]-1.e-12).sum(),max_loo=((effect.sum()-effect)/7).max()))
    return pd.DataFrame(rows)


def decisions(ef,sim):
    rows=[]
    def test(name,val,op,cut):
        passed=val<cut if op=="<" else val<=cut
        rows.append(dict(series=series,candidate=method,check=name,value=val,op=op,cut=cut,passed=passed))
    for series in ("base","fresh"):
        g=ef.query('subset==@series and metric=="logloss"').set_index(["left","right"])
        for method in MAIN:
            k="cal_"+method
            cat=g.loc[k,"std_cal"]
            ctrl="cal_old" if method.endswith("base") else k.replace("angle","base")
            test("superiority_U",cat.high,"<",0.)
            test("target_mean",cat.delta,"<=",-.003)
            test("beats_control",g.loc[k,ctrl].delta,"<",0.)
            test("max_loo",cat.loo_max,"<",0.)
            test("harm",cat.harm01/cat.n,"<=",.10)
            if method.endswith("angle"):
                test("beats_shuffle",g.loc[k,k.replace("angle","shuffle")].delta,"<",0.)
            if series=="fresh" and method.endswith("base"):
                test("competitive_U",cat.high,"<",.003)
                test("competitive_old",g.loc[k,ctrl].delta,"<",0.)
    series="sim"
    method="angle"
    t0=sim.query('metric=="expected" and p==12 and left=="cal_angle"').set_index(["right","world"])
    main=t0.loc["cal_base","mean"]
    test("target_mean",main.delta,"<=",-.001)
    test("beats_shuffle",t0.loc["cal_shuffle","mean"].delta,"<",0.)
    test("max_loo",main.max_loo,"<",0.)
    for w in ["rare","null"]:
        test(w,t0.loc["cal_base",w].delta,"<=",.003)
    group=sim.query('metric=="group" and p==12 and world=="rare" and left=="cal_angle" and right=="cal_base"')
    test("rare_group",group.delta.item(),"<=",.003)
    return pd.DataFrame(rows)


def diagnostics(family,s):
    data=s[s.fallback==0]
    row=dict(series=family,n=len(s),fallback=s.fallback.sum(),steps=s.steps.sum(),
             miss=s.miss.sum(),max_norm_error=s.max_norm_error.max(),backtrack=s.backtrack.sum(),
             refinements=s.refines.sum())
    for name in s:
        if name!="train_hash" and name.startswith(("rms_mean_","rms_member_","mean_abs_norm_diff_","structure_","train_","rate_")):
            row[name]=data[name].mean()
    return row


def write(name,table,verify):
    file=HERE/(name+".csv")
    if verify:
        pd.testing.assert_frame_equal(table.reset_index(drop=True),read(file),
                                      check_dtype=False,rtol=0.,atol=1.e-11)
    else:
        table.to_csv(file,index=False,lineterminator="\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--without-bag",action="store_true")
    args=parser.parse_args()
    frames={k:real(k,not args.without_bag) for k in ["base","fresh","sizes"]}
    tasks,ef=task_analysis(frames,not args.without_bag)
    data=get_sim()
    sim=simulation(data)
    checks=decisions(ef,sim)
    logs=pd.DataFrame([diagnostics(k,s) for k,s in {**frames,"sim":data}.items()])
    print(checks.to_string(index=False))
    for name,table in [("tasks",tasks),("effects",ef),("sim_effects",sim),("gates",checks),("steps",logs)]:
        print(name,len(table))
        write(name,table,args.verify)


if __name__=="__main__":
    main()
