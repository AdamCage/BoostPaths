"""Literal early-vs-late path comparison. Descriptive, based on the main experiment."""
from summarize import read, stat
from run import CORE, write_csv
import pandas as pd


def main():
    df = read("main")
    rows, controls = [],[]
    for (k,w),part in df.groupby(["k","world"]):
        arms = {m:group.sort_values("r").set_index("r") for m,group in part.groupby("mode")}
        for mode in CORE:
            a = arms[mode]
            for metric in ("H","H0","H4","turn","amplitude","S","W","W4"):
                before,after = a["pre_"+metric],a[metric]
                rows.append(dict(k=k,world=w,mode=mode,measure=metric,early=before.mean(),
                                 late=after.mean(),n_lower=(after<before).sum(),
                                 n_higher=(after>before).sum(),R=len(a),**stat(after-before)))
        for b in ("shrink","late","fast","plain","cv"):
            for name in ("risk","pre_H","H","W","D","V65"):
                x,y = arms["push"][name],arms[b][name]
                if b=="cv" and name!="risk":
                    continue
                controls.append(dict(k=k,world=w,a="push",b=b,measure=name,**stat(x-y,.01 if name=="risk" else 0)))
    write_csv(pd.DataFrame(rows),"phase_profile.csv")
    write_csv(pd.DataFrame(controls),"push_effects.csv")


if __name__=="__main__":
    main()
