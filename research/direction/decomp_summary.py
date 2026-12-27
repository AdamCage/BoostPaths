"""Rebuild paired decomposition tables, including the bias of plug-in terms."""
import json

import numpy as np
import pandas as pd

from decomp import HERE, MODES, R, inputs


PARAMS = ("loss", "bias", "gap")


def describe(data):
    results = []
    for (world,panel,mode), frame in data.groupby(["world","panel","mode"], sort=False):
        assert list(frame.r) == list(R)
        assert frame.bias.nunique() == frame.gap.nunique() == 1
        x = frame[["entropy", "loss", "bias", "gap", "prob_error","variance", "p_true"]].mean()
        assert abs(x.loss-x.entropy-x.bias-x.gap) < 1.e-13
        result = dict(world=world, panel=panel, mode=mode, n_eval=frame.n_eval.iloc[0],
                      **x.to_dict())
        for field in ("bias", "gap"):
            result[field+"_bc"] = len(R)*x[field]-(len(R)-1)*frame[field+"_loo"].mean()
        results.append(result)
    frame = pd.DataFrame(results)
    pooled = frame.loc[frame.panel=="all"].groupby("mode", sort=False).mean(numeric_only=True)
    pooled["world"], pooled["panel"] = "equal", "all"
    return pd.concat([frame, pooled.reset_index()], ignore_index=True)


def compare(frame, panel, right, world):
    n = len(R)
    names = sorted(set(frame.world))
    k = len(names)
    contrast = dict(world=world, panel=panel, right=right)
    for field in PARAMS:
        def diff(label):
            scores = frame.pivot(index=["world","r"], columns="mode", values=label)
            return (scores.direction-scores[right]).to_numpy().reshape(k,n)

        d = diff(field)
        loo = diff(field+"_loo")
        # Independent histories inside each fixed law. Pair deletion by r inside law.
        se = np.sqrt((n-1)/n * np.sum((loo - loo.mean(axis=1, keepdims=True))**2))/k
        avg = d.mean()
        contrast.update({field: avg, field+"_se":se, field+"_lo":avg-1.96*se,
                         field+"_hi":avg+1.96*se,
                         field+"_bc":n*avg-(n-1)*loo.mean()})
        if field == "loss":
            assert abs(se-np.sqrt(d.var(axis=1,ddof=1).sum()/n)/k) < 1.e-12
            contrast.update(harm01=(d>.01).mean(), win=(d<0).mean(), max_harm=d.max(),
                            n=k*n)
            if k>1:
                leave = (d.mean(axis=1).sum()-d.mean(axis=1))/(k-1)
                contrast.update(leave_min=leave.min(), leave_max=leave.max())
    assert abs(contrast["loss"]-contrast["bias"]-contrast["gap"]) < 1.e-13
    assert abs(contrast["loss"]-contrast["bias_bc"]-contrast["gap_bc"]) < 1.e-12
    return contrast


def summarize():
    assert inputs() == json.loads((HERE/"decomp_inputs.json").read_text())
    data = pd.read_csv(HERE/"decomp_runs.csv", keep_default_na=False)
    training = pd.read_csv(HERE/"decomp_training.csv", keep_default_na=False)
    assert len(training) == len(R)*8 and len(data) == len(R)*len(MODES)*10
    assert not training.duplicated(["world","r"]).any()
    assert not data.duplicated(["world","r","mode","panel"]).any()
    rare = data.loc[data.world=="rare"]
    for mode in MODES:
        t = rare.loc[rare["mode"]==mode]
        for key in ["p_true", "loss", "bias", "gap", "variance", "prob_error"]:
            by_panel = t.pivot(index="r", columns="panel", values=key)
            nr = t.loc[t.panel=="rare_group","n_eval"].iloc[0]
            weight = nr/512
            assert np.allclose(by_panel["all"], weight*by_panel.rare_group +
                               (1-weight)*by_panel.others, atol=1e-12, rtol=0.)
    summaries = describe(data)
    contrasts = []
    for right in MODES[1:]:
        for (world,panel), frame in data.groupby(["world","panel"],sort=False):
            contrasts.append(compare(frame, panel, right, world))
        contrasts.append(compare(data.loc[data.panel=="all"], "all", right, "equal"))
    pairs = pd.DataFrame(contrasts)
    for name, result in (("means",summaries), ("pairs",pairs)):
        result.to_csv(HERE/f"decomp_{name}.csv", index=False, lineterminator="\n")
    print(training.sum(numeric_only=True).to_string())
    print("Maximum RMS error", training.max_error.max())
    print(summaries.loc[(summaries.world=="equal") | (summaries.world=="rare")].to_string(index=False))
    print(pairs.loc[(pairs.world=="equal") | (pairs.world=="rare")].to_string(index=False))
    print(pairs.loc[pairs.right=="zero", ["world","panel","loss","bias","gap","harm01","max_harm"]])


if __name__ == "__main__":
    summarize()
