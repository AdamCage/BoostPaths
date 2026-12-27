"""Recreate both figures from the public paired summaries."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BLUE="#254e91"
TEAL="#00776f"
RED="#b94323"
GREY="#455c6b"
INK="#132e45"
GRID="#dce4ec"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "xtick.color":GREY,"ytick.color":INK,"text.color":INK,"axes.labelcolor":GREY,
    "axes.spines.left":False,"axes.spines.right":False,"axes.spines.top":False,
    "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0})


def data(name):
    return pd.read_csv(HERE/(name+".csv"),keep_default_na=False,na_values=[""])


def layout(title,subtitle,left,right):
    fig=plt.figure(figsize=(13,7.6))
    fig.text(.04,.925,title,size=20,weight="bold")
    fig.text(.04,.871,subtitle,size=12,color=GREY)
    fig.text(.04,.789,left,size=14,weight="bold")
    fig.text(.535,.789,right,size=14,weight="bold")
    a=fig.add_axes([.149,.204,.326,.522])
    b=fig.add_axes([.65,.204,.314,.522])
    return fig,a,b


def prepare(ax):
    ax.set_axisbelow(True)
    ax.axvline(0,c=INK,lw=1,zorder=1)
    ax.grid(axis="x",c=GRID,lw=.8)
    ax.tick_params(pad=6,labelsize=10)


def error(ax,y,mean,low,high,c):
    ax.errorbar(mean,y,xerr=[[mean-low],[high-mean]],fmt="o",ms=6,capsize=3,
                color=c,elinewidth=2.1,zorder=3)


def paired():
    fig,ax,b=layout("Does correcting the maximum improve log loss?",
          "12 new data sources  /  128 training labels  /  six paired splits per source  /  calibrated predictions",
          "Max minus FB, by source","Max minus each comparator")
    prepare(ax)
    prepare(b)
    g=data("tasks").query("panel=='new' and B==128").pivot(index="task",columns="model",values="loss")
    d=(g.Max-g.FB).sort_values()
    for i,(name,v) in enumerate(d.items()):
        c=TEAL if v<0 else RED
        ax.hlines(i,0,v,lw=2.6,color=c)
        ax.scatter(v,i,c=c,s=35,zorder=3)
    ax.set_yticks(range(len(d)),d.index)
    ax.set_xlim(-.025,.028)
    ax.set_ylim(len(d)-.4,-.6)
    ax.set_xlabel("Difference in mean log loss",labelpad=9)
    effects=data("effects").query("panel=='new' and B==128 and metric=='loss' and subset=='all'").set_index("term")
    names=["FB","CatCV","Cat","LGB","ET","Gate","Shuffle"]
    for i,name in enumerate(names):
        r=effects.loc["Max-"+name]
        lo,hi,c=(r.low975,r.high975,BLUE) if i<2 else (r.low,r.high,TEAL)
        error(b,i,r.delta,lo,hi,c)
        b.text(r.delta,i-.24,f"{r.delta:+.4f}",color=c,fontsize=9.4,ha="center",
               bbox=dict(facecolor="white",edgecolor="none",pad=1.1))
    b.axhline(1.43,c=GRID,lw=1)
    b.set_yticks(range(7),["FB","CatBoost CV","CatBoost","LightGBM","Extra Trees","Gate","Shuffle"])
    b.set_xlim(-.04,.015)
    b.set_ylim(6.52,-.65)
    b.set_xlabel("Paired mean difference and interval",labelpad=9)
    fig.text(.04,.081,"Negative values favor Max. The two primary comparisons use 97.5% intervals. Other intervals are descriptive at 95%.",color=GREY,size=10.4)
    fig.text(.04,.043,"FB centers each candidate. Gate only thresholds the FB score. Shuffle reassigns the shrinkage weights across trees.",color=GREY,size=10.4)
    fig.savefig(HERE/"paired.png",dpi=145)
    plt.close(fig)


def mechanism():
    fig,a,b=layout("Centering at the first split does not persist through training",
        "Independent simulations  /  128 labels  /  64 training histories per data-generating process",
        "Root scores under the global null","Max minus FB, by signal")
    a.set_position([.094,.265,.368,.425])
    b.set_position([.646,.265,.313,.425])
    a.set_axisbelow(True)
    a.grid(axis="y",color=GRID)
    a.axhline(0,c=INK,lw=1.)
    s=data("simulation_summary").query("law=='null' and part=='root'")
    windows=["first","early","middle","late"]
    for name,color,label,offset in (("M",BLUE,"FB maximum",-.05),("corrected",TEAL,"Corrected maximum",.05)):
        v=s[s.metric==name].set_index("window").loc[windows]
        a.errorbar(np.arange(4)+offset,v["mean"],yerr=[v["mean"]-v.low,v.high-v["mean"]],
                   marker="o",lw=2,color=color,capsize=3,label=label)
    a.set_xticks(range(4),["1","2–128","129–384","385–512"])
    a.set_ylim(-.19,max(.3,s[s.metric=="M"].high.max()+.025))
    a.set_xlim(-.26,3.26)
    a.set_ylabel("Mean selected score")
    a.set_xlabel("Tree index",labelpad=9)
    a.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,1.165),ncol=2,fontsize=10)
    prepare(b)
    s=data("sim_cal_summary").query("term=='max-fb'")
    for j,name in enumerate(["null","linear","interaction"]):
        for metric,c,off in [("raw",BLUE,-.115),("cal",TEAL,.115)]:
            v=s[(s.law==name)&(s.metric==metric)].iloc[0]
            error(b,j+off,v["mean"],v.low,v.high,c)
    b.set_xlim(-.064,.008)
    b.set_ylim(2.48,-.48)
    b.set_yticks(range(3),["Noise","Linear logit","Interaction"])
    b.set_xlabel("Difference in expected log loss",labelpad=9)
    b.legend(handles=[Line2D([],[],color=c,marker="o",label=t) for c,t in
                      [(BLUE,"Raw"),(TEAL,"Calibrated")]],frameon=False,loc="upper center",
                      bbox_to_anchor=(.5,1.165),ncol=2,fontsize=10)
    fig.text(.04,.104,"Left shows selected scores along the Max path. At the first root under noise, the corrected mean is compatible with zero.",size=10.4,color=GREY)
    fig.text(.04,.063,"Right shows a post hoc calibration analysis. Negative values favor Max. Intervals describe simulation uncertainty at 95%.",size=10.4,color=GREY)
    fig.savefig(HERE/"mechanism.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    paired()
    mechanism()
