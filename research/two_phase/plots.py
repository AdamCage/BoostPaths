"""Regenerate the two synthetic figures from the public summary tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
INK,TEAL,RED,GOLD,LIGHT = "#14283f","#007d78","#bf5036","#b07914","#e2e8ee"
KS = (2,3,8,1)
TASK = ("Два класса","Три класса","Восемь классов","Регрессия")
WORLDS = ("additive","interaction")
ORDER = [(k,w) for k in KS for w in WORLDS]
LABELS = [f"{task}   ·   {w}" for task in TASK for w in ("сумма","пары")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,
                     "axes.spines.right":False,"text.color":INK,"xtick.color":INK,
                     "ytick.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#b9c9d6"})
def table(name):
    return pd.read_csv(HERE/(name+".csv"),keep_default_na=False,na_values=[""])


def curves():
    data = table("main_curves").query("mode=='plain'")
    fig,axes = plt.subplots(2,4,figsize=(14.5,7.3))
    fig.subplots_adjust(left=.095,right=.985,bottom=.15,top=.76,hspace=.34,wspace=.27)
    fig.text(.028,.933,"Когда цена разброса перекрывает выигрыш от обучения",fontsize=19,weight="bold")
    fig.text(.028,.877,"Обычный бустинг   /   128 меток   /   320 обучений на условие   /   показаны средние по общей сетке X",fontsize=11.5)
    for i,w in enumerate(WORLDS):
        for j,k in enumerate(KS):
            ax=axes[i,j]
            g=data[(data.k==k)&(data.world==w)].sort_values("t")
            ax.axvspan(33,65,color="#f2f5f8")
            ax.axvline(33,c="#a6b5c5",lw=1,ls="--")
            ax.plot(g.t,g.B+g.V,color=INK,lw=2.7,label="Избыток риска B + V")
            ax.plot(g.t,g.B,color=TEAL,lw=2.2,label="Ошибка центра B")
            ax.plot(g.t,g.V,color=RED,lw=2.2,label="Цена разброса V")
            best=g.loc[g.risk.idxmin()]
            ax.plot(best.t,best.B+best.V,"o",color=GOLD,ms=7,zorder=4,markeredgecolor="white",label="Минимум на сетке")
            ax.set_xticks([1,17,33,49,65])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.2f}".replace(".",",")))
            ax.set_xlim(-2,67)
            ax.set_ylim(0,1.08*(g.B+g.V).max())
            ax.grid(axis="y",color=LIGHT,linewidth=.8)
            if i==0:
                ax.set_title(TASK[j],weight="bold",pad=10)
            if j==0:
                ax.set_ylabel(("Главные эффекты","Взаимодействия")[i],labelpad=12,weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="center left",
               bbox_to_anchor=(.021,.824),frameon=False,ncol=4,fontsize=11)
    fig.text(.028,.048,"По горизонтали — число деревьев. По вертикали — Log Loss сверх энтропии или нормированная MSE сверх шума. Масштабы осей различаются.",fontsize=10)
    fig.savefig(HERE/"curves.png",dpi=155,facecolor="white")
    plt.close(fig)


def effect():
    data = table("main_contrasts").query("a=='late' and b=='shrink'")
    q = data[data.measure=="risk"].set_index(["k","world"]).loc[ORDER]
    vals = []
    for m in ("H","W","D","V65"):
        g=data[data.measure==m].set_index(["k","world"]).loc[ORDER]
        vals.append(g.mean_a/g.mean_b)
    vals=np.stack(vals,axis=1)
    fig,(left,right)=plt.subplots(1,2,figsize=(13.4,6.6),gridspec_kw={"width_ratios":[1.35,1]})
    fig.subplots_adjust(left=.215,right=.982,bottom=.19,top=.755,wspace=.115)
    fig.text(.028,.926,"Поздняя память против уменьшения шага",fontsize=20,weight="bold")
    fig.text(.028,.862,"Потеря растёт во всех восьми условиях. Более ровная траектория сильнее меняется при переобучении.",fontsize=12)
    left.set_title("Изменение потери и 95% интервал",fontsize=12,pad=14,weight="bold")
    left.axvspan(0,.01,color="#edf6f5")
    left.axvline(.01,color=GOLD,lw=1.6,ls="--")
    left.axvline(0,color=INK,lw=1.)
    for i,(_,r) in enumerate(q.iterrows()):
        c=TEAL if r.upper<.01 else RED
        left.errorbar(r.delta,i,xerr=r.upper-r.delta,fmt="o",capsize=4,lw=2,color=c)
    left.set_yticks(range(8),LABELS,fontsize=10)
    left.set_xlim(-.0006,.0202)
    left.set_xticks(np.arange(5)*.005,["0","0,005","0,010","0,015","0,020"])
    left.tick_params(axis="both",length=0,pad=9)
    left.spines["left"].set_visible(False)
    right.imshow(np.log(vals),aspect="auto",cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "ratios",["#00726d","#ecf9f8","white","#f9ece4","#bc472f"]),vmin=-1.85,vmax=1.85)
    right.set_yticks([])
    right.set_xticks(range(4),["H","W₁","D","V"],fontsize=12,weight="bold")
    right.xaxis.tick_top()
    right.tick_params(length=0,pad=14)
    for spine in right.spines.values():
        spine.set_visible(False)
    for (i,j),v in np.ndenumerate(vals):
        right.text(j,i,f"{v:.2f}×".replace(".",","),ha="center",va="center",weight="bold",
                   fontsize=11,color="white" if np.log(v)<-1.42 else INK)
    for ax in (left,right):
        ax.set_ylim(7.5,-.5)
        for h in (1.5,3.5,5.5):
            ax.axhline(h,color="#d8e1e9" if ax==left else "white",lw=1.7)
    fig.text(.028,.083,"Слева пунктир отмечает допуск +0,01. Справа — отношение средних к контролю. Меньше единицы лучше.",fontsize=10.4)
    fig.text(.028,.037,"H — ломаность на Train. W₁ — расхождение Train и Test. D — изменение формы при переобучении. V — цена разброса прогнозов.",fontsize=10.4)
    fig.savefig(HERE/"effects.png",dpi=155,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    curves()
    effect()
