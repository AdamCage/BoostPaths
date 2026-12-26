"""Plot only the aggregate frequencies of local transition times."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm

HERE = Path(__file__).parent
GRID = np.r_[0,np.arange(1,66,4)]
TASKS = {"breast_cancer":"Breast Cancer","digits":"Digits","diabetes":"Diabetes"}


def plot():
    df = pd.read_csv(HERE/"observed-choice.csv")
    palette = mpl.colormaps["Blues"].with_extremes(bad="#f3f5f7")
    norm = PowerNorm(.5,vmin=0.,vmax=1.)
    ink, lighter = "#0e2940", "#445766"
    fig,axes = plt.subplots(1,3,figsize=(11.8,6.6))
    fig.subplots_adjust(left=.077,right=.985,top=.80,bottom=.18,wspace=.10)
    fig.text(.077,.94,"Когда ослабевают шаги на новых объектах",fontsize=17,
             fontweight="bold",color=ink)
    fig.text(.077,.894,"В каждой паре две модели обучены на разных 128 строках. "
             "Тест один и тот же.",fontsize=11,color=lighter)
    for i, (ax,(task,name)) in enumerate(zip(axes,TASKS.items(),strict=True)):
        rows = df[df.task==task].sort_values(["repeat","side"])
        z = rows[[f"test_{s}" for s in GRID]].to_numpy()
        assert z.shape==(32,len(GRID))
        np.testing.assert_allclose(z.sum(axis=1),1.)
        assert np.all(rows.side.to_numpy()==np.arange(32)%2)
        im = ax.imshow(np.ma.masked_equal(z,0),interpolation="nearest",
                       cmap=palette,norm=norm,aspect="auto")
        ax.set_title(name,fontsize=12,weight="bold",color=ink,loc="left",pad=9)
        ax.text(1.,1.02,f"τ = 65 у {z[:,-1].mean():.1%}".replace(".",","),
                transform=ax.transAxes,ha="right",va="bottom",fontsize=9,color=lighter)
        ax.set_xticks(np.arange(1,18,2),GRID[1::2])
        ax.set_yticks(np.arange(.5,32,2),range(16) if i==0 else [""]*16)
        ax.tick_params(length=0,labelsize=9,pad=5,colors=lighter)
        ax.hlines(np.arange(1.5,31,2),-.5,17.5,colors="#ccd5df",linewidth=.65)
        ax.axvline(9.5,lw=1,color="#b04b13",linestyle="--")
        for edge in ax.spines.values():
            edge.set_visible(False)
        if i==0:
            ax.set_ylabel("Номер пары",labelpad=9,fontsize=10,color=ink)
    fig.text(.531,.104,"Последний шаг τ без гашения. Пунктир отделяет τ ≤ 33 от τ > 33.",
             fontsize=10,ha="center",color=ink)
    cax = fig.add_axes([.45,.048,.329,.017])
    cb = fig.colorbar(im,cax=cax,orientation="horizontal")
    cb.set_ticks([0,.01,.05,.25,.5,1.],labels=["0","1","5","25","50","100"])
    cb.ax.tick_params(labelsize=8,colors=lighter,length=0)
    cb.outline.set_visible(False)
    fig.text(.434,.049,"Доля объектов теста в строке, %",fontsize=9,
             color=lighter,ha="right")
    fig.savefig(HERE/"observed.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    plot()
