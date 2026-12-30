"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/CycleBoost.pdf"
PAGE = ("Overview","Newton levels","Label margins","Saddle point","Projection","Integer refit",
        "Sharpness","Scope","Prior work","Data","Design","Primary results","Quality","By source",
        "Sensitivity","Selection","Ablations","Interpretability","Tree structure","Audit",
        "Development panel","Discussion","References")
BODY_SIZE = (14.3,14.,14.15,14.2,14.,14.1,14.1,14.1,14.1,14.1,14.,14.2,14.2,14.1,14.,
             13.65,14.,14.,14.1,14.2,14.1,14.3,14.3)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    n = len(rows[0])
    widths = [1.32]+[1.]*(n-1)
    if n==8:
        if lay.page==21:
            widths = [1.32,1.42,.59,.56,.58,1.1,1.1,1.1]
        elif lay.page==16 and rows[0][0]=="Model":
            widths = [1.22,1.,1.,.72,.72,.72,1.,.99]
        else:
            widths = [1.27,1.24,1.29,1.29,.53,.53,.53,1.11]
    if n==7:
        widths = [1.15,.88,1.,1.,1.,1.,1.] if lay.page in (13,15,18) else [1.12]+[1.]*6
    if n==6:
        widths = [1.44,1.,1.,1.,1.,1.]
    if lay.page==15 and n==6:
        widths = [1.28,1.03,1.3,.55,1.3,.55]
    if lay.page==19:
        widths = [1.,1.16,.85,.85,.88,.92,1.18] if rows[0][1]=="Proposals" else [1.04]+[1.]*6
    table(rows[0],rows[2:],widths,accent=("Cycle","cycle"),
          height={12:18.5,13:17.,14:17.2,15:15.6,16:14.5,17:18.,18:16.5,19:18.,21:19.}.get(lay.page,19.),fs=8.4)


def profiles():
    import csv
    rows = list(csv.DictReader((ROOT/"results/252/paired.csv").open(encoding="utf-8")))
    y = lay.y-30
    start = L+94
    step = (R-start-18)/18
    for i,(rival,label) in enumerate(zip(("catboost","lightgbm","xgboost"),
                                        ("CatBoost","LightGBM","XGBoost"))):
        t = y-45*i
        text(L,t-7,label,9.3,"VB",INK)
        for k,rule in enumerate(("first","mean","direct","avgfull")):
            r, = [v for v in rows if (v["rep"],v["group"],v["rival"])==("all",rule,rival)]
            d = int(r["wins"])
            col = (TEAL,BROWN,INK,MUTED)[k]
            c.setFillColor(col)
            c.rect(start,t+2-9*k,d*step,6,fill=1,stroke=0)
            text(start+d*step+6,t+1-9*k,str(d),8.6,"VB",col)
    line(start+9*step,y+14,start+9*step,t-29,INK,.7)
    text(start+9*step,y+17,"Half",7.5,"V",MUTED,"mid")
    for dx,title,col in zip((0,35,68,109),("First","Mean","Direct","Six"),(TEAL,BROWN,INK,MUTED)):
        text(start+dx,y+17,title,8,"VB",col)
    lay.y = t-37
    lay.note("Figure 1. Sources won out of 18. Direct compares a CPU-limited logit average with a single validation winner. Six averages all six proposals on both sides.")


def margins():
    # Equal cell sizes, two available positive counts in each diagonal
    # cell and zero on the other diagonal.
    x,y = L+15,lay.y-81
    for j,(title,nums) in enumerate((("Before",(2,0,0,2)),("After",(1,1,1,1)))):
        a = x+j*246
        text(a,y+64,title,9.3,"VB",TEAL)
        for i,k in enumerate(nums):
            u,v = a+30+40*(i%2),y+27*(1-i//2)
            c.setFillColor(TEAL if i in (0,3) else BROWN)
            c.rect(u,v,38,25,fill=1,stroke=0)
            from reportlab.lib.colors import white
            text(u+19,v+9,str(k),10,"VB",white,"mid")
        for i in range(2):
            text(a+49+i*40,y-12,"2",9.6,"VB",INK,"mid")
            text(a+120,y+9+i*27,"2",9.6,"VB",INK,"mid")
        text(a+149,y+21,"s = "+("0" if j==0 else "-1"),9.,"VB",INK)
    lay.y = y-20
    lay.note("Figure 2. Positive counts in four fixed cells. A single exchange leaves both margins at two positives per side. The off-diagonal count rises from zero to two.")


def gaps():
    y = lay.y-105
    start,step = L+15,(R-L-30)/8
    for j in range(9):
        x = start+step*j
        q = min(j,4)
        h = 38*q*(1-q/8)
        c.setFillColor(TEAL if j<4 else BROWN)
        c.rect(x-11,y,22,h,fill=1,stroke=0)
        text(x,y+h+5,f"{h/38:.3f}",8,"VB",INK,"mid")
        text(x,y-13,str(j),8.5,"V",MUTED,"mid")
    line(L,y,R,y,MUTED,.65)
    lay.y = y-21
    lay.note("Figure 3. Largest possible gap for eight parents with unit weights. The exact bound rises to two at a budget of four and then stays constant.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "CycleBoost    /    Protecting pair splits\nunder fixed label margins")
    fs = BODY_SIZE[i-1]
    for k, par in enumerate(body.strip().split("\n\n")):
        par = par.strip()
        if not par:
            continue
        if par.startswith("### "):
            lay.h(par[4:])
        elif par.startswith("$$"):
            display(par)
        elif par.startswith("|"):
            data_grid(par)
        elif (link := LINK.match(par)):
            name, url = link.groups()
            lay.p(f"<link href='{url}' color='#00685D'>{name}</link>",11.8,17.4,11,"V")
        elif i == 1 and not k:
            lay.p(par,12.4,17.2,7,"V",TEAL)
        else:
            paragraph(par,fs,lead=fs*1.52 if i in (4,6,8) or i==7 and 'When' in par else None)
        if i==1 and k==0:
            profiles()
    if i==3:
        margins()
    if i==7:
        gaps()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"CycleBoost    /    Robust Newton trees and label exchanges    /    Study 252",8,"V",MUTED)
    text(R,27,f"{i:02}   /   23",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Level-wide label exchanges, sharp rounding gaps and 18 binary TabArena tasks")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review252/preview.pdf"
        temp.parent.mkdir(exist_ok=True,parents=True)
        temp.write_bytes(blob)
        return
    if not all(complete):
        raise ValueError("Check page lengths")
    if sys.argv[1:]==["--build"]:
        OUT.parent.mkdir(exist_ok=True,parents=True)
        OUT.write_bytes(blob)
    elif sys.argv[1:] or OUT.read_bytes()!=blob:
        raise ValueError("Report changed or unexpected argument. Use --build to regenerate.")
    print("Verified", OUT)


if __name__=="__main__":
    build()
