"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/SharedBoost.pdf"
PAGE = ("Overview","Newton basis","Adoption","Root search","Protocol",
        "Timing theorem","Data and inference","Primary results","Source outcomes","Influence",
        "Cost of tuning","Error profiles","A witness","Ablations","Deployed rules",
        "Grouped games","Interpretability","Stress tests","Exploratory results","References")
BODY_SIZE = (14.2,14.4,14.35,14.5,14.5,13.7,14.4,14.25,14.2,14.1,
             13.65,14.1,13.85,14.5,14.4,14.15,14.2,14.2,14.15,14.3)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    n = len(rows[0])
    widths = [1.32]+[1.]*(n-1)
    if n==8:
        widths = [1.36,.96,1.34,1.34,.5,.5,.5,1.16]
    if n==7:
        widths = [1.4]+[1.]*6
        if lay.page==18:
            widths = [1.4,1.02,1.15,1.15,1.15,.84,.9]
        if lay.page==19:
            widths = [1.16,1.2,1.16,.83,1.16,.95,.97]
    table(rows[0],rows[2:],widths,accent=("SharedBoost","common","gasstim","windmake"),
          height=18.4 if lay.page in (9,10,11,17,18) else 20.5,fs=8.35)


def profiles():
    import csv
    rows = list(csv.DictReader((ROOT/"results/249/paired.csv").open(encoding="utf-8")))
    y = lay.y-30
    start = L+100
    step = (R-start-18)/22
    for i,(rival,label) in enumerate(zip(("catboost","lightgbm","xgboost"),
                                        ("CatBoost","LightGBM","XGBoost"))):
        t = y-32*i
        text(L,t-3,label,9.3,"VB",INK)
        for k,rule in enumerate(("first","cpu")):
            r, = [v for v in rows if (v["rep"],v["rule"],v["rival"])==("all",rule,rival)]
            d = int(r["wins"])
            col = TEAL if k==0 else BROWN
            c.setFillColor(col)
            c.rect(start,t+2-11*k,d*step,7,fill=1,stroke=0)
            text(start+d*step+6,t+2-11*k,str(d),8.6,"VB",col)
    line(start+11*step,y+16,start+11*step,t-15,INK,.7)
    text(start+11*step,y+19,"Half",7.5,"V",MUTED,"mid")
    text(start,y+19,"One proposal",8,"VB",TEAL)
    text(start+86,y+19,"CPU limit",8,"VB",BROWN)
    lay.y = t-22
    lay.note("Figure 1. Sources won by the shared-axis estimator out of 22. Paired bars show how often the first proposal wins and how often the CPU-limited search wins.")


def trade():
    y = lay.y-20
    a,b = L+74,R-45
    for i,(label,col,v,op) in enumerate((("Limit",TEAL,4.28125,-1),("Slot 4",BROWN,3.765625,1))):
        x1 = y-95+125*(v-3.6)
        x2 = y-95+125*(v*(1+op*.1)-3.6)
        line(a,x1,b,x2,col,1.7)
        text(a-5,x1-3,f"{label}  {v:.3f}",8.3,"VB",col,"right")
        text(b+6,x2-3,f"{v*(1+op*.1):.3f}",8.3,"VB",col)
    for e in (0.,33/515,.1):
        x = a+(b-a)*10*e
        line(x,y-95,x,y-95+125*(4.28125*(1-e)-3.6),MUTED,.45)
        text(x,y-108,f"{100*e:.2f}%",8.5,"V",MUTED,"mid")
    lay.y = y-120
    lay.note("Figure 2. A feasible change on gasstim. The four-proposal cost rises while the CPU cap falls. The fourth proposal still fits at the crossing. Vertical scale in seconds, horizontal scale in relative clock error.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "SharedBoost    /    One test per level\nand a common search budget")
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
            paragraph(par,fs)
        if i==1 and k==0:
            profiles()
    if i==13:
        trade()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"SharedBoost    /    Boolean splits and timing sensitivity    /    Study 249",8,"V",MUTED)
    text(R,27,f"{i:02}   /   20",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("A shared Boolean replacement and finite search under uncertain clocks")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review249/preview.pdf"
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
