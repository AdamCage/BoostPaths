"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/TemplateBoost.pdf"
PAGE = ("Overview","Newton basis","Geometry","Optimization","Sharp bound",
        "Construction","Design","Protocol","Primary comparison","Source outcomes",
        "Influence","Ablations","Deployed rules","Price paths","Cost of tuning",
        "Clock sensitivity","Interaction Forests","First proposals","Grouped games","Interpretability","References")
BODY_SIZE = (14.2,14.4,14.25,14.45,14.45,13.65,14.45,14.3,14.35,14.35,
             14.15,14.3,14.4,14.1,13.65,13.9,14.5,14.1,14.4,14.1,14.3)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    n = len(rows[0])
    widths = [1.32]+[1.]*(n-1)
    if n==8:
        widths = [1.36,.96,1.34,1.34,.5,.5,.5,1.16] if lay.page!=13 else [1.35,1.22,1.,.88,1.,.92,1.,.93]
    if n==7:
        widths = [1.32]+[1.]*6
        if lay.page==11:
            widths = [1.22,.7,1.,1.,1.,1.,1.]
    if lay.page==6:
        widths = [1.14,.75,.75,.75,.75,1.35]
    table(rows[0],rows[2:],widths,accent=("TemplateBoost","common","template","edits2"),
          height={6:17.,9:18.,10:17.,11:18.,12:18.,15:17.5,16:17.2,17:18.,18:17.5,20:18.}.get(lay.page,19.5),fs=8.35)


def profiles():
    import csv
    rows = list(csv.DictReader((ROOT/"results/250/paired.csv").open(encoding="utf-8")))
    y = lay.y-30
    start = L+100
    step = (R-start-18)/25
    for i,(rival,label) in enumerate(zip(("catboost","lightgbm","xgboost"),
                                        ("CatBoost","LightGBM","XGBoost"))):
        t = y-32*i
        text(L,t-3,label,9.3,"VB",INK)
        for k,rule in enumerate(("first","cpu")):
            r, = [v for v in rows if (v["rep"],v["group"],v["rival"])==("all",rule,rival)]
            d = int(r["wins"])
            col = TEAL if k==0 else BROWN
            c.setFillColor(col)
            c.rect(start,t+2-11*k,d*step,7,fill=1,stroke=0)
            text(start+d*step+6,t+2-11*k,str(d),8.6,"VB",col)
    line(start+12.5*step,y+16,start+12.5*step,t-15,INK,.7)
    text(start+12.5*step,y+19,"Half",7.5,"V",MUTED,"mid")
    text(start,y+19,"One proposal",8,"VB",TEAL)
    text(start+79,y+19,"CPU limit",8,"VB",BROWN)
    lay.y = t-22
    lay.note("Figure 1. Sources won by the common rule out of 25. Paired bars show how often the first proposal wins and how often the CPU-limited search wins.")


def shapes():
    y = lay.y-20
    step = (R-L)/7
    for i,(mask,label) in enumerate(zip((1,2,4,8,6,12,10),("00","01","10","11","XOR","A","B"))):
        x = L+step*(i+.5)
        for r in range(2):
            for col in range(2):
                active = mask>>(2*r+col)&1
                c.setFillColor((TEAL if i<5 else BROWN) if active else MUTED)
                c.setFillAlpha(1. if active else .13)
                c.rect(x-18+19*col,y-19*r,17,17,fill=1,stroke=0)
                c.setFillAlpha(1.)
        text(x,y-32,label,8.5,"VB",TEAL if i<5 else BROWN,"mid")
    lay.y = y-42
    lay.note("Gate dictionary. Rows give the value of A, columns the value of B, starting with zero. Dark cells go to one child. Teal shapes can be templates. The two axes on the right are additional local choices.")


def trade():
    import csv
    rows = list(csv.DictReader((ROOT/"results/250/prices.csv").open(encoding="utf-8")))
    hist = [sum(int(v["pieces"])==i for v in rows) for i in range(1,1+max(int(v["pieces"]) for v in rows))]
    y = lay.y-105
    step = (R-L)/len(hist)
    for i,val in enumerate(hist):
        x = L+step*(i+.5)
        height = 87.*val/max(hist)
        w = min(25.,step*.67)
        c.setFillColor(TEAL)
        c.rect(x-w/2,y,w,height,fill=1,stroke=0)
        text(x,y-12,str(i+1),8.6,"V",MUTED,"mid")
        if val:
            text(x,y+height+4,str(val),8.4,"VB",TEAL,"mid")
    line(L,y,R,y,MUTED,.65)
    lay.y = y-20
    lay.note("Figure 2. Number of fixed levels by path length, counted across 75 fits. The horizontal axis gives the number of maximal affine pieces, including the final constant interval.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "TemplateBoost    /    Local edits\nto a shared Boolean split")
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
    if i==3:
        shapes()
    if i==14:
        trade()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"TemplateBoost    /    Boolean templates and exact penalty paths    /    Study 250",8,"V",MUTED)
    text(R,27,f"{i:02}   /   21",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("A sharp bound for the penalty path of a fixed level and a 25-source study")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review250/preview.pdf"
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
