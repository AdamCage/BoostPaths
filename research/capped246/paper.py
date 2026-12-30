"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/RelayBoost.pdf"
PAGE = ("Opening question","Split search","Three increments","Compilation","Depth controls",
        "Attribution","Reference weights","Joint stability","Numerical bounds","Label sensitivity",
        "Data","Search procedure","Primary endpoint","Task results","Clock sensitivity",
        "Ablations","Interpretability","Joint results","Discussion","Prior work","Resources")
BODY_SIZE = (12.95,14.,14.,14.1,13.8,14.4,14.,14.45,14.,14.,
             13.45,13.55,13.,14.,12.2,13.55,13.95,13.5,14.6,14.3,12.7)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    n = len(rows[0])
    widths = [1.50]+[1.]*(n-1)
    if lay.page==11:
        widths = [1.15,1.05,1.,.9,.6,1.85]
    elif lay.page==13:
        widths = ([1.42,1.,.93,.93,.67,.67,.49] if rows[0][0]=="Method"
                  else [1.2,1.1,.42,.42,1.1,1.1,.78])
    elif lay.page==14:
        widths = [1.16]+[1.]*6
    elif lay.page==16:
        widths = [1.8,1.2,1.1,.65,.65]
    elif lay.page==18:
        widths = [1.6]+[1.]*(n-1)
    table(rows[0],rows[2:],widths,accent=("Flat","Relay","through","common_raw","preserve","mot"),
          height=19.8 if lay.page in (11,14,16) else 18.3 if lay.page in (13,15) else 21.5,fs=8.35)


def route():
    # A realized route with a two-bit gate and two later single-field jumps.
    y = lay.y-39
    for i,(tag,delta,col) in enumerate((
            ("Root","+0.10",INK),("Threshold","-0.18",INK),("First pair","+0.32",BROWN),
            ("Threshold","+0.12",TEAL),("Threshold","-0.04",TEAL))):
        x = L+46+i*102
        if i<4:
            line(x+6,y,x+96,y,INK,1.)
        c.setFillColor(col)
        c.circle(x,y,5,fill=1,stroke=0)
        text(x,y+15,tag,9.3,"VB",col,"mid")
        text(x,y-20,delta,9.3,"V",col,"mid")
    for x1,x2,phrase,col in ((L+4,L+190,"U = -0.08",INK),(L+207,L+293,"V = +0.32",BROWN),
                             (L+310,R-4,"W = +0.08",TEAL)):
        line(x1,y-29,x2,y-29,col,1.7)
        text((x1+x2)/2,y-44,phrase,9.1,"VB",col,"mid")
    lay.y = y-53
    lay.note("Figure 1. One illustrative path. A first pair adds 0.32 and selects a branch where ordinary thresholds add another 0.08. The total tree score is 0.32.")


def budget():
    import csv
    rows = list(csv.DictReader((ROOT/"results/246/paired.csv").open(encoding="utf-8")))
    y = lay.y-20
    keys = ("first","three","twelve","matched")
    for j,title in enumerate(("One trial","Three trials","Twelve trials","CPU cap")):
        x = L+124+101*j
        text(x,y+3,title,8.35,"VB",INK,"mid")
        line(x,y-57,x,y-5,MUTED,.65)
    for i,name in enumerate(("CatBoost","LightGBM","XGBoost")):
        yy = y-13-18*i
        text(L,yy-3,name,8.4,"VB",INK)
        for j,k in enumerate(keys):
            r = next(r for r in rows if r["scenario"]==k and r["left"]=="flat"
                     and r["right"]==name.lower())
            x = L+124+101*j
            d = float(r["delta"])*3700
            c.setFillColor(TEAL if d<0 else BROWN)
            c.rect(x+min(0,d),yy-3.7,abs(d),7.4,fill=1,stroke=0)
    lay.y = y-67
    lay.note("Figure 2. Mean log loss of Flat minus the library, on a common scale. Left of center favors Flat. Each rightward bar indicates a higher loss for Flat.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "What changes below the first\ntwo-field split?")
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
            lay.p(f"<link href='{url}' color='#00685D'>{name}</link>",11.15,15.95,9,"V")
        elif i == 1 and not k:
            lay.p(par,12.4,17.2,7,"V",TEAL)
        else:
            paragraph(par,fs)
        if i==1 and k==0:
            route()
    if i==15:
        budget()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"Entry and continuation    /    RelayBoost    /    Study 246",8,"V",MUTED)
    text(R,27,f"{i:02}   /   21",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Pair splits under matched CPU and sensitivity of signed feature rankings")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review246/preview.pdf"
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
