"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/PooledBoost.pdf"
PAGE = ("Opening question","Newton columns","Local rules","Membership","Sensitivity",
        "Algorithm","Parametric optimization","Development","External design","Primary endpoint",
        "Source results","Efficiency","Secondary family","Ablations","Topology","Fixed levels",
        "Grouped games","Interpretability","Exploratory results","Discussion","Research materials")
BODY_SIZE = (14.2,14.4,14.35,14.5,14.5,14.15,14.4,14.25,14.55,14.4,
             14.3,14.25,14.1,14.15,14.4,14.,14.2,14.,14.35,14.35,14.1)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    n = len(rows[0])
    widths = [1.32]+[1.]*(n-1)
    if n==8:
        widths = [1.36,.96,1.34,1.34,.5,.5,.5,1.16]
    if n==7:
        widths = [1.67,.66,1.14,.91,.96,.96,.66]
    table(rows[0],rows[2:],widths,accent=("PooledBoost","joint","brandpick","thaivideo",
          "axis" if lay.page==14 else "shared","sparse_slow"),
          height=18.7 if lay.page in (11,12,18) else 20.5,fs=8.35)


def profiles():
    # Three parents. Equal outside scores are already subtracted.
    x0,x1 = L+16,L+253
    base = lay.y-89
    line(x0,base,x1,base,MUTED,.4)
    for t in range(-2,3):
        x = x0+(x1-x0)*(t+2)/4.
        text(x,base-12,str(t),8.25,"V",MUTED,"mid")
    for j,col in enumerate((BROWN,TEAL)):
        last = None
        for i in range(241):
            t = i/60.-2.
            v = (max(0.,2.-3.*(t+1.)**2) if not j else
                 sum(max(0.,1.5-3.*(t-u)**2) for u in (.55,.95)))
            point = (x0+(x1-x0)*i/240.,base+v*27)
            if last is not None and (v>0 or last[1]>base):
                line(*last,*point,col,1.9)
            last = point
    for j,(top,bottom,col) in enumerate((("One parent","Excess 2.00 at -1.00",BROWN),
                                          ("Two parents","Excess 2.76 at 0.75",TEAL))):
        text(x1+25,base+56-39*j,top,9.3,"VB",col)
        text(x1+25,base+41-39*j,bottom,8.85,"V",INK)
    lay.y = base-23
    lay.note("Figure 1. Excess over local choices as a function of the common jump. Two weaker but compatible parent preferences beat the isolated peak. Constructed example.")


def trade():
    import csv
    rows = list(csv.DictReader((ROOT/"results/248/frontiers.csv").open(encoding="utf-8")))
    y = lay.y-20
    for i,(k,label) in enumerate((("zero","Zero"),("half","Half"),("nominal","Nominal"),("double","Double"))):
        v = y-16*i
        text(L,v-3,label,8.7,"VB",INK)
        d = sum(int(r[k]) for r in rows)
        w = d*.81
        c.setFillColor(TEAL if i==2 else MUTED)
        c.rect(L+75,v-3,w,6,fill=1,stroke=0)
        text(L+82+w,v-3,str(d),8.5,"VB",INK)
    lay.y = y-59
    lay.note("Figure 2. Local rules among 408 parents as the exception price varies relative to its fitted value. At zero the tie convention favors the local option.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "PooledBoost    /    Selecting who shares\na split in Newton tree boosting")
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
    if i==16:
        trade()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"PooledBoost    /    Thresholds and local alternatives    /    Study 248",8,"V",MUTED)
    text(R,27,f"{i:02}   /   21",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Selective pooling of signed Newton jumps, with endogenous outside options")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review248/preview.pdf"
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
