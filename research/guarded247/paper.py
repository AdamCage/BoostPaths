"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/GuardBoost.pdf"
PAGE = ("Opening question","Local gates","Validation contrast","Optimization","Dual certificate",
        "Post hoc check","Grouped games","Reference transfer","First violation","Data",
        "Compute","Primary endpoint","Source results","Secondary family","Ablations",
        "Interpretability","Joint stability","Discussion","Research materials")
BODY_SIZE = (14.1,14.4,14.55,14.7,14.8,14.8,14.5,14.5,14.9,14.4,
             14.,14.2,14.,14.2,14.25,14.,14.8,14.4,14.1)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    n = len(rows[0])
    widths = [1.32]+[1.]*(n-1)
    if n==8:
        widths = ([1.22,.55,.44,.55,1.32,1.32,1.32,1.32] if lay.page==6
                  else [1.36,.96,1.34,1.34,.5,.5,.5,1.16])
    table(rows[0],rows[2:],widths,accent=("Flat","guard","preserve","roomcount"),
          height=18.7 if lay.page==13 else 19.3 if lay.page in (12,16) else 21.,fs=8.3)


def rays():
    # Analytic envelope of two possible worst exchanges in the 12-row example.
    x0,x1 = L+37,L+231
    y0 = lay.y-39
    for v in (-1,0,.5):
        h = y0+v*39
        line(x0,h,x1,h,MUTED,.4)
        text(x0-8,h-3,format(v,"g"),8.35,"V",MUTED,"right")
    for x,label in ((x0,"B"),((x0+x1)/2,"Half each"),(x1,"A")):
        y = y0+(.5 if x in (x0,x1) else -1.)*39
        if x!=x0:
            line(x,y,(x0+x1)/2 if x==x1 else x0,y0+(-39 if x==x1 else 19.5),TEAL,2.)
        c.setFillColor(TEAL if y<y0 else BROWN)
        c.circle(x,y,3.8,stroke=0,fill=1)
        text(x,y0-56,label,8.35,"VB",INK,"mid")
    for j,(label,desc,col) in enumerate((("Single direction","One exchange blocks either edge.",BROWN),
                                          ("Common direction","Splitting the weight permits a move.",TEAL))):
        text(x1+28,y0+14-42*j,label,9.3,"VB",col)
        text(x1+28,y0-1-42*j,desc,8.7,"V",INK)
    lay.y = y0-66
    lay.note("Figure 1. Directional derivative at the starting model, multiplied by 12, for the example on page 6. Only the negative portion admits a strict improvement.")


def trade():
    import csv
    rows = list(csv.DictReader((ROOT/"results/247/summary.csv").open(encoding="utf-8")))
    g = {r["rule"]:r for r in rows if r["rep"]=="all" and r["model"]=="flat"}
    y = lay.y-19
    for j,(title,x) in enumerate((("Mean loss reduction",L+80),("Test regressions in 72 splits",L+282))):
        text(x,y,title,8.5,"VB",INK)
        for i,k in enumerate(("best","stack","mean","guard","double")):
            v = y-16-15*i
            if not j:
                text(L,v-3,k,8.25,"VB",INK)
            d = -float(g[k]["delta"]) if not j else int(round(float(g[k]["hurt"])*72))
            w = d*(21200 if not j else 9.)
            c.setFillColor(TEAL if not j else BROWN)
            c.rect(x,v-3,w,6,fill=1,stroke=0)
            text(x+w+5,v-3,f"{d:.5f}" if not j else str(d),8.,"V",INK)
    lay.y = y-89
    lay.note("Figure 2. Validation policies on the same three Flat paths. Longer bars mean more average improvement on the left and more test regressions on the right.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "GuardBoost    /    Protecting a logit pool\nand pricing changes in its explanation")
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
            rays()
    if i==15:
        trade()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"GuardBoost    /    Robust logit mixtures    /    Study 247",8,"V",MUTED)
    text(R,27,f"{i:02}   /   19",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Paired validation label exchanges and joint stability of signed rankings")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review247/preview.pdf"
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
