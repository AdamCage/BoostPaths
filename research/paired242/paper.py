"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/TupleWeights.pdf"
PAGE = ("Opening example", "Ordered tuples", "Entropy certificates",
        "Duality", "Fluctuations", "Conditional expansion", "Active ceiling",
        "Numerical checks", "Uniform boundary", "Development study", "Predictions", "Diagnostics", "Literature")
BODY_SIZE = (12.45,12.55,12.45,12.6,12.45,12.,12.4,11.8,12.25,12.1,12.,12.,11.7)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    cols = len(rows[0])
    sizes = {2:[1.,4.7], 3:[1.6,1.,1.], 4:[1.05,1.,1.65,1.65],
             5:[.7,.8,1.2,1.4,1.25],6:[1.65,1.,1.,1.,1.,1.]}
    widths = sizes[cols]
    if lay.page in (11,12):
        widths = [1.73]+[1.]* (cols-1)
    table(rows[0],rows[2:],widths,accent=("4","Four","Hinge Four"),
          height=17.8 if lay.page in (8,11) else 20,fs=8.5)


def figure():
    y = lay.y-10
    for i, (name,a,b) in enumerate((
        ("A and B",0.,4.),("C",4.,-.55),("Averaged A and C",2.,1.725))):
        x = L+7+i*165
        text(x+69,y,name,9.0,"VB",TEAL,"mid")
        line(x+41,y-10,x+41,y-49,MUTED)
        for j,val in enumerate((a,b)):
            yy = y-24-j*20
            text(x,yy+1,"Case "+str(j+1),8.0,"V",MUTED)
            c.setFillColor(TEAL if val>=0 else BROWN)
            c.rect(x+41,yy,val*17,10,fill=1,stroke=0)
            text(x+47+17*max(val,0.),yy+1,f"{val:g}",8.2,"VB",INK)
    lay.y = y-60
    lay.note("Figure 1. Logits on two positive cases. Averaging A and C gives a positive margin on both.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "Entropy-constrained logit ensembles\nfrom finite tuples")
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
            lay.p(f"<link href='{url}' color='#00685D'>{name}</link>",9.0,12.25,4.7,"V")
        elif i == 1 and not k:
            lay.p(par,12.4,17.2,7,"V",TEAL)
        else:
            paragraph(par,fs)
        if i==1 and k==5:
            figure()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"Tuple weights    /    Finite ensembles    /    Study 242",8,"V",MUTED)
    text(R,27,f"{i:02}   /   13",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Finite ensemble weights, validation constraints and asymptotic corrections")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review242/preview.pdf"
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
