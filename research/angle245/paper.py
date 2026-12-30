"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/GateAngles.pdf"
PAGE = ("Opening question","Newton step","Partition angles","Residual charge","Shared geometry",
        "Axis selection","Dual certificate","Failure case","Conditional null","Path counting","Dependence bounds",
        "Exact comparison","Matched pairs","Training","Evaluation","Attribution","Prediction",
        "Ablations","Transfer","Stability","Prior work","References")
BODY_SIZE = (12.7,13.4,13.25,12.85,13.2,13.45,12.85,13.05,13.15,12.8,13.15,
             12.8,12.55,13.3,12.45,12.95,12.3,12.2,12.25,12.3,13.2,11.8)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    widths = {12:[1.2,1.,1.],15:[.7,.8,.8,.65,2.4],17:[1.1,1.,1.,1.,1.,1.],
              18:[1.1,1.,1.,1.,1.,1.],19:[1.1,1.,1.,1.,1.],20:[1.2,1.,1.,1.,1.,1.]}[lay.page]
    if lay.page==18 and len(rows[0])==5:
        widths = [1.1,1.,1.,1.,1.]
    table(rows[0],rows[2:],widths,accent=("Angle","Anchor","E"),
          height=19,fs=8.5)


def gates():
    y = lay.y-8
    for i,(tag,code) in enumerate((("Axis",12),("Corner",8),("Diagonal",6))):
        x = L+37+i*165
        for a in range(2):
            for b in range(2):
                c.setFillColor(TEAL if code & (1<<(2*a+b)) else BROWN)
                c.rect(x+45*a,y-49+25*b,43,23,stroke=0,fill=1)
        text(x+44,y-63,tag,9.3,"VB",INK,"mid")
    lay.y = y-74
    lay.note("Figure 1. Two thresholds yield four cells. Color gives the child. Each of the two branches can continue below any of these gates.")


def curves(markers):
    from math import cos,sin,pi,log
    from fractions import Fraction
    y = lay.y-16
    if markers:
        from research.angle245.examples import root
        ns = [16*2**j for j in range(8)]
        score = lambda n:float(root.paired_markers(n,round(Fraction(3*n,10)),n-round(Fraction(3*n,10)),
                                                   True,l2=3,min_leaf=min(n-1,16))[0])
        series = (("Angle",[score(n) for n in ns],TEAL),
                  ("Price",[2*log(5*n) for n in ns],BROWN))
        labels = list(map(str,ns))
        ticks = [0,20,40,60,80]
        axis = "Number of pairs"
    else:
        series = (("Residual",[1.]*91,BROWN),("Angle",[sin(j*pi/180) for j in range(91)],TEAL))
        labels = ["0","15","30","45","60","75","90"]
        ticks = [0,.25,.5,.75,1.]
        axis = "Acute angle in degrees"
    h = 88
    x = lambda v:L+44+364*v
    z = lambda hgt:y-h+h*hgt/ticks[-1]
    for v in ticks:
        line(x(0),z(v),x(1),z(v))
        text(x(0)-7,z(v)-2.5,str(v),8,"V",MUTED,"right")
    for j,k in enumerate(labels):
        text(x(j/(len(labels)-1)),z(0)-13,k,8,"V",MUTED,"mid")
    for name,values,col in series:
        coords = [(x(j/(len(values)-1)),z(value)) for j,value in enumerate(values)]
        for (u,v),(a,b) in zip(coords,coords[1:]):
            line(u,v,a,b,col,1.6)
        c.setFillColor(col)
        c.setStrokeColor(col)
        if markers:
            for u,v in coords:
                c.circle(u,v,2.3,stroke=0,fill=1)
        elif name=="Residual":
            c.setFillColorRGB(1.,1.,1.)
            c.circle(x(0),z(1.),2.5,stroke=1,fill=1)
        offset = 0 if markers else (6 if name=="Residual" else -6)
        text(x(1)+8,z(values[-1])+offset-2.5,name,8.5,"VB",col)
    text(x(.5),z(0)-28,axis,8.5,"V",INK,"mid")
    lay.y = y-h-37
    if markers:
        lay.note("Figure 3. Angular score for the best gate after a reversal, compared with the price. Success counts are 30 percent of N rounded to an integer and its complement. Ridge equals 3.")
    else:
        lay.note("Figure 2. Multipliers divided by common shrinkage. For any positive angle, the residual price protects against an arbitrary signal on the anchor. At zero both prices vanish.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "When should a threshold give way\nto a two-feature split?")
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
            lay.p(f"<link href='{url}' color='#00685D'>{name}</link>",10.25,14.55,7,"V")
        elif i == 1 and not k:
            lay.p(par,12.4,17.2,7,"V",TEAL)
        else:
            paragraph(par,fs)
        if i==1 and k==0:
            gates()
    if i in (4,13):
        curves(i==13)
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"Gate selection    /    AngleBoost    /    Study 245",8,"V",MUTED)
    text(R,27,f"{i:02}   /   22",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Regularized jumps, conditional gate selection and a tabular classification study")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review245/preview.pdf"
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
