"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/BinarySplits.pdf"
PAGE = ("Opening example", "Newton scores", "Ordered masses", "Unknown mean",
        "Log odds", "Constrained grid", "Absolute dispersion", "Sharpness", "Boosting algorithm",
        "Implementation", "Node audit", "Study protocol", "Prediction",
        "Sensitivity", "Attribution", "Literature")
BODY_SIZE = (12.45,12.55,12.3,12.3,12.1,12.15,12.35,12.3,12.25,12.1,12.3,12.25,12.35,12.2,12.3,11.8)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    widths = {8:[1.2,.9,1.3,1.6],11:[1.25,1.,1.,1.3,1.3],12:[1.1,1.,1.,.85,1.8],
              13:[1.35,1.,1.,1.,1.],15:[1.3,1.,1.,1.4,1.]}[lay.page]
    table(rows[0],rows[2:],widths,accent=("0.10","Canopy","Total"),
          height=19,fs=8.6)


def figure():
    y = lay.y-10
    for j,(label,mask) in enumerate((("Single threshold",12),("One corner",8),("Opposite corners",6))):
        x = L+32+j*165
        text(x+50,y,label,9,"VB",INK,"mid")
        for bit in range(4):
            a,b = divmod(bit,2)
            v = (mask>>bit)&1
            color = TEAL if v else BROWN
            xx,yy = x+b*51,y-41-32*a
            c.setFillColor(color)
            c.rect(xx,yy,49,30,fill=1,stroke=0)
            c.setFillColorRGB(1.,1.,1.)
            c.setFont("VB",11)
            c.drawCentredString(xx+24.5,yy+11,str(v))
    lay.y = y-86
    lay.note("Figure 1. Three ways to route four cells. Each number identifies the next child. "
             "One test indexes rows and the other indexes columns. Across all orientations there are seven distinct partitions.")


def mass_grid():
    from research.canopy243.envelope import sharp
    _,masses,_ = sharp(10,.06)
    y = lay.y-30
    x = L
    for mass in masses:
        width = mass*(R-L)
        c.setFillColor(BROWN if mass<.060001 else TEAL)
        c.rect(x,y,width-1,20,fill=1,stroke=0)
        c.setFillColorRGB(1.,1.,1.)
        c.setFont("VB",8.)
        c.drawCentredString(x+width/2,y+7,f"{100*mass:.1f}")
        x += width
    lay.y = y-8
    lay.note("Figure 2. Optimal cell masses in percent for ten cells, zero ridge and a six percent floor. "
             "Two cells at each edge reach the floor. The six remaining intervals have equal widths in log odds.")


def intervals():
    import csv
    with (ROOT/"results/243/paired.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = {"axis":"Axis","catboost":"CatBoost","lightgbm":"LightGBM","xgboost":"XGBoost"}
    x = lambda v: L+132+(v+8.5)*(R-L-202)/10.
    y = lay.y-10
    for tick in range(-8,2,2):
        col = INK if tick==0 else lay.LIGHT
        line(x(tick),y-6,x(tick),y-193,col)
        text(x(tick),y,str(tick),7.8,"VB",MUTED,"mid")
    text(L,y,"Canopy minus",8,"VB",MUTED)
    text(R,y,"Mean",8,"VB",MUTED,"right")
    for j,item in enumerate(rows):
        yy = y-19-14.4*j-5*(j//4)
        v,lo,hi = [float(item[key])*1000 for key in ("delta","adjlow","adjhigh")]
        col = TEAL if hi<0 else MUTED
        if j%4==0:
            text(L,yy-2,item["task"].upper(),8.2,"VB",INK)
        text(L+48,yy-2,labels[item["rival"]],8.3,"V",INK)
        line(x(lo),yy,x(hi),yy,col,1.25)
        for u in (lo,hi):
            line(x(u),yy-2.6,x(u),yy+2.6,col,1)
        c.setFillColor(col)
        c.circle(x(v),yy,2.4,stroke=0,fill=1)
        text(R,yy-2,format(v,"+.3f"),8.2,"VB",col,"right")
    lay.y = y-205
    lay.note("Figure 3. Test log loss differences multiplied by 1,000 with adjusted intervals. "
             "Negative values favor Canopy. Teal marks intervals that exclude zero.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "What can a binary split hide?\nSharp bounds for regularized tree nodes")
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
        if i==1 and k==3:
            figure()
        if i==14 and k==3:
            intervals()
    if i==6:
        mass_grid()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"Binary splits    /    CanopyBoost    /    Study 243",8,"V",MUTED)
    text(R,27,f"{i:02}   /   16",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Sharp mass-constrained bounds on binary split scores and a study of local Boolean gates")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review243/preview.pdf"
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
