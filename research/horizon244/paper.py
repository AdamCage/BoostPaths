"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/FixedBaseline.pdf"
PAGE = ("Opening question","Setup","Counterexample","Local sensitivity","Geometry",
        "Calibration","Direction test","Randomized search","Panel choice","Capacity",
        "Conservation","Verification","Experimental design","Prediction","Attribution",
        "Stability","Prior work","Literature")
BODY_SIZE = (12.95,13.3,13.45,12.4,13.35,13.45,13.45,12.55,13.3,
             13.25,13.55,13.1,13.0,12.3,12.3,12.0,12.85,11.8)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    widths = {3:[.65,1.3,1.,1.,1.,.75],12:[1.,1.,1.,1.9],13:[.95,1.,.9,.75,1.85],
              14:[1.22,1.,1.,1.,1.,1.],15:[1.1,1.,1.,1.,1.,1.],16:[1.2,1.,1.,1.,1.,1.]}[lay.page]
    table(rows[0],rows[2:],widths,accent=("2,048","Canopy","Select"),
          height=19,fs=8.5)


def figure():
    y = lay.y-12
    for i,(tag,value) in enumerate((("Initial",5.5),("Tie",5.),("Reversed",4.))):
        x = L+5+i*169
        text(x+71,y,tag,9.3,"VB",INK,"mid")
        for a,w,col in ((0,value,TEAL),(value,10-value,BROWN)):
            c.setFillColor(col)
            c.rect(x+14.2*a,y-36,14.2*w-.5,26,fill=1,stroke=0)
            c.setFillColorRGB(1.,1.,1.)
            c.setFont("VB",9.)
            c.drawCentredString(x+14.2*(a+w/2),y-26,str(w))
        text(x+71,y-52,("0%","25%","75%")[i]+" transferred",8.2,"V",MUTED,"mid")
    lay.y = y-62
    lay.note("Figure 1. Contributions of the first field (teal) and the second (brown) in Section 3. The prediction stays at 10 and the reference mean at zero. Only the mixture of reference rows changes.")


def hull():
    y = lay.y-16
    x = lambda v:L+102+135*v
    z = lambda h:y-96+23*h
    for u in (0,1,2):
        line(x(u),z(0),x(u),z(4))
        text(x(u),z(0)-14,str(u),8,"V",MUTED,"mid")
    for v in (0,1,2,3,4):
        line(x(0),z(v),x(2),z(v))
        text(x(0)-9,z(v)-2.5,str(v),8,"V",MUTED,"right")
    line(x(1),z(1),x(1),z(3),INK,1.5)
    line(x(0),z(2),x(2),z(4),TEAL,1.4)
    line(x(0),z(1.5),x(1),z(1),BROWN,1.4)
    line(x(1),z(1),x(2),z(3),BROWN,1.4)
    for u,v,col in ((0.,2,TEAL),(2.,4,TEAL),(0.,1.5,BROWN),(1.,1,BROWN),(2.,3,BROWN)):
        c.setFillColor(col)
        c.circle(x(u),z(v),2.7,stroke=0,fill=1)
    text(x(1)+9,z(2)-2,"gap = 2",8,"VB",INK)
    text(x(2)+7,z(4)-2,"Donors",8,"VB",TEAL)
    text(x(2)+7,z(3)-2,"Reserves",8,"VB",BROWN)
    text(x(0)-52,z(4)-2,"Margin",8,"V",MUTED,"mid")
    text(x(2)+7,z(0)-14,"Mean score",8,"V",MUTED)
    lay.y = y-118
    lay.note("Figure 2. At mean score 1 the donor mixture has margin 3 and the reserve knot has margin 1. The maximal decrease per unit of mass is 2. Transferring from the donor at score 2 to the knot at score 1 alone would violate calibration.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "Can the leading features change\nat a fixed Shapley baseline?")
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
        if i==4 and k==5:
            hull()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"Reference weights    /    CanopyBoost    /    Study 244",8,"V",MUTED)
    text(R,27,f"{i:02}   /   18",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Calibrated signed ranking guarantees for local explanations and a boosting comparison")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review244/preview.pdf"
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
