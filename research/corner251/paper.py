"""Typeset the manuscript and clickable references from theory.md."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.hinge241.paper import (INK, TEAL, MUTED, BROWN, L, R, c, text, line, table, begin,
                                      lay, paragraph, display, LINK)

OUT = ROOT / "output/pdf/CornerVote.pdf"
PAGE = ("Overview","Transfer rule","Covariance","Three candidates","Minimality","Margin","Many candidates",
        "Sharp bound","Log opinion pool","Building a tree","Training","Decision rule",
        "Primary results","Quality","By source","Sensitivity","Trial counts",
        "Tree structure","CPU and support","Selection rules","Decomposition",
        "Field contributions","Law sensitivity","Interpretability","Conclusions","References")
BODY_SIZE = (14.2,14.4,14.35,14.2,13.75,13.3,14.0,14.3,14.3,14.3,14.45,14.3,
             14.45,14.35,14.2,14.25,14.3,14.2,14.3,14.4,13.95,14.3,14.3,13.75,14.55,14.3)


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    n = len(rows[0])
    widths = [1.32]+[1.]*(n-1)
    if n==8:
        widths = [1.25,1.18,1.3,1.3,.54,.54,.54,1.12] if lay.page!=19 else [1.3,1.01,1.,.75,.72,.72,1.,.98]
    if n==7:
        widths = [1.17,.77,1.,1.,1.,1.,1.] if lay.page in (14,16,24) else [1.15]+[1.]*6
    if n==6:
        widths = [1.32,1.,1.,1.,1.,1.]
    if lay.page==16 and n==6:
        widths = [1.28,1.03,1.3,.55,1.3,.55]
    if lay.page==7:
        widths = [.85,1.24,1.,1.,1.]
    table(rows[0],rows[2:],widths,accent=("Corner","corner"),
          height={7:17.,13:19.,14:18.5,15:15.5,16:17.,17:18.,18:18.,19:18.,20:18.,21:18.,24:17.2}.get(lay.page,19.5),fs=8.35)


def profiles():
    import csv
    rows = list(csv.DictReader((ROOT/"results/251/paired.csv").open(encoding="utf-8")))
    y = lay.y-30
    start = L+100
    step = (R-start-18)/31
    for i,(rival,label) in enumerate(zip(("catboost","lightgbm","xgboost"),
                                        ("CatBoost","LightGBM","XGBoost"))):
        t = y-38*i
        text(L,t-7,label,9.3,"VB",INK)
        for k,rule in enumerate(("first","vote","direct")):
            r, = [v for v in rows if (v["rep"],v["group"],v["rival"])==("all",rule,rival)]
            d = int(r["wins"])
            col = (TEAL,BROWN,INK)[k]
            c.setFillColor(col)
            c.rect(start,t+2-9*k,d*step,6,fill=1,stroke=0)
            text(start+d*step+6,t+1-9*k,str(d),8.6,"VB",col)
    line(start+15.5*step,y+14,start+15.5*step,t-20,INK,.7)
    text(start+15.5*step,y+17,"Half",7.5,"V",MUTED,"mid")
    for dx,title,col in zip((0,43,83),("First","Vote","Direct"),(TEAL,BROWN,INK)):
        text(start+dx,y+17,title,8,"VB",col)
    lay.y = t-28
    lay.note("Figure 1. Sources won out of 31. First uses one configuration. Vote applies integration to both sides. Direct compares CornerVote to a single validation winner from each library.")


def margins():
    from research.corner251.separation import three
    y = lay.y-101
    step = (R-L)/5
    for idx,n in enumerate((5,10,50,500,5000)):
        row = three(n)
        x = L+step*(idx+.5)
        for side,key,col in ((-1,"ray",TEAL),(1,"dirichlet",BROWN)):
            val = row[key]
            h = val*77
            c.setFillColor(col)
            c.rect(x+side*15-13,y,26,h,fill=1,stroke=0)
            text(x+side*15,y+h+4,f"{val*100:.2f}",7.8,"VB",col,"mid")
        text(x,y-13,str(2*n),8.5,"V",MUTED,"mid")
    line(L,y,R,y,MUTED,.65)
    lay.y = y-20
    lay.note("Figure 2. Percent probability of selecting predictor zero against validation size in Theorem 1. Teal shows the transfer law. Brown shows the matched Dirichlet law.")


def switches():
    x,y = L+25,lay.y-110
    dx = R-x-10
    for u in (0.,.5,1.):
        pos = x+u*dx
        line(pos,y,pos,y+90,MUTED,.36)
        text(pos,y-12,str(u),8,"V",MUTED,"mid")
    for a in (1.75,2.,2.25):
        t = y+180*(a-1.75)
        text(x-6,t-2.5,f"{a:.2f}",8,"V",MUTED,"right")
    for a,b,col in ((2.,2.,TEAL),(2.25,1.75,BROWN)):
        y1,y2 = y+180*(a-1.75),y+180*(b-1.75)
        line(x,y1,x+dx,y2,col,.65)
        if a==2.:
            line(x,y1,x+dx*.5,y1,col,2.4)
        else:
            line(x+dx*.5,(y1+y2)/2,x+dx,y2,col,2.4)
    line(x,y,x+dx,y,MUTED,.35)
    text(x+14,y+35,"A wins",9,"VB",TEAL)
    text(x+dx-10,y+17,"B wins",9,"VB",BROWN,"right")
    lay.y = y-19
    lay.note("Figure 3. Weighted validation loss against transfer fraction on the first row. The bold segments give the minimum. The other three rows never change the winner.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "CornerVote    /    Integrating winners\nunder class-preserving transfers")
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
    if i==6:
        margins()
    if i==8:
        switches()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"CornerVote    /    Validation selection and field attribution    /    Study 251",8,"V",MUTED)
    text(R,27,f"{i:02}   /   26",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Selection probabilities, sharp bounds, exact field comparisons and a 31-source study")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review251/preview.pdf"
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
