"""Typeset the English paper with ReportLab and vector mathematical notation."""
from functools import lru_cache
import re
from pathlib import Path
import sys

from matplotlib import rcParams
from matplotlib.path import Path as Vector
from matplotlib.textpath import TextPath
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.shift239 import paper as lay
from research.shift239.paper import (INK, TEAL, MUTED, BROWN, FAINT, LIGHT, L, R, C, W,
                                     c, text, line, table, begin)

rcParams["mathtext.fontset"] = "stix"
OUT = ROOT / "output/pdf/MovingThresholds.pdf"
PAGE = ("Opening example", "Variance components", "Sums and cancellations",
        "Reference games", "Orthogonal expansion", "Sharpness",
        "Learning algorithm", "Interaction audit", "Model comparison", "Literature")
LINK = re.compile(r"^\[([^\]]+)\]\(([^)]+)\)$")
BODY_SIZE = (12.65,12.6,12.0,12.4,12.7,12.7,12.5,12.4,12.05,11.8)


@lru_cache(maxsize=600)
def shape(expr, size):
    expr = expr.replace(r"\sqrt B", r"\sqrt{B}")
    art = TextPath((0,0), expr, size=size, usetex=False)
    box = art.get_extents()
    return art, box


def draw_math(art,x,y,col=INK):
    c.saveState()
    c.translate(x,y)
    c.setFillColor(col)
    path = c.beginPath()
    for points, op in art.iter_segments(curves=True):
        if op == Vector.MOVETO:
            path.moveTo(*points)
        elif op == Vector.LINETO:
            path.lineTo(*points)
        elif op == Vector.CURVE3:
            a,b,u,v = points
            path.curveTo((old_x+2*a)/3,(old_y+2*b)/3,(u+2*a)/3,(v+2*b)/3,u,v)
        elif op == Vector.CURVE4:
            path.curveTo(*points)
        elif op == Vector.CLOSEPOLY:
            path.close()
        if op != Vector.CLOSEPOLY:
            old_x, old_y = points[-2:]
    c.drawPath(path,stroke=0,fill=1,fillMode=1)
    c.restoreState()


def display(par):
    eq = "$"+par[2:-2].strip().replace("\n"," ")+"$"
    size = 14.2
    for _ in range(3):
        art, box = shape(eq, size)
        if box.width <= C-4:
            break
        size *= (C-6)/box.width
    if box.width > C or size < 10:
        raise ValueError((lay.page,size,eq))
    lay.y -= 2
    draw_math(art,W/2-box.width/2-box.x0,lay.y-box.y1,INK)
    lay.y -= box.height+12


def paragraph(par, fs, lead=None, gap=9):
    tokens = re.findall(r"\$[^$]+\$|\s+|[^\s$]+",par)
    shift = lead or (fs*1.345)
    x, blank = L, 0.
    font = "Times-Roman"
    y = lay.y-fs
    for token in tokens:
        if token.isspace():
            blank = fs*.255
            continue
        math = token.startswith("$")
        if math:
            art, box = shape(token,fs*1.025)
            span = box.width+1.6
        else:
            span = pdfmetrics.stringWidth(token,font,fs)
        if x+blank+span > R and blank:
            y -= shift
            x, blank = L, 0.
        x += blank
        if x+span > R+5:
            raise ValueError((lay.page,"paragraph overrun",token,x+span-R))
        if math:
            draw_math(art,x-box.x0+.8,y)
        else:
            text(x,y,token,fs,font)
        x += span
        blank = 0.
    lay.y = y-(shift-fs)-gap


def data_grid(par):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in par.splitlines()]
    cols = len(rows[0])
    sizes = {3:[1.2,1.3,1.2],5:[1.1,1,1,1,1.1],
             7:[1.95,1.1,1.,1.,1.,1.16,1.05]}
    if lay.page == 9:
        widths = [1.50]+[1.]* (cols-1)
    else:
        widths = sizes[cols]
    table(rows[0],rows[2:],widths,accent=("1","4","Hinge","Jannis"),
          height=17.6 if lay.page == 9 else 20,fs=8.5)


def figure():
    # Identical six cells, a reversed cut, and their sum.
    y = lay.y-4
    for i, (name,cells) in enumerate((
        ("Original",((0,1,1),(0,0,1))), ("Reversed",((0,0,1),(0,1,1))),
        ("Sum",((0,1,2),(0,1,2))))):
        x = L+12+i*166
        text(x+69,y,name,9.5,"VB",TEAL,"mid")
        for a,row in enumerate(cells):
            text(x+5,y-25-24*a,f"{a}",8.2,"V",MUTED,"right")
            for k,val in enumerate(row):
                xx, yy = x+11+39*k,y-34-24*a
                c.setFillColor([FAINT,TEAL,INK][val])
                c.rect(xx,yy,37,22,fill=1,stroke=0)
                text(xx+18.5,yy+7,str(val),9.2,"VB",INK if val==0 else HexColor("#ffffff"),"mid")
                if not a:
                    text(xx+18.5,y-69,str(k),8.2,"V",MUTED,"mid")
    lay.y = y-77
    lay.note("Figure 1. Rows index X, columns index Y. The two score tables on the left both involve X. "
             "The rows of their sum are identical.")


def page(i,section):
    heading, body = section.strip().split("\n",1)
    begin(i,PAGE[i-1],heading if i > 1 else "How much interaction does\\na moving split force?".replace("\\n","\n"))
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
        if i==3 and k==2:
            figure()
    print(f"Page {i:02} free height {lay.y-51:.1f}")
    line(L,43,R,43)
    text(L,27,"Moving thresholds    /    Interaction and attribution    /    Study 241",8,"V",MUTED)
    text(R,27,f"{i:02}   /   10",8,"VB",TEAL,"right")
    c.showPage()
    return lay.y >= 51


def build():
    source = Path(__file__).with_name("theory.md").read_text(encoding="utf-8")
    title, *sections = source.split("\n## ")
    c.setTitle(title.strip("# \n"))
    c.setSubject("Sharp bounds for two-field interactions and exact Shapley values with finite references")
    c.setAuthor("BoostPaths research draft")
    if len(sections)!=len(PAGE):
        raise ValueError("Unexpected section count")
    complete = [page(i,s) for i,s in enumerate(sections,1)]
    c.save()
    blob = lay.stream.getvalue()
    if sys.argv[1:]==["--preview"]:
        temp = ROOT/"tmp/pdfs/review241/preview.pdf"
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
