"""Reproducible English technical report. Run from the repository root in a reporting venv."""
import csv
from io import BytesIO
from pathlib import Path
import sys
import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/pdf/LatticeStep.pdf"
for alias, filename in (("V","Vera"),("VB","VeraBd"),("VI","VeraIt"),("VBI","VeraBI")):
    pdfmetrics.registerFont(TTFont(alias,str(Path(reportlab.__file__).parent/"fonts"/(filename+".ttf"))))
pdfmetrics.registerFontFamily("V", normal="V", bold="VB", italic="VI", boldItalic="VBI")
W,H = A4
L,R = 52,W-52
C = R-L
INK,TEAL,BROWN,MUTED,LIGHT,FAINT = map(HexColor,
    ("#122D3F","#00685D","#A24A23","#456172","#C7D7D8","#ECF5F2"))
stream = BytesIO()
c = Canvas(stream,pagesize=A4,invariant=1,pageCompression=1)
c.setTitle("Averaging local split orders in gradient boosting")
c.setSubject("Curvature-weighted pure interactions and exact conditional averaging")
c.setAuthor("BoostPaths research draft")


def rows(tag,filename="means",**where):
    with (ROOT/f"results/{tag}/{filename}.csv").open(encoding="utf-8-sig",newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in where.items())]


def form(r,keys,decimals):
    return [f"{float(r[k]):.{d}f}" for k,d in zip(keys.split(),decimals,strict=True)]


def line(x,y,r,z,col=LIGHT,width=.6):
    c.setLineWidth(width)
    c.setStrokeColor(col)
    c.line(x,y,r,z)


def text(x,y,value,size=9,font="V",color=INK,align="left",limit=C):
    if pdfmetrics.stringWidth(value,font,size)>limit+.01:
        raise ValueError((page,value,limit,pdfmetrics.stringWidth(value,font,size)))
    c.setFillColor(color)
    c.setFont(font,size)
    {"left":c.drawString,"right":c.drawRightString,"mid":c.drawCentredString}[align](x,y,value)


def begin(n,topic,title):
    global y,page
    page=n
    c.bookmarkPage("p"+str(n))
    c.addOutlineEntry(title.replace("\n"," "),"p"+str(n))
    text(L,H-39,"BOOSTPATHS    /    RESEARCH DRAFT",8.3,"VB",TEAL)
    text(R,H-39,topic.upper(),8.3,"V",MUTED,"right")
    line(L,H-50,R,H-50,TEAL,1.05)
    y=H-86
    for part in title.split("\n"):
        text(L,y,part,21 if n==1 else 18.5,"VB")
        y-=28
    y+=10


def end():
    print(f"Page {page}, remaining column {y-54:.1f} pt")
    if y<48:
        raise ValueError((page,y))
    line(L,43,R,43)
    text(L,27,"Binary classification    /    CPU experiments    /    Study 231   /   LatticePathBoost",8,"V",MUTED)
    text(R,27,f"{page:02d}   /   08",8,"VB",TEAL,"right")
    c.showPage()


def p(value,size=11.65,lead=15.3,after=9,font="Times-Roman",color=INK):
    global y
    style=ParagraphStyle("body",fontName=font,fontSize=size,leading=lead,textColor=color,
                         alignment=TA_LEFT,splitLongWords=False)
    t = Paragraph(value,style)
    w,h = t.wrap(C,900)
    t.drawOn(c,L,y-h)
    y-=h+after


def note(value):
    p(value,8.35,11.8,11,"V",MUTED)


def h(value):
    global y
    y-=17
    text(L,y,value,12.2,"VB",TEAL)
    y-=9


def formula(s):
    global y
    y-=14
    text(W/2,y,s,10.4,"V",INK,"mid")
    y-=13


def table(head,data,widths,accent=(),height=19.5,fs=8.65):
    global y
    lengths = [C*w/sum(widths) for w in widths]
    for i,record in enumerate([head,*data]):
        emph = record[0] in accent
        c.setFillColor(INK if i==0 else FAINT if emph else HexColor("#FFFFFF"))
        c.rect(L,y-height,C,height,fill=1,stroke=0)
        x=L
        for j,(k,w) in enumerate(zip(record,lengths,strict=True)):
            text(x+6 if j==0 else x+w-6,y-height*.5-fs*.34,str(k),fs,
                 "VB" if emph or not i else "V",
                 HexColor("#FFFFFF") if not i else TEAL if emph else INK,"left" if not j else "right",w-11)
            x+=w
        y-=height
        if i:
            line(L,y,R,y)
    y-=7


LIBS = {"catboost":"CatBoost","lightgbm":"LightGBM","xgboost":"XGBoost"}
def one(tag,filename="means",**where):
    r, = rows(tag,filename,**where)
    return r


def dot(x,y,col):
    c.setFillColor(col)
    c.circle(x,y,3.8,stroke=0,fill=1)


def method_diagram():
    global y
    top = y-4
    for i,(tag,title,items) in enumerate((
        ("01   /   PROPOSE","Select up to six tests",["B1   B2   B3   B4   B5   B6","Greedy or joint search"]),
        ("02   /   INTEGRATE","Average local orders",["* 1 * 0 * *","729 partial assignments"]),
        ("03   /   COMPILE","Store one table",["0 1 1 0 1 0","At most 64 addresses"]))):
        w = (C-22)/3
        x = L+(w+11)*i
        c.setFillColor(FAINT if i==1 else HexColor("#EEF2F6"))
        c.roundRect(x,top-97,w,97,5,fill=1,stroke=0)
        text(x+9,top-17,tag,7.8,"VB",TEAL)
        text(x+9,top-34,title,10,"VB",INK,limit=w-14)
        text(x+w/2,top-61,items[0],10.5 if i==0 else 13.2,"V",BROWN,"mid",w-12)
        text(x+w/2,top-83,items[1],8.25,"V",MUTED,"mid",w-8)
        if i<2:
            line(x+w,top-49,x+w+11,top-49,TEAL,1.2)
            line(x+w+7,top-46,x+w+11,top-49,TEAL,1.2)
            line(x+w+7,top-52,x+w+11,top-49,TEAL,1.2)
    y = top-106


def corners():
    global y
    for i,(name,vals,score) in enumerate((
            ("Sequential cuts on bits 2 and 3",(-10.24,0.,0.,10.24),2*10.24**2/67),
            ("Joint cuts on bits 0 and 1",(64.,-64.,-64.,64.),4*64.**2/67))):
        x = L+i*(C+14)/2
        w = (C-14)/2
        text(x+w/2,y-13,name,9.35,"VB",INK,"mid",w)
        for j,val in enumerate(vals):
            u,v = x+(j%2)*(w/2),y-17-(j//2+1)*39
            c.setFillColor(TEAL if val>0 else BROWN if val<0 else FAINT)
            c.rect(u+1,v+1,w/2-2,37,fill=1,stroke=0)
            text(u+w/4,v+14,f"{val:+.2f}" if val else "0",12,"VB",
                 HexColor("#FFFFFF") if val else MUTED,"mid")
        text(x+w/2,y-110,f"Four-cell score    {score:.3f}",9.7,"VB",TEAL,"mid")
    y-=120


def introduction(result):
    begin(1,"Statistical learning    /    Technical report",
          "Averaging local split orders\nin gradient boosting")
    p("Pure interactions on a small set of selected thresholds",13,18,13,"V",TEAL)
    p("<b>Abstract.</b> A threshold that is uninformative at the root of a tree may be useful in one of its branches. We examine a boosting update that selects at most six threshold bits and then averages over the local order in which to use them. A node may stop, inspect a single bit or split on two bits with a single coefficient for their interaction. This last operation allocates four distinct subtrees while removing both main effects from the local update.")
    p("The negative gradient and curvature of binary log loss define a quadratic working problem. We integrate scalar Gaussian coefficients and all admissible prunings in a directed acyclic graph. We derive a conditional bound on the resulting update and store its mean in one decision table. The calculation is exact for fixed thresholds and curvature. The search for those thresholds remains adaptive.")
    method_diagram()
    note("Figure 1. An asterisk denotes an unassigned bit. Each partial assignment can be reached in multiple orders. Full bit strings index predictions after the training graph is discarded.")
    h("What can be tested")
    p("A balanced example separates the effect of searching for two thresholds jointly from the effect of averaging their order. A second test compares the dynamic program with exhaustive integration over all 349 structures on three fully occupied bits.")
    p(result)
    h("Scope")
    p("LatticePathBoost changes one trajectory of a six-path binary classifier. Its other paths include an additive initialization and multivariate decision tables. We report the changes to the complete ensemble, including its grouped predictions relative to a fixed reference row.")
    end()


def example():
    begin(2,"Construction    /    A controlled failure","When six greedy tests miss a pair")
    p("Consider all 256 configurations of eight independent signs, each repeated four times. Write a sign as s = 2b - 1 for a binary input b. Set the working curvature to 0.25 in every row. Let the negative gradient on that row be")
    formula("g = 0.25 s0 s1 + 0.02 (s2 + s3 + s4 + s5 + s6 + s7).")
    p("These are deterministic working statistics. They also arise as mean gradients at probability 0.5 under a Bernoulli model with success probability 0.5 + g. The six small effects are real. Each of the two interaction signs has zero marginal effect, even after conditioning on any subset of the six other signs.")
    h("Scoring the first four cells")
    p("For a partition, add G squared divided by H + 3 across cells, where G and H are the sums of gradients and curvatures. For either pair below each cell has 256 rows and H = 64. A greedy search first chooses a small main effect and then another. A joint comparison can find the two signs that matter together.")
    corners()
    note("Figure 2. Cell sums G. Rows and columns run from bit value zero to one. The scores are computed from identical rows with the same ridge penalty.")
    p("Induction gives the whole greedy sequence. As long as an unused small effect remains, it strictly improves the score over a balanced, marginally null split at the same depth. Reusing an already resolved bit cannot refine any leaf. With ties resolved by column order, the six selected indices are 2 through 7. The joint search starts with 0 and 1.")
    h("Proposal rule on real data")
    p("At each pair of levels the current greedy two-cut partition competes with crosses of up to eight shuffled columns. We use one central bin cut per column on even rounds and one random cut between the 20% and 80% positions of the bin index on odd rounds, rounded to an admissible boundary. A cross needs four occupied cells in at least one current parent.")
    p("The best winning cross gets one sweep of threshold refinement, holding the other cut fixed in turn. Each candidate is scored across the current parents. We repeat for at most three blocks. A bounded search can miss a good pair or select a spurious one.")
    note("Verification. The executable fixture in tests/test_lattice_search231.py checks both column sequences. The example verifies reachability of the pair. It does not estimate test risk.")
    end()


def contrast():
    begin(3,"Derivation    /    Local quadratic model","One coefficient for four children")
    p("Fix a node and its candidate split. Each child c has working statistics G(c) and H(c) with positive curvature. For probabilities p, a row contributes y - p and max{p(1 - p), 0.000001}. We use the weighted inner product of two prediction vectors, with these curvatures as weights.")
    h("Local purity")
    p("For a binary split set the signs to (+1, -1). For two bits in lexicographic cell order set the signs to (+1, -1, -1, +1). Write q(c) = sign(c) / H(c). Normalize q to a vector u of Euclidean length one in the two or four child coordinates.")
    p("<b>Proposition 1.</b> In the four-cell case this vector spans the weighted orthogonal complement of all functions of the form r(i) + t(j), where i and j are the two bit values.")
    p("<i>Proof.</i> Multiplication by H leaves the checkerboard of signs. Every row sum and column sum vanishes. The additive space has dimension three, with the common constant counted once. Four positive masses give a one-dimensional complement. If any cell is empty, the remaining cells admit every assignment through additive effects, so we omit this option.")
    p("For the one-bit option the same construction removes the common intercept. A descendant contrast is centered inside a region where every ancestor is constant. Contrasts in separate branches have disjoint support. All contrasts in one fixed tree are therefore mutually orthogonal in the curvature metric.")
    h("Conditional integral")
    p("Let t be the inner product of G with u and let J be the sum of H(c) times u(c)² over children. With coefficient b, working gain is bt - b²J/2. For precision r = 3 and power a = 0.5, integrate the exponential of a times this gain under a centered Gaussian of variance 1/r.")
    formula("V = 1 / (r + a J)                 m = a t V")
    formula("log B = [a t m - log(1 + a J / r)] / 2")
    p("Completing the square gives posterior mean m, variance V and integrated factor B. Orthogonality makes the product of these factors exact within a tree. The constant update a sum(G) / [r + a sum(H)] is common to every structure and can be added afterward.")
    h("What the coefficient describes")
    p("Purity refers to the current node, bits and weights. Descendants can have different predictions in all four cells. A sum of such terms across trees need not be orthogonal to the main effects of the original continuous variables. The final ensemble can also change the leaf values after validation weighting.")
    p("Without a prior, optimizing this scalar coefficient gives a gain of t²/(2J). Equivalently, the extra gain from fitting a full four-cell model instead of its best additive projection is")
    formula("[sum sign(c) G(c) / H(c)]²  /  [2 sum 1 / H(c)].")
    note("The joint proposal on page 2 uses a different, regularized four-cell score. The pure direction enters when we estimate the response on the selected bits.")
    end()


def dynamic_program():
    begin(4,"Algorithm    /    Conditional averaging","From many trees to a single lookup")
    p("A state records each bit as free, zero or one. A transition fixes one free bit or an unordered pair. Its two or four children are the corresponding partial assignments. Require positive curvature in every child. Nodes with no available transition stop with probability one.")
    p("Otherwise the prior stop probability is 0.35. When both transition families are possible, each has mass 0.325. When only binary splits are possible they have mass 0.65. Within each family divide mass equally among feasible transitions. Each child then draws its own structure independently.")
    h("Inside pass")
    p("For state s let Z(s) be the total integrated weight of its subtree, conditional on reaching it. Denote the transition prior by P(e), the stop mass by P(stop) and the set of children by C(e). In decreasing order of assigned bits compute")
    formula("W(e) = P(e) B(e) product of Z(c) over c in C(e)")
    formula("Z(s) = P(stop) + sum of W(e) over e available at s.")
    p("Use Z = 1 at forced stops and log-sum-exp for stability. Reuse a single value at a state reached in multiple orders. Distinct representations of the same predictor keep their prior mass. This is a distribution over trees.")
    h("Outside pass")
    p("Initialize reach at the root to one. In increasing order of assigned bits, send reach(s) W(e) / Z(s) to each child of e. Also add that mass times m(e) u(c) to a second accumulator at child c. A fixed state can occur at most once in any tree because branches at a split are disjoint. Thus incoming reach probabilities from different parents add.")
    p("For each complete address sum all increments on its matching partial assignments. A subset sum copies the free entry of each coordinate to both fixed entries in turn. Linearity of expectation gives the exact conditional mean update, including contributions along every order. The common constant is added once.")
    h("Size on a fully occupied cube")
    table(["Free bits d","0","1","2","3","4","5","6"],
          [["States","1","3","9","27","81","243","729"],
           ["Trees","1","2","10","349","547,205","1.65e12","1.76e25"]],
          [81,37,37,43,50,73,78,78],height=18.5)
    note("The number of trees is 1 + d T(d-1)^2 + choose(d,2) T(d-2)^4, omitting impossible terms. There are d times 3^(d-1) single-bit edges and choose(d,2) times 3^(d-2) pair edges before occupancy checks. The integral costs O(d² 3^d) time and storage after aggregation. Threshold search is additional.")
    p("At six bits these counts give 1,458 binary and 1,215 four-way transitions. A fully assigned address needs no further decision. Some cells have zero mass if tests share a physical column. They inherit the contributions of all compatible ancestors.")
    end()


def bound():
    begin(5,"Analysis    /    Fixed address map","What the averaged step guarantees")
    p("Write Q(v) = G·v - v'Hv / 2 for the quadratic gain on complete addresses. H is diagonal. Condition on the address map, curvature and prior. Let U be the random contrast predictor before adding the constant, Z the root integral, and v the mean of U under the tilted distribution. All statements on this page precede the final ensemble projection.")
    h("A gain bound for every supported structure")
    p("<b>Proposition 2.</b> The linear term G·v is at least v'Hv. For any admissible tree T with prior probability P(T), let v(T) be its conditional mean prediction, m(e) its conditional mean coefficients and J(e) their information terms. Define")
    formula("D(T) = r sum m(e)² / 2 + sum log(1 + a J(e) / r) / 2.")
    formula("a Q(v)  ≥  log Z  ≥  a Q(v(T)) - D(T) + log P(T).")
    p("<i>Proof.</i> Conditional on T, orthogonality and the scalar normal equations give G·v(T) = v(T)'Hv(T) + (r/a) sum m(e)². Take expectations over trees and apply Jensen's inequality to the quadratic norm. Hence even a rescaled update cv has nonnegative working gain for 0 to 2 inclusive. A common intercept is orthogonal and satisfies its own normal equation.")
    p("Write the joint posterior as the prior multiplied by exp(a Q(U)) / Z. The nonnegative relative entropy of posterior to prior is a E[Q(U)] - log Z. Concavity gives the left inequality. For the right inequality keep only T in the positive sum for Z and substitute the Gaussian factors. On that tree a Q(v(T)) - r sum m(e)² / 2 equals the sum of a t(e) m(e) / 2, which completes the bound.")
    h("An independent derivative check")
    p("On the occupied cells, differentiation of the same integral gives the gradient of log Z with respect to G equal to a v. The Jacobian of v equals a times the posterior covariance of U. The finite family of Gaussian integrals permits differentiation under the integral sign. This provides a numerical test of the outside pass using only inside values.")
    p("Central differences verify the gradient, symmetry and positive semidefiniteness to numerical tolerance through depth six. A separate dense integration enumerates all admissible structures up to three bits and constructs the normalized directions by singular value decomposition. It checks the mean, evidence, root choices and expected split counts.")
    h("Invariance and its limit")
    p("When all eligible orders are allowed, permuting selected bits induces a bijection of states and transitions preserving masses, priors and factors. The mean is equivariant under this permutation. Reordering the proposal search may change the selected set. Duplicating a bit can also change prior mass because the model counts distinct structures.")
    note("Scope. The bound compares structures on the same bits. It does not bound the cost of choosing those bits, imply monotonicity of the true test loss, or justify treating the selected tree as a Bayesian posterior for the original labels.")
    end()


NAMES = dict(LIBS,scaled="ScalePathBoost",smooth="MainEffectBoost",chain="Chain",order="Order",
             pure="Pure",joint="Joint")


def panel():
    begin(6,"Evaluation    /    108 previously inspected tasks","One replacement in a six-path ensemble")
    p("MainEffectBoost fits six sequences of routing tables. The fifth starts with smoothed univariate effects. We replaced the fourth, an axis path, and kept the other five fits shared before weighting and group correction. The four replacements use up to six bits, a step size of 0.16 and common rescaling if the maximum absolute step exceeds four.")
    p("Search uses half the inner training rows per round, capped at 24,576, with at most 24 sampled columns. All current training rows contribute to the integral. The validation loss curve determines each path length. A separate refit builds the selected number of tables on the combined training and validation rows.")
    p("<b>Chain</b> uses greedy bits and the first feasible binary split. <b>Order</b> averages all local binary orders. <b>Pure</b> also allows the four-child option of page 3. <b>Joint</b>, the prespecified primary variant, adds the competing search of page 2. Later gradients can differ even when the search procedure is unchanged.")
    h("Complete ensembles")
    names = ("joint","pure","order","chain","smooth","scaled",*LIBS)
    def row(k):
        losses = [one(231,panel=s,model=k)["logloss"] for s in ("develop","transfer")]
        return [NAMES[k],*(f"{float(v):.6f}" for v in losses),
                *form(one(231,panel="all",model=k),"logloss auc brier",(6,5,6))]
    table(["Method","Loss, 83","Loss, 25","Loss, 108","AUC","Brier"],[row(k) for k in names],
          [125,72,72,75,64,76],accent=["Joint"],height=17.8,fs=8.5)
    note("Table 1. Means across tasks, with two runs aggregated within each task. Lower is better for log loss and Brier. AUC is maximized. Both panels were inspected during previous work.")
    h("Joint minus comparator, paired by task")
    data = []
    for k in ("smooth","scaled",*LIBS,"pure","order","chain"):
        r = one(231,"effects",panel="all",metric="logloss",rival=k)
        delta,low,hi = [f"{float(r[v]):+.6f}" for v in ("delta","adjlow","adjhigh")]
        data.append([NAMES[k],delta,low,hi,r["less"],r["more"]])
    table(["Comparator","Mean","Lower","Upper","Wins","Losses"],data,
          [125,83,83,83,55,60],height=16.5,fs=8.3,accent=["MainEffectBoost","ScalePathBoost"])
    note("Table 2. Two-sided paired t intervals with Bonferroni correction for eight log-loss comparisons at family level 0.05. Wins and losses exclude absolute differences up to 1e-12. Against CatBoost the median difference is +0.000691. Against Pure it is near zero.")
    end()


def applications():
    begin(7,"Diagnostics    /    Structure and interpretation","Which change mattered?")
    paths = rows(231,"hierarchies")
    data = [[NAMES[r["model"]],*form(r,"weight rounds root root_pair splits pairs",(3,1,3,3,3,3))]
            for r in paths]
    table(["Path","Weight","Rounds","Root","Root pair","Splits","Pairs"],data,
          [71,66,68,64,76,63,59],height=19.5,accent=["Joint"])
    note("Table 3. Weight and rounds are means across 216 fits. Other columns pool all refitted tables on the changed path. Root columns are mean probabilities. Counts are conditional expectations per table, including the root. All refer to the working model before ensemble correction.")
    p("Joint replaced 3,978 greedy blocks across 68,251 trees. The joint proposal and the four-child update are different events. A pair can enter the integrated update even if both bits were selected greedily. The mean probability of a four-child root was 0.185.")
    p("Order alone increased mean loss by 0.000084 relative to Chain. Adding the pure interaction to Order reduced it by 0.000645, with 71 wins in 108 tasks. These two adjacent contrasts are descriptive. The extra search in Joint had no established advantage over Pure. The observed mean difference was +0.000023.")
    h("What a prediction explains")
    p("The table can be evaluated on any mixture of features from an observation and a fixed reference row. A physical column is replaced everywhere it appears. At most six distinct fields are involved per new table. We compute Shapley values for the reference game on these fields, optionally switching entire groups. Linearity combines the weighted table values after leaf correction.")
    p("Maximum logit reconstruction error across 216 Joint fits was below 3e-14. For one query and one reference per fit we also enumerated all coalitions when at most ten players changed. The 190 group checks and 176 column checks had maximum coordinate error below 1.1e-14.")
    h("A separate family of nine descriptive bounds")
    q = rows(231,"explanations")
    data = []
    for k,label in (("fraction90","Mass fraction"),("top3","Top-three overlap"),("mask_win","Masking")):
        values = {r["rival"]:float(r["high"]) for r in q if r["metric"]==k}
        data.append([label, *[f"{values[a]:+.5f}" for a in LIBS]])
    table(["Proxy","CatBoost","LightGBM","XGBoost"],data,[147,104,104,104],height=18.4)
    note("Table 4. Upper bounds on deterioration, signed so that positive is worse. Two-sided paired intervals use Bonferroni correction for nine comparisons. Each bound falls below the 0.03 margin. These diagnostics concern feature concentration, rank stability and response to masking. Human comprehension was not tested.")
    p("The shared comparison protocol measures the fraction of features accounting for 90% of absolute attribution mass, overlap of the top three features between fits and how often masking selected inputs changes the score more than masking random inputs. For Joint the respective means were 0.5631, 0.8915 and 0.6717. A lower value is better only for the first measure.")
    end()


def discussion():
    begin(8,"Context    /    Limits and references","What remains unresolved")
    p("Joint improved on two earlier BoostPaths ensembles in the prespecified contrasts. Its log loss was lower on average than that of the three libraries, but none of those three adjusted intervals excludes zero. CatBoost won 61 of 108 tasks against Joint and had the best mean ROC AUC. The largest gain against CatBoost occurred on lakecatch. Omitting that task in a sensitivity calculation changes the mean difference from -0.001939 to -0.001159.")
    p("The panel was used repeatedly for method development. The comparison reuses six fixed configurations per library and up to 768 boosting rounds. It does not equalize CPU time, memory, or hyperparameter search. Task sources may be related. The intervals describe this panel and do not account for adaptive reuse across studies. An independent panel with resource-matched tuning is required for a broader claim.")
    h("Relationship to earlier work")
    p("Boosted decision tables and joint pair screening motivate our search [1, 2]. Prior work already averages decision trees on partial assignments [3]. WARP averages recursive, locally ordered partitions using orthogonal coefficients [4]. On a binary grid its subblocks correspond to the same partial assignments. Purification and low-order functional decompositions also have direct precedents [5, 6].")
    p("The specific question here is whether curvature-weighted, one-coefficient four-child transitions help within a locally reordered boosting step. The present comparison does not separate the pure direction from the benefit of reaching four children at once. A useful additional control would permit three centered child coefficients at a matched prior cost.")
    h("Selected references")
    refs = [
        ("Lou and Obukhov (2017). BDT. Gradient boosted decision tables for high accuracy and scoring efficiency. KDD.","https://yinlou.github.io/papers/lou-kdd17.pdf"),
        ("Lou, Caruana, Gehrke and Hooker (2013). Accurate intelligible models with pairwise interactions. KDD.","https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf"),
        ("Nijssen (2008). Bayes optimal classification for decision trees. ICML.","https://icml.cc/Conferences/2008/papers/455.pdf"),
        ("Li and Ma. Learning asymmetric and local features in multi-dimensional data through wavelets with recursive partitioning. IEEE TPAMI.","https://arxiv.org/abs/1711.00789"),
        ("Lengerich et al. (2020). Purifying interaction effects with the functional ANOVA. AISTATS.","https://proceedings.mlr.press/v108/lengerich20a.html"),
        ("Hu, Chen and Nair (2022). Using model-based trees with boosting to fit low-order functional ANOVA models. arXiv.","https://arxiv.org/abs/2207.06950")]
    for i,(label,url) in enumerate(refs,1):
        p(f'<link color="#00685D" href="{url}">[{i}]  {label}</link>',8.6,11.9,4,"V")
    h("Reproduction")
    p("The release includes source code, a local protocol, the 216 paired jobs and all tables. The standard-library command below checks archived results. Refitting needs the original data caches and the pinned environment described in the reproduction guide.",10.7,14,6)
    formula("python -BS research/lattice231/verify.py")
    end()


introduction("On 108 previously examined tasks, the prespecified model obtained mean test log loss 0.434937. It improved on its two immediate predecessors in multiplicity-adjusted comparisons. Intervals against CatBoost, LightGBM and XGBoost all included zero. A version using greedy threshold selection with the same four-child update reached 0.434914. The controlled example and the application panel support different conclusions about the need for joint search.")
example()
contrast()
dynamic_program()
bound()
panel()
applications()
discussion()
c.save()
if sys.argv[1:]==["--build"]:
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_bytes(stream.getvalue())
elif sys.argv[1:] or OUT.read_bytes()!=stream.getvalue():
    raise ValueError("Report changed or unexpected argument. Use --build to regenerate.")
print("Verified", OUT)
