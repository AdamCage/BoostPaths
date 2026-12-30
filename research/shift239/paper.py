"""Reproducible English technical report. Run from the repository root in a reporting venv."""
import csv
import json
from math import exp, log1p
from statistics import median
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
OUT = ROOT / "output/pdf/AnchoredLeaves.pdf"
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
c.setTitle("Anchored leaf refinement in context-dependent boosting")
c.setSubject("Local guarantees, model structure and transfer across held-out blocks")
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
    text(L,27,"Binary classification    /    Studies 237 to 239    /    RefitPathBoost",8,"V",MUTED)
    text(R,27,f"{page:02d}   /   09",8,"VB",TEAL,"right")
    c.showPage()


def p(value,size=12.1,lead=16.5,after=9,font="Times-Roman",color=INK):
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
    text(W/2,y,s.replace("^2","²").replace("<=","≤"),10.7,"V",INK,"mid")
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


MODELS = {"shrink":"Refined", "axis":"Original", **LIBS}
TASKS = {"jannis":"Jannis", "fires":"CanadaFiresD", "trees":"aztrees3"}


def summary(transfer, wins, paid, leader):
    begin(1,"Methods and evaluation","Anchored leaf refinement in\ncontext-dependent boosting")
    p("A logit update can improve the fit at full strength and harm it at the actual "
      "learning rate. We characterize when this reversal occurs and test whether "
      "the resulting refinement generalizes to new data.",12.5,17,14,"V",TEAL)
    h("Abstract")
    p("We study two decisions in binary gradient boosting. The first is where to branch. "
      "A candidate can partition a two-feature grid into disconnected regions and choose "
      "different features below each branch. The second is how far to move the leaf values "
      "after averaging over possible split orders. For the latter, we center a logistic "
      "optimization problem on the estimated leaf, then test the proposed value at its final "
      "learning rate. We prove a residual bound and a single-crossing result for the loss difference. "
      "A decomposition by branch preserves exact contributions to the logit for a fixed reference.")
    p("On 108 previously used tasks, the two-feature root did little beyond a single-feature "
      "root with different descendants. Refining two other paths improved log loss on all seven "
      "large tasks whose earlier models often exhausted the search horizon. Across the 108 "
      "tasks it increased mean loss by 0.000674. All eleven adjusted intervals covered zero. "
      f"On three additional sources, refinement improved {transfer} of 3 source means "
      f"and won {wins} of 9 comparisons with library ensembles. The libraries reached "
      f"{paid} of 51 CPU targets. {leader} had the lowest mean loss on this external panel.")
    h("Questions and comparisons")
    table(["Decision","Controlled change","Evaluation"],
          [["Root rule","Shared, separate or joint","108 familiar tasks"],
           ["Leaf estimate","Rate, iterations, mixing","Same 108 tasks"],
           ["Transfer","Original vs. refined","17 held-out blocks"]],
          [116,213,160], height=22)
    p("We treat the first two comparisons as development evidence. Their test results "
      "guided the choice of baseline and the definition of the subset near the search limit. "
      "We froze the third protocol locally before the new fits. It compares two complete "
      "classifiers with an identical single-feature root policy on the context path. "
      "It cannot settle whether the joint root helps on new sources.")
    h("Scope")
    p("We study binary classification on numerical representations of tables. The estimand is the mean "
      "of per-source log losses. Our guarantees concern a single proposal or a fixed "
      "fitted model. We find no basis for a general claim of superiority or for a "
      "claim about how well people understand the explanations.")
    note("Research manuscript for technical review. The last page links the primary sources, proofs, "
         "implementation and frozen experiments. No peer review or venue acceptance is implied.")
    end()


def root():
    begin(2,"Structure","1   Choosing a branch from two features")
    p("A balanced XOR can have no marginal signal for either input. To test whether a "
      "joint decision helps when the next split may depend on the result, Study 237 "
      "gave a two-feature rule a chance to replace the first threshold on one boosting path.")
    h("Proposition 1. A fixed grid needs at most 15 cuts")
    p("Fix a 4 by 4 grid and the rows used to propose a split. For each occupied cell c, "
      "sum negative gradients and positive curvatures to obtain G<sub>c</sub> and H<sub>c</sub>. "
      "A map partitions the cells into U and V. Sums over each branch use the same subscripts. "
      "With ridge penalty k &gt; 0 per fitted value, the optimized quadratic score is [1]")
    formula("S = G(U)^2 / [H(U) + k] + G(V)^2 / [H(V) + k].")
    p("Include the unsplit constant with one penalty. In exact arithmetic, every map strictly "
      "improving on that constant and maximizing S separates distinct consecutive ratios "
      "r<sub>c</sub> = G<sub>c</sub> / H<sub>c</sub> in sorted order. Thus at most 15 cuts "
      "and a constant suffice even when there are 32,767 nontrivial unordered partitions.")
    p("<b>Proof.</b> At the optimum the branch coefficients are u = G(U)/(H(U)+k) and "
      "v = G(V)/(H(V)+k). If they agree, using their common value in a single leaf is at "
      "least as good. Relabel to make u &gt; v. With both coefficients fixed, assigning "
      "cell c to U instead of V changes the score by")
    formula("H(c) (u - v) [2 r(c) - u - v].")
    p("Optimality requires all ratios above the midpoint to go to U and all ratios below "
      "it to V. At equality the cell can move without loss at fixed coefficients. The "
      "receiving coefficient w would then have a nonzero derivative contribution "
      "2H<sub>c</sub>(r<sub>c</sub> - w). Reoptimizing strictly improves the score, a "
      "contradiction. The argument allows the donating branch to become empty.")
    h("Why the constant matters")
    p("Set H = (25, 1, 25), G = (24, 1, 26) and k = 3. If both sides have to be occupied, "
      "isolating the middle cell scores 47.42 and both ordered cuts score below 46. "
      "The constant scores 48.17. Other size restrictions also require separate analysis.")
    h("Search and validation inside a round")
    p("The joint variant considers up to 28 grids on eight sampled columns and an ordinary "
      "threshold among up to 24 columns. The best grid must beat the threshold and constant "
      "on proposal rows. The frozen two-leaf predictions then compete by quadratic gain on "
      "disjoint rows. Prior rounds can depend on both samples. This test is local and "
      "provides no independent risk estimate. Empty cells use the overall gradient ratio.")
    note("The proof specializes established grouping and subset search results [2, 3]. "
         "The grid is a categorical representation. We make no priority claim for sorting its levels.")
    end()


def structure():
    begin(3,"Representation","2   Different features on either side")
    p("The context path uses up to five local thresholds per side of an ordinary root "
      "or four per side of a joint root. The latter excludes both root columns from "
      "subsequent threshold selection. Once the thresholds are fixed, each partial "
      "assignment has a stop option and can split one or two of the remaining bits.")
    h("Conditional averaging")
    p("A contrast on two bits sends one coefficient to four children, proportional "
      "to (+1, -1, -1, +1) divided by child curvature masses in binary order. With "
      "positive masses this direction is orthogonal to the constant and both main effects "
      "in the curvature metric. The children may split further. Each bit can be fixed "
      "low or high or remain free. A recursion shares at most 3<super>k</super> states "
      "across possible orders for k bits. It integrates Gaussian contrast coefficients "
      "under a quadratic likelihood conditional on the selected thresholds [4, 5].")
    p("Let q be the normalized weight of opening the root, c the global intercept, "
      "T<sub>s</sub> the continuation on side s, c<sub>s</sub> its local intercept and "
      "d<sub>s</sub> the fitted root contrast. Before scaling, we encode the update "
      "as two masked tables with the common intercept counted once.")
    formula("M(s) = 1{root = s} [c + q (T(s) - c(s) + d(s))].")
    formula("Update = M(0) + M(1).")
    p("Writing Z<sub>s</sub> for the evidence of a continuation and exp(D) for the "
      "integrated likelihood ratio of the root contrast, the odds of opening are "
      "(0.65/0.35) exp(D) Z<sub>0</sub>Z<sub>1</sub>. This calculation conditions on "
      "the selected rule. It omits uncertainty in the search for that rule.")
    h("Proposition 2. A local bound for exact contributions")
    p("Fix one reference row and a partition of columns into players. A coalition "
      "takes its players from the target and the rest from the reference [6]. For "
      "each masked table, include the root and all its local columns. At most six "
      "players can affect that table. The union across both sides can contain eleven.")
    p("<b>Proof.</b> Restricting a uniformly random permutation to the players of a "
      "table yields a uniform permutation of that subset. Every omitted player has "
      "zero marginal contribution to that table. Enumerating its at most 64 coalition "
      "values therefore gives exactly the same Shapley values as full enumeration. "
      "Adding the two vectors gives the result even for overlapping player sets [7]. "
      "Fixed ensemble weights commute with this sum. The sigmoid need not.")
    h("Both sides can matter")
    p("Consider (x<sub>1</sub> XOR x<sub>2</sub>) x<sub>3</sub>, reference 000 and target "
      "111. The function vanishes at both ends. Player 3 contributes one when inserted "
      "between the first two players and zero otherwise. Its value is 1/3 and each "
      "other value is -1/6. Keeping only the observed branch would miss this effect.")
    note("The 64-value bound applies to each masked component of this path. Total work also depends "
         "on the number of tables, target rows and reference rows.")
    end()


def optimizer():
    begin(4,"Optimization","3   Refining a leaf around its current value")
    p("Fix an occupied leaf, its training rows and their finite logits f<sub>i</sub>. The starting "
      "value h comes from hierarchical averaging followed by a common rescaling of the table "
      "to maximum magnitude at most four. The learning rate has yet to be applied. Let L(z) "
      "be the sum of binary logistic losses at f<sub>i</sub> + z. We minimize")
    formula("F(z) = L(z) + 2 (z - h)^2,      -4 <= z <= 4.")
    p("The penalty matters more in low-information leaves. Empty leaves retain h. "
      "Starting at h, "
      "write g = F'(z) and K = F''(z). Our damped step [8, 9] is")
    formula("z' = clip(z - sign(g) log(1 + |g| / K), -4, 4).")
    h("Proposition 3. Residual contraction")
    p("Let r be the absolute gradient, except that r = 0 at either endpoint if the "
      "gradient points toward the interior or vanishes there. Each nonzero step "
      "strictly reduces F, stays between z and the constrained minimizer and satisfies the following bounds.")
    formula("r(z') <= r(z)^2 / [K + r(z)],       F(z') - min F <= r(z')^2 / 8.")
    p("<b>Proof.</b> Each logistic term has second derivative p(1-p) and third derivative "
      "p(1-p)(1-2p), where p is the current probability. Hence K is at least four and "
      "the absolute derivative of log F'' is at most one. At distance t along the descent "
      "direction the curvature lies between K exp(-t) and K exp(t). Over step length d, "
      "integrating these bounds gives")
    formula("K [1 - exp(-d)] <= |F'(z') - F'(z)| <= K [exp(d) - 1] <= |g|.")
    p("The last inequality follows from the chosen d. The derivative cannot change sign. A nonzero step thus strictly decreases F. "
      "A step reaching the boundary is optimal there. Otherwise substitute d = log(1+r/K) "
      "into the lower bound and subtract from r. This gives the stated contraction. "
      "Strong convexity bounds the objective gap by the maximum of r(z') D - 2D<super>2</super> "
      "over distances D, namely r(z')<super>2</super>/8.")
    h("From the inner solution to a proposal")
    p("After three iterations, the refined variant mixes z with h. With sigmoid s, the "
      "coefficient on z is s(F(h) - F(z) - 0.5 log(1 + L''(z)/4)). This is a curvature "
      "adjustment motivated by a Laplace approximation. The starting estimate uses the "
      "same labels and z may be on the boundary. The coefficient is a heuristic.")
    p("Iterative leaf optimization already appears in CatBoost [12], and earlier work "
      "shrinks fitted leaves toward ancestors [13]. Here the existing average anchors "
      "another fit before shrinkage, followed by a direct comparison at the working rate.")
    note("The residual bound concerns the inner optimization only. Mixing, scaling, the acceptance test "
         "and future rounds each change the prediction.")
    end()


def rate():
    global y
    begin(5,"A sign change after scaling","4   When does the proposal help?")
    p("Let v differ from h and lie between h and the constrained minimizer of F, "
      "including the minimizer. Proposition 3 and convex mixing ensure this condition. "
      "Define d = sign(h - v), A = dh, B = dv and J(t) = L(dt), so A &gt; B. "
      "For learning rates 0 &lt; t &lt;= 1, the gain from the proposal is")
    formula("D(t) = L(th) - L(tv) = J(tA) - J(tB).")
    h("Proposition 4. At most one reversal")
    p("If B is nonpositive or J'(0) is nonnegative, the gain is positive at every such rate. "
      "Otherwise J has a unique minimizer m between zero and B. There is one crossing "
      "t* strictly between m/A and m/B. The proposal hurts below t* and helps above it.")
    p("<b>Proof.</b> At B the derivative of the oriented penalized objective is nonnegative, "
      "including at a constrained minimum on the left. Hence J'(B) &gt;= 4(A - B) &gt; 0. "
      "When B &lt;= 0, tB &gt;= B and J is increasing throughout [tB,tA]. "
      "When B &gt; 0 and J'(0) &gt;= 0 strict convexity gives the same conclusion. "
      "In the remaining case J' crosses zero once on (0,B). Consider the mean slope")
    formula("D(t) / [t (A - B)] = integral from 0 to 1 of J'(t [B + u (A - B)]) du.")
    p("Since B &gt; 0 each integrand increases strictly with t. The mean is negative "
      "at m/A and positive at m/B. Continuity and strict monotonicity finish the proof.")
    h("Five rows with a common starting logit")
    p("Take three positives, two negatives, all logits zero and h = 1. Three unmixed "
      "steps give v = 0.8692603. The gain changes sign at approximately 0.433853.")
    left, right, base = L+37, R-8, y-85
    def loss(a):
        return 5*log1p(exp(a))-3*a
    def point(t):
        return left+(right-left)*t, base+870*(loss(t)-loss(t*.8692603017347583))
    for tick in [-.02, 0., .02, .04, .06, .08]:
        yy = base+870*tick
        text(left-7,yy-3,f"{tick:.2f}",8,"V",MUTED,"right")
        line(left,yy,right,yy,INK if tick==0. else LIGHT)
    c.setLineCap(1)
    for i in range(1,201):
        line(*point((i-1)/200), *point(i/200),TEAL if i/200>.433853 else BROWN,1.8)
    c.setLineCap(0)
    for r in [0.,.16,.24,.433852811938,.6,.8,1.]:
        xx,yy=point(r)
        if r in (.16,.24,.433852811938):
            c.setFillColor(INK)
            c.circle(xx,yy,2.4,stroke=0,fill=1)
        text(xx,base-32,"0.434" if .4<r<.5 else f"{r:.2f}",8.3,"V",INK,"mid")
    y=base-44
    note("Figure 1. Training loss saved on this leaf versus learning rate. The two working rates (0.16 and "
         "0.24) both require rollback. The diagnostic holds the two unscaled values fixed.")
    p("We keep the original value unless the computed gain exceeds 10<super>-12</super>. "
      "In exact arithmetic summing accepted gains over disjoint leaves guarantees no "
      "increase over the original step at the same logits. Later steps may choose different "
      "structures. This test makes no statement about held-out risk.")
    end()


def development():
    begin(6,"Development panel","5   A cost of more aggressive learning")
    p("We used two fits per task, averaged log losses within task, then weighted 108 "
      "tasks equally. We compared test log losses. Test data had already been used to "
      "develop the research program. We report paired t intervals with Bonferroni "
      "adjustment within each study at family error rate 0.05. Reuse and dependence "
      "between sources limit a confirmatory reading of these intervals.")
    h("Changing the root and its descendants")
    p("Study 237 replaced the first of six paths. The two-feature root was selected in "
      "10,849 of 55,186 full-fit rounds of that path. The joint model beat the earlier "
      "control on 69 tasks. With a single-feature root and different descendants the "
      "model won 73 times. Joint minus single-feature mean loss was +0.000035 "
      "(adjusted interval -0.000250 to +0.000319, 51 wins). All ten adjusted intervals "
      "included zero. We carried the single-feature variant forward as Original.")
    h("Keeping the context fitting rule fixed")
    p("Study 238 changed the second and fourth paths, which use mixed split types "
      "and threshold-order averaging, respectively. Their learning rates are 0.24 and "
      "0.16. Double rate omits refinement. One and Three omit mixing. Refined uses "
      "three iterations and mixing. All refinement variants check the scaled gain. "
      "The comparison to libraries uses archived scores without matching CPU time.")
    fields = {"axis":"Original", "faster":"Double rate", "once":"One", "triple":"Three",
              "shrink":"Refined", **LIBS}
    body=[]
    for m,label in fields.items():
        scores = [one(238,panel=k,model=m) for k in ("all","large","cap","rest")]
        body.append([label, *[f"{float(z['logloss']):.6f}" for z in scores],
                     f"{float(scores[0]['auc']):.5f}"])
    table(["Method","All 108","Large 23","At cap 7","Other 16","AUC, all"],body,
          [113,78,78,78,78,77],accent=("Refined",),height=18.5)
    note("Table 1. Mean log loss by task subset and overall ROC AUC. The last two subsets partition the "
         "23 large tasks. Magnitudes on different subsets reflect different task difficulties.")
    p("Refined won 55 of 108 comparisons with Original. The adjusted interval for the "
      "mean difference was [-0.000853, +0.002201]. Against CatBoost the mean difference "
      "was -0.001536 with 49 wins and interval [-0.004755, +0.001682]. All eleven "
      "intervals included zero. Refined accepted 97.16% of occupied leaf proposals "
      "during full fitting. Local training improvements did not reliably transfer.")
    p("At a fixed step refinement only changes stored table entries. Recomputing probabilities "
      "and losses adds work linear in the number of observations plus the size of the table "
      "per inner iteration. The number of selected rounds can fall enough to offset this cost. "
      "No training time in this study includes the later explanation audit.")
    end()


def design():
    global y
    begin(7,"Effect heterogeneity","6   Where did the gains come from?")
    p("Before fitting Study 238 we identified 23 tasks with at least 10,000 training rows "
      "before subsampling. In seven, a previous model from Study 235 gave more than half "
      "its average ensemble weight to paths that evaluated all 768 rounds. Selection could "
      "still favor an earlier round. The rule came from inspecting historical results.")
    cohort = json.loads((ROOT/"results/238/protocol.json").read_bytes())["cohorts"]["cap"]
    diffs = sorted((float(one(238,"tasks",task=t,model="shrink")["logloss"]) -
                    float(one(238,"tasks",task=t,model="axis")["logloss"]), t) for t in cohort)
    zero = R-75
    text(L,y-8,"Task",8.5,"VB",MUTED)
    text(zero,y-8,"0",8.5,"VB",MUTED,"mid")
    text(R,y-8,"Difference",8.5,"VB",MUTED,"right")
    y-=17
    line(zero,y,zero,y-7*17,INK)
    for d,t in diffs:
        text(L,y-11,t,9,"V",INK)
        x=zero+d*16500
        c.setFillColor(TEAL)
        c.rect(x,y-12,zero-x,8,stroke=0,fill=1)
        text(R,y-11,f"{d:+.6f}",8.6,"V",TEAL,"right")
        y-=17
    y-=6
    note("Figure 2. Refined minus Original log loss in the seven tasks near the search limit. "
         "Excluding the largest change leaves a mean difference of -0.002909 on six tasks.")
    p("The gap to CatBoost fell by 74.6% here, although CatBoost still won on five "
      "of the seven tasks. Mean combined length of the changed paths fell from 1,315 to "
      "476 rounds. CPU time for those two paths fell from 13.42 to 6.32 seconds. "
      "On the other 16 large tasks the difference was -0.000120. On 85 smaller tasks it "
      "was +0.001294. These groups can also differ in sampling design and domain.")
    h("An external test on three additional sources")
    p("Study 239 uses ten official OpenML test folds on Jannis and holds out entire "
      "fire images or regions for two spatial tasks [10, 11]. The next block cyclically "
      "serves as validation. Remaining blocks supply the inner fit. All methods refit "
      "on the entire outer training set at the selected lengths. No test row enters the corresponding fit or selection. Training sets overlap across test blocks.")
    table(["Source","OpenML ID","Rows","Fields","Test unit"],
          [["Jannis","43977","57,580","54","10 folds"],
           ["CanadaFiresD","47150","1,491","46","4 images"],
           ["aztrees3","47151","5,956","21","3 regions"]],[122,100,80,74,114],height=18.5)
    note("Table 2. Jannis is a balanced two-class subset. Its class-sorted row order is randomized and "
         "the index excluded. The spatial labels describe observed burn damage or trees and shrubs. "
         "All 189 polygons lie within individual regions. Neighboring pixels remain dependent.")
    p("All methods choose lengths by a weighted median over rounds. Within a path, "
      "round j has weight proportional to exp(-N times validation loss)/(20+j) for N "
      "validation rows. The fit then combines six paths with weights based on their "
      "validation losses. Both candidates subsequently adjust leaf values across all "
      "six paths, attenuating weak field effects using training contributions. The "
      "local loss guarantee precedes this adjustment.")
    end()


# External results
def test_panel():
    begin(8,"External evaluation","7   Testing transfer across blocks")
    p("The 51 searches tried 6 to 114 settings each, with a cap of 512. We retained six "
      "per library by validation loss. Each path could use up to 768 rounds.")
    budget=rows(239,"budget")
    lo,hi = min(float(t["ratio"]) for t in budget),max(float(t["ratio"]) for t in budget)
    p("Each library had the CPU budget of the slower candidate, including its "
      "prediction snapshot after warm-up. We charged search trials and the final "
      f"six refits. Ratios of charges to targets ranged from {lo:.3f} to {hi:.3f}. "
      "Trials ran to completion. The six required trials alone exceeded the target "
      "on every CatBoost run.")
    h("Log loss by source")
    data=[]
    for m,label in MODELS.items():
        scores = [one(239,"tasks",task=t,model=m,phase="tuned") for t in TASKS]
        scores.extend(one(239,model=m,phase=k) for k in ("tuned","fixed"))
        data.append([label, *[f"{float(z['logloss']):.6f}" for z in scores]])
    table(["Method","Jannis","Fires","Trees","Mean","Fixed"],data,
          [108,79,79,79,79,79],accent=("Refined",),height=18.5)
    note("Table 3. Blocks have equal weight within a source and sources have equal weight in the mean. "
         "Fixed uses only the first six settings. The two candidate fits are shared across comparisons.")
    p("Refined improved on Original in all three source means and 14 of 17 blocks. "
      "The comparison with libraries met only four of nine required wins. On Jannis "
      "each library beat Refined on all ten folds. The favorable mean depends on "
      "the fire imagery. Excluding that source, XGBoost leads with 0.454767 versus "
      "0.475132 for Refined. Pooling individual rows across all sources also favors "
      "XGBoost (0.430724 versus 0.437494). Both sensitivity checks are exploratory.")
    h("Do the explanations compare favorably?")
    data=[]
    for m,label in MODELS.items():
        z=one(239,model=m,phase="tuned")
        data.append([label, *form(z,"auc brier fraction90 half_top3 mask_win",[5]*5)])
    table(["Method","AUC","Brier","Share","Top 3","Mask"],data,
          [108,79,79,79,79,79],accent=("Refined",),height=18.5)
    note("Table 4. For 32 targets per block, Share is the fraction of features covering 90% of absolute "
         "contributions. Top 3 compares two halves of one permutation sample. Mask compares replacing "
         "the top three features with replacing random triples. Higher is better for Top 3 and Mask.")
    p("Refined leads on top-three agreement. Original needs fewer fields and scores "
      "higher on masking. The largest reference-based reconstruction error for either "
      "candidate was below 2.2 times 10<super>-14</super> in logit units. Sampling "
      "agreement for a fixed fit does not measure stability across training samples "
      "or how people understand a prediction.")
    end()


def discussion():
    begin(9,"Discussion and sources","8   Limits of the evidence")
    p("The new sources differ in sample size and in how the test examples were collected. "
      "Only one is large. Jannis has anonymous features and preselected classes. The "
      "spatial tasks are small, and a single validation region can have a different "
      "class frequency from the test region. Tuning may favor the validation region. "
      "No comparison here separates the effect of spatial shift from sample size.")
    p("The two external candidates share their context path. Isolating the root rule "
      "requires a new comparison of joint and single-feature roots. To distinguish "
      "faster learning from a better fit at convergence, a further study should vary "
      "the iteration limit and the anchor penalty on untouched large sources. The "
      "current comparisons also leave the separate effect of rollback unidentified.")
    h("Relation to earlier methods")
    p("A pair of discretized features acts as a single categorical input. LightGBM "
      "already orders categories by gradient and Hessian statistics [14]. CatBoost "
      "combines categorical inputs [15]. Our study tests a two-feature split "
      "with separate continuation rules and a bound on local feature count.")
    h("Reproduction")
    p("The <link href='https://github.com/AdamCage/BoostPaths/releases/tag/v0.70.0' color='#00685D'>"
      "study archive</link> includes the protocol, software versions, trial ledgers and "
      "source-level tables. Run <font name='Courier' size='10'>python -BS research/shift239/verify.py</font> "
      "from its root. The full replay needs the four public input files listed in "
      "research/shift239/sources.md. It fixes trial counts and excludes timing differences.")
    h("Selected references")
    refs = [
        ("Chen and Guestrin (2016). XGBoost. KDD.", "https://arxiv.org/abs/1603.02754"),
        ("Fisher (1958). On grouping for maximum homogeneity. JASA.", "https://doi.org/10.1080/01621459.1958.10501479"),
        ("Neill (2012). Fast subset scan for spatial pattern detection. JRSS B.", "https://cs.nyu.edu/~neill/papers/jrssb2012.pdf"),
        ("Nijssen (2008). Bayes optimal classification for decision trees. ICML.", "https://icml.cc/Conferences/2008/papers/455.pdf"),
        ("Li and Ma (2022). Wavelets with recursive partitioning. IEEE TPAMI.", "https://doi.org/10.1109/TPAMI.2021.3110403"),
        ("Sundararajan and Najmi (2020). The many Shapley values for model explanation. ICML.", "https://proceedings.mlr.press/v119/sundararajan20b.html"),
        ("Hu and Wang. Computing SHAP efficiently using model structure information. arXiv 2309.02417.", "https://arxiv.org/abs/2309.02417"),
        ("Bach (2010). Self-concordant analysis for logistic regression. Electronic Journal of Statistics.", "https://www.di.ens.fr/~fbach/bach_ejs_self_concordance.pdf"),
        ("Sun and Tran-Dinh. Generalized self-concordant functions. Equation 29. arXiv 1703.04599.", "https://arxiv.org/abs/1703.04599"),
        ("Grinsztajn, Oyallon and Varoquaux (2022). Tabular benchmarks. NeurIPS.", "https://arxiv.org/abs/2207.08815"),
        ("Hocking et al. SOAK and cross-validation across subsets. arXiv 2410.08643.", "https://arxiv.org/abs/2410.08643"),
        ("CatBoost documentation. Leaf estimation iterations and backtracking.", "https://catboost.ai/docs/en/references/training-parameters/common#leaf_estimation_iterations"),
        ("Agarwal et al. (2022). Hierarchical shrinkage. ICML.", "https://proceedings.mlr.press/v162/agarwal22b.html"),
        ("LightGBM documentation. Optimal split for categorical features.", "https://lightgbm.readthedocs.io/en/stable/Features.html#optimal-split-for-categorical-features"),
        ("Prokhorenkova et al. (2018). CatBoost. NeurIPS.", "https://arxiv.org/abs/1706.09516"),
    ]
    for i,(label,url) in enumerate(refs,1):
        p(f"<b>[{i}]</b> <link href='{url}' color='#00685D'>{label}</link>",9.25,12.7,4.7,"V")
    note("References link to the original papers or documentation. Further background is collected in "
         "research/shift239/related.md. Technical notes for Studies 237 to 239 give the detailed derivations.")
    end()


def build():
    def loss(task,model):
        return float(one(239,"tasks",task=task,model=model,phase="tuned")["logloss"])
    transfer = sum(loss(t,"shrink")<loss(t,"axis") for t in TASKS)
    wins = sum(loss(t,"shrink")<loss(t,m) for t in TASKS for m in LIBS)
    paid = sum(r["met"]=="True" for r in rows(239,"budget"))
    leader = min(MODELS,key=lambda m:float(one(239,model=m,phase="tuned")["logloss"]))
    summary(transfer,wins,paid,MODELS[leader])
    root()
    structure()
    optimizer()
    rate()
    development()
    design()
    test_panel()
    discussion()
    c.save()
    if sys.argv[1:]==["--build"]:
        OUT.parent.mkdir(exist_ok=True,parents=True)
        OUT.write_bytes(stream.getvalue())
    elif sys.argv[1:] or OUT.read_bytes()!=stream.getvalue():
        raise ValueError("Report changed or unexpected argument. Use --build to regenerate.")
    print("Verified", OUT)


if __name__=="__main__":
    build()
