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
OUT = ROOT / "output/pdf/SharedEffects.pdf"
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
c.setTitle("When should a boosted tree share an effect across branches?")
c.setSubject("Partial pooling, pruning and exact explanations in multivariate decision tables")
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
    text(L,27,"Binary classification    /    CPU experiments    /    Internal studies 210-220",8,"V",MUTED)
    text(R,27,f"{page:02d}   /   10",8,"VB",TEAL,"right")
    c.showPage()


def p(value,size=11.6,lead=15,after=9,font="Times-Roman",color=INK):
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


begin(1,"Statistical learning   /   binary outcomes","When should a boosted tree share\nan effect across branches?")
p("A quadratic model for multivariate decision tables",12.1,17,14,"V",TEAL)
p("<b>Abstract.</b> At the same depth in a tree, different parents can reuse the same test. A second question is whether they should also share its fitted effect. We project a common coefficient vector onto the child partitions of individual parents and average over sequences of shared and locally pruned levels. Hessian centering makes inference exact for a fixed routing table and a quadratic update. We derive a signal threshold, a finite-sample separation in expected log loss, and a reversal under changing signs.")
p("On a known four-level table, allowing a return to a shared effect after a local interaction reduced mean squared step error from 0.287 to 0.044 in 128 new paired draws. Training the table from data changed the conclusion. Projected effects reduced the number of boosting steps on a development panel, but increased mean test log loss on 25 further sources. A simpler local scale mixture was more reliable. A separate controlled experiment shows where multivariate branching improves both prediction and recovery of known feature contributions.")
h("The order of shared and local effects matters")
x0,x1=L+141,R-33
for i in range(6):
    x=x0+(x1-x0)*i/5
    line(x,y-110,x,y-6)
    text(x,y-123,f"{i/10:.1f}",8,"V",MUTED,"mid")
for j,(law,label) in enumerate((("shared","Repeated effect"),("switch","Shared then local"),("reverse","Local then shared"))):
    r=one(217,law=law,n="2048",metric="mse")
    z=y-21-j*37
    text(L,z-3,label,9,"VB")
    a,b=[x0+2*(x1-x0)*float(r[k]) for k in ("prefix","free")]
    line(a,z,b,z,MUTED,1.3)
    dot(a,z,BROWN)
    dot(b,z,TEAL)
    text(max(a,b)+9,z-3,f"{float(r['free']):.3f}",8.3,"VB",TEAL)
y-=145
dot(L+4,y+3,BROWN)
text(L+14,y,"One transition",8.6,"V",BROWN)
dot(L+115,y+3,TEAL)
text(L+125,y,"Free transitions",8.6,"V",TEAL)
text(R,y,"Mean squared error   /   lower is better",8.5,"V",MUTED,"right")
y-=13
note("Figure 1. Study 217. Each point averages 128 training samples of 2,048 observations. The two estimates almost coincide in the first two rows. All estimates here condition on the true partition.")
h("Scope of the evidence")
p("The theorems concern a single Newton step. The numerical study distinguishes that step, the search for a multivariate condition and the final ensemble. Real-data panels have already been examined in this research program. We report their failures as well as their gains. These results do not establish general superiority to CatBoost, LightGBM or XGBoost.")
note("Research manuscript for internal review. The numerical experiment tables are built from the associated study records. The accompanying code includes the proofs, protocols, numerical controls and independent audits.")
end()

begin(2,"01   /   model","Projecting a common effect onto local cuts")
h("A test, a branch and a fitted coefficient")
p("Consider a binary logit model at a fixed boosting iteration. The current prediction is f, the Bernoulli mean is p, the negative gradient is g = y - p and the positive diagonal curvature is H. We work with a powered quadratic approximation. For an update v and power a in (0, 1], the log likelihood ratio is")
formula("a [ g'v - v'Hv / 2 ].")
p("A table has at most four levels. A level chooses an axis threshold or a transformation such as a product, a radius or a grid of up to four signs. A parent then maps the raw codes to as many as eight branches. A sign grid keeps all cells available for regrouping. Children can split further. The restricted profile used here allows a single transformation at each level, with distinct parent maps and inactive parents.")
h("Conditional projection")
p("Let Z contain indicators of the common codes before local routing. For ordered inputs we can group codes into at most 16 intervals. Another choice builds a prototype partition from the proposal sample. Write P and Q for the H-weighted averages within parent and child addresses. Define")
formula("A = (Q - P) Z,       C = A' H A,       b = A' g.")
p("Both averages are H-self-adjoint projections. Since the partitions are nested, PQ = QP = P. Therefore Q - P projects onto the space of child-constant increments whose weighted parent means vanish. For any common vector u, Au is the closest increment in that space to Zu. Its row is the difference of the child and parent code proportions, weighted by curvature, times u. For an unobserved child we set the increment to zero.")
p("A renumbering of the child labels within one parent leaves this construction invariant. Tying the raw branch numbers would generally change the predictor. Two different levels are H-orthogonal since an earlier increment is constant inside each later parent.")
h("Integrating an active level")
p("Give u a centered Gaussian prior of precision rI. Completing the square gives the active posterior mean and log Bayes factor against a zero increment, conditional on the design,")
formula("B = rI + aC,       u* = a B^(-1) b,       z = [a b'u* - log det(B/r)] / 2.")
p("A Cholesky solve suffices even if the indicators are redundant. For prior inclusion probability t, the log normalizer is log(1 - t + t exp(z)). The active mean receives weight t exp(z) / [1 - t + t exp(z)]. Inclusion mass and assignment to the shared model are distinct probabilities.")
p("The active mean contribution is A u*. A constant basis column vanishes under the projection. Since r is positive, a null direction in C does not make the solve singular. The projected step adds no new inputs to a fitted table.")
note("The construction is ordered. It enforces centering given the parent address. Functional ANOVA purification imposes a different collection of marginal constraints [3].")
end()

begin(3,"02   /   inference","Averaging over local pruning and sharing")
h("Local alternative")
p("For parent k with child masses h, use a Gaussian contrast on the plane h'v = 0. Work only with occupied children. An address with a single occupied child passes through with no contrast. With d occupied children, a local mixture uses equal prior weights on three precisions. The scale S is the mean powered curvature on this (d - 1)-dimensional plane.")
formula("S = a [sum(h) - sum(h³) / sum(h²)] / (d - 1).")
formula("Precisions     r,    r + S/4,    r + 2S.")
p("Projecting diag(h) off the unit vector h / ||h|| gives the trace in this expression. Average the three integrals, then average the three active means using their normalized evidence weights. This allows substantial shrinkage of the coefficient of a retained node. A more diffuse prior may pay a larger determinant cost and induce more pruning.")
h("Local segments")
p("Mark each level shared or local. A shared level has one inclusion decision, independent of later levels. A run of local levels is a forest of independently pruned subtrees ending just before the next shared level. If a local contrast is inactive, its local descendants in that run disappear. Denote the local Bayes factor by F and the child normalizers by M. For an active address the recursion is")
formula("M(parent) = 1 - t + t F(parent) product of M(child).")
p("At a transparent address only the product remains. A terminal message is one. Conditional on the fixed map, orthogonality makes the quadratic likelihood factor over increments. Integration of the two states at each node gives this recursion by induction. Multiplying the root normalizers and the shared-level integrals gives the weight of the entire pattern.")
h("Two priors on order")
p("<b>Prefix.</b> Sample a switch depth uniformly from zero through D. Earlier levels use shared coefficients. Later levels are local. This prior gives more sharing to earlier levels. <b>Free.</b> Each of the D levels independently selects a shared or local model with equal probability. A shared level resets the local pruning constraint even when its own mean update is zero.")
p("Cache the upward recursion for every possible right endpoint. Normalize at most 2<super>D</super> pattern weights. For each endpoint, propagate surviving local mass downward, adding the probability of a fresh local segment. Add the expected shared contribution at each level. The pattern computation costs O(DN + D 2<super>D</super>) for N addresses after computing local statistics. Here D never exceeds four.")
note("Summed increments are stored as ordinary table values. At deployment neither the posterior nor the design matrices need to be evaluated. Prior work on tree averaging and multiscale inference includes [4-6].")
end()

begin(4,"03   /   theory","Why a weak shared signal can survive")
p("<b>Setting.</b> Fix one level with J parents and R branches, m independent Bernoulli observations in each parent-branch cell. Start at logit zero. The probabilities in every parent are 1/2 + v/4, where v is a centered R-vector with entries strictly between -2 and 2. Thus v is the population Newton step. Let d = R - 1, h = m/4 and X = ||v||². Let b(j) be the vector of positive counts in parent j after subtracting their mean, and B their sum over parents.")
p("Compare a single common vector C to independent vectors I for each parent, both using isotropic precision r on the centered space. Each model has just one gate for the whole level. For fixed power a, direct Gaussian integration gives the log factors")
formula("Z(C) = -d log(1 + aJh/r)/2 + a² ||B||² / [2(r + aJh)],")
formula("Z(I) = -Jd log(1 + ah/r)/2 + a² sum ||b(j)||² / [2(r + ah)].")
h("Theorem 1   /   A separating signal range")
p("Fix a in (0, 1], a positive r and an inclusion prior strictly between zero and one. Put V = h[d - dX/(4R)]. As J grows, almost surely")
formula("Z(C)/J  tends to  ahX/2,       Z(I)/J  tends to  G(X),")
formula("G(X) = -d log(1 + ah/r)/2 + a² (h²X + V) / [2(r + ah)].")
p("For X positive and G(X) negative, the shared gate tends to one and the independent gate tends to zero. Mean squared step errors on a fresh uniform cell converge to zero and X/R. Expected log loss is also strictly lower in the shared limit.")
p("<b>Proof.</b> The projected counts have mean hv. Independent binomial variances are h(1 - v<sub>i</sub>²/4), and the centering projector has diagonal d/R. Hence the total projected variance is V. Apply the strong law to B/J and the average squared norm. The common determinant costs only O(log J). At X = 0, twice G(0)/d equals -log(1 + x) + ax/(1 + x) for x = ah/r, which is negative. G has positive slope. This gives a nonempty interval of weak shared signals.")
p("The active common mean aB/(r + aJh) tends to v. Individual active estimates remain bounded. Gating proves the squared error claim. The conditional logistic loss at logit z has curvature at most 1/4 and derivative -v<sub>i</sub>/4 at zero. Thus")
formula("loss(z)  <=  log 2 + [(z - v_i)² - v_i²] / 8.")
p("The limiting shared loss is at most log 2 - X/(8R). Boundedness permits passage to expectations. If signs instead alternate across parents, B/J approaches zero. With G(X) positive the independent model then wins. The supplement gives the proof and the shrinking-signal boundary JX/log J = d/(ah).")
note("Supplement and exact counterexample with amplitude 0.8 in research/share215/theory.md. The theorem assumes a fixed balanced partition and makes no claim after adaptive search.")
end()

begin(5,"04   /   finite samples","A bound for the complete fixed table")
p("<b>Theorem 2.</b> Consider four levels with four branches each and m observations at every terminal address. The target is s times the final branch sign (-1, -1, 1, 1), with s = 0.4. Set r = 4, a = t = 1/2. Use an ungated intercept with precision r. For each of the three sample sizes the fully shared model has strictly smaller expected squared error and expected log loss than a separate coefficient vector per parent with a single gate per level.")
table(["Rows","MSE upper C","MSE lower I","Loss upper C","Loss lower I"],
      [["512","0.11919","0.14131","0.68805","0.69081"],
       ["2,048","0.02258","0.10210","0.67597","0.68590"],
       ["8,192","0.00596","0.03988","0.67390","0.67812"]],[75,100,100,105,105],("2,048",))
note("Table 1. Analytic bounds rounded outwards. Expectations cover both the training counts and a fresh uniform address. All four levels and the intercept are included.")
h("Proof")
p("Write J = 64, R = 4, d = 3, H = Jh, w = 1 - s²/4 and k(u) = au/(r + au). At the final level let D = d log(1 + aH/r)/2 and c = a²/[2(r + aH)]. Project B onto the unit target vector. The scalar S has mean M = H sqrt(X) and centered moment generating function bounded by exp(Hx²/2) at x. This follows by summing the tilted Bernoulli variance bounds over Jm units of squared weights.")
p("For the common inclusion probability q, 1 - q is at most exp(-Z(C)/2)/2. Also Z(C) is at least cS² - D. Using S² at least 2uS - u² with u = M/(1 + cH) and the moment bound gives")
formula("E(1 - q)  <=  T = exp[D/2 - cM² / (2 + 2cH)] / 2.")
p("Convexity bounds the last-level error by the error of the active mean plus s²T. Its squared bias is s²(1 - k(H))². Each level contributes at most k(H)²wd/(RH) variance or noise energy because earlier scores have zero expectation. Centered levels are mutually orthogonal over addresses for every realized fit. Including intercept variance gives")
formula("U = s²[(1 - k(H))² + T] + w [4d k(H)² + k(RH)²] / (RH).")
p("The shared loss is at most log 2 + (U - s²)/8. For the separate model, average the fitted logit times the final sign. All earlier levels cancel. By Cauchy-Schwarz, the expected signed logit is at most A = k(h) sqrt(s² + w/(RH)), which is below s. Jensen's inequality gives lower bounds (s - A)² and log(1 + exp(A)) - (1/2 + s/4)A. Substitution gives Table 1.")
p("For example, with eight observations per cell, H = 128. The upper bound T on expected rejection is 0.001712 to six decimal places. The full upper bound on squared error is about 0.022576. The signed logit of the competing estimator has expectation at most 0.08047, far below the target of 0.4.")
note("The signed loss is decreasing up to log(1.5), which exceeds s. The result isolates coefficient sharing. It does not involve scale mixtures, iterative boosting or a search over splits.")
end()
begin(6,"05   /   controlled experiment","Returning to a shared effect")
p("In a first simulation we drew positive counts for each of the 256 terminal addresses, then computed six estimators on the same counts. For each of six mechanisms we used 128 draws at each of three sample sizes. The squared error target is the population Newton step. In the repeated-effect setting of Theorem 2, empirical log losses follow the ordering of the bounds.")
tab=[]
for n in ("512","2048","8192"):
    tab.append([f"{int(n):,}",*[f"{float(one(215,law='shared',n=n,model=m)['loss']):.6f}" for m in ("common","separate","local","prefix")]])
table(["Rows","Common","Separate","Local pruning","Prefix"],tab,[70,100,100,120,95],("2,048",))
note("Table 2. Study 215. Expected log loss averaged over training draws. Local pruning includes a scale mixture. Common and separate match the two fixed-prior estimators in Table 1.")
h("An independent check of the return mechanism")
p("Write A, B, C and D for the four balanced signs in order. With target 0.7 AB + 0.5 D, the second level needs a local interaction. The fourth benefits from a common effect. A prefix cannot encode this sequence directly. Study 215 identified the failure mode. We fixed a new primary comparison and drew 2,304 additional samples in study 217.")
tab=[]
for law,name in (("shared","Repeated"),("flipped","Opposite signs"),("sparse","Sparse"),("switch","Shared to local"),("reverse","Local to shared"),("null","Noise")):
    row=one(217,n="2048",metric="mse",law=law)
    tab.append([name,*form(row,"local prefix free delta wins",[5,5,5,5,0])])
table(["Law","Local","Prefix","Free","Free - prefix","Wins"],tab,[135,70,70,70,105,56],("Local to shared",))
note("Table 3. Study 217, 2,048 rows. Mean squared error on a fresh address. Wins count paired improvements exceeding 10 to the power -12. The primary condition was local to shared.")
p("The free pattern prior won 128 of 128 primary pairs. The exact one-sided probability under a win probability of at most one half is 2<super>-128</super>. The paired mean change in squared error was -0.24341 with standard error 0.00471. Mean log loss fell from 0.63601 to 0.60332. At 512 and 8,192 rows the corresponding mean squared error reductions were 0.18356 and 0.19853.")
p("The effect is conditional. The free estimator lost all 128 noise comparisons at 2,048 rows by a small margin. Its average squared error also increased when the true pattern already followed a prefix. A sign test concerns the probability of a win, while a few large errors can dominate the mean.")
note("The true partition and balanced cell occupancies are supplied to every method in Tables 1-3. No empirical task was used in these simulations.")
end()

begin(7,"06   /   end-to-end test","A four-variable regime inside a tree")
p("Can a learned multivariate condition help with a second decision below it? In each replicate, place six relevant variables among 24 Gaussian inputs. Define U as a product of four signs whose thresholds have independent quantiles uniform on [0.25, 0.75]. Let V and W be median signs on the remaining two inputs. The primary Bernoulli logit is")
formula("1.5 U + 0.7 (V + W + UV - UW).")
p("The active effect is 1.4 V when U is positive and 1.4 W otherwise. In the silent law remove the first term. In the axis law use a single sign for U. Each method trains six paths for up to 128 rounds using 5,120 observations, including 1,024 validation rows. Risk averages conditional Bernoulli loss over 4,096 new inputs. Each law uses 16 independent repetitions. A two-fit technical pilot was excluded.")
h("Prediction and attribution under matched permutations")
names={"scaled":"ScalePathBoost","axis_only":"Axis ablation","aligned":"Aligned","hybrid":"Growing (hybrid)","projected":"Projected",**LIBS}
tab=[]
for m in ("scaled","axis_only",*LIBS,"aligned","projected","hybrid"):
    r=one(219,case="visible",model=m)
    tab.append([names[m],*form(r,"risk error",[5,4]),*[f"{float(one(219,case=t,model=m)['risk']):.5f}" for t in ("silent","axis")]])
table(["Model","Primary risk","Error","Silent risk","Axis risk"],tab,[147,93,76,88,84],("ScalePathBoost","Growing (hybrid)"))
note("Table 4. Study 219. Error is the mean sum of absolute feature errors for the primary law, relative to the exact reference game of the generating logit. The same fixed set of six configurations per library [2, 8, 9] was used under each law.")
p("For each sign product, any inputs that change sign split the difference equally by symmetry. Summing these allocations gives the oracle. We apply the same 16 permutations per reference to every fitted model, on four references and 32 queries. For ScalePathBoost the exact fitted allocation has error 1.961. The matched permutation estimate gives 1.979. Even the oracle incurs 0.776 under permutation sampling.")
p("Against the axis ablation and the three libraries, all eight upper limits for paired differences in risk and error are negative. We used two-sided Student intervals with Bonferroni family level 0.05. The closest upper limit is -0.00737 for risk against CatBoost. Growing (hybrid), an additional comparator, performs better still. The primary contrast supports multivariate search on this law. It does not isolate a benefit from sharing coefficients.")
note("The silent task changes the result. Across the 16 ScalePathBoost fits no explicit four-field condition on the true group was found. On the axis control, LightGBM has the lowest mean risk.")
end()

begin(8,"07   /   post-hoc intervention","Do the descendants affect predictions?")
p("A multivariate node is useful as a decision point only if observations reach it and its descendants matter. We reconstructed the 32 fitted ensembles for the visible law using the same seeds. Every prediction digest matched study 219. We marked four-input nodes with exactly the four regime variables. The marker uses the true support for auditing only.")
h("Tracking actual paths")
p("ScalePathBoost contained 95 tables with such a node. Of these, 91 also had V or W below the marked test. Growing (hybrid) contained 114 and 109 respectively. Every linked table had positive path weight and at least one linked descendant with two different outputs reached by test observations. All 209 marked decisions were at the root. Linked descendants were reached in more than 99.8% of the corresponding test row and table pairs in both models.")
p("The count measures input support and ancestry. A four-input sign grid can implement a range of functions. The count alone cannot show whether it learned the correct parity or placed its thresholds accurately.")
h("Collapsing fitted subtrees")
p("<b>Keep split.</b> At the first marked node along an address, keep its branch choice. Replace all later outputs by the average fitted value within that branch over the 5,120 training inputs. <b>Drop split.</b> Replace the whole subtree by the corresponding parent average. All other predictions and all path weights stay fixed. For an empty cell the rule backs off to the nearest occupied ancestor. No test case required this fallback.")
tab=[]
for m in ("scaled","hybrid"):
    r=one(220,model=m)
    tab.append([names[m],*form(r,"original keep drop",[6,6,6])])
table(["Method","Original","Keep split","Drop split"],tab,[166,100,100,100],("ScalePathBoost",))
note("Table 5. Study 220. Average conditional test log loss on the same inputs as Table 4. Both interventions preserve the mean fitted contribution on training rows.")
for m in ("scaled","hybrid"):
    r=one(220,"effects",model=m,model_a="keep",model_b="original")
    d=one(220,"effects",model=m,model_a="drop",model_b="original")
    p(f"<b>{names[m]}.</b> Removing descendants raised risk by {float(r['delta']):.5f} "
      f"(paired 95% interval {float(r['low']):.5f} to {float(r['high']):.5f}). "
      f"Removing the split as well raised it by {float(d['delta']):.5f} relative to the original. "
      f"Mean absolute logit changes were {float(r['mae']):.3f} and {float(d['mae']):.3f}.")
p("Retaining descendants helped on all 16 repetitions of each model. The same was true of retaining the marked decision after removing its descendants. This post-hoc analysis changes every descendant of the marked split, including those unrelated to V and W. It measures dependence of the fitted predictions on these portions of the tables. Retraining could recover the missing signal elsewhere.")
note("The post-hoc selection of the law and the two models precludes a confirmatory interpretation of these intervals. See research/220.md for the complete address checks.")
end()

begin(9,"08   /   transfer","Prediction on real binary tasks")
p("We separated development on 83 sources from a transfer check on 25 other sources. Earlier results for both panels were known. Each task contributes the mean of two fits on one test split. Each ensemble uses six paths, a validation horizon of at most 768 steps per path and a final refit. For the library comparison below, we reuse the six fixed configurations of the corresponding earlier studies. CPU budgets differ.")
h("Local scales help on the development panel")
methods={"aligned":"Aligned","scaled":"ScalePathBoost","joint":"Scale + joint weights",**LIBS}
tab=[]
for m,name in methods.items():
    a=one(212,panel="all",model=m)
    b=one(218,phase="fixed",model=m)
    tab.append([name,*form(a,"logloss auc",[6,4]),*form(b,"logloss auc",[6,4])])
table(["Method","Loss, 83","AUC, 83","Loss, 25","AUC, 25"],tab,[155,90,74,90,74],("ScalePathBoost",))
note("Table 6. Studies 212 and 218. Lower loss and higher ROC AUC are preferred. Study 203 also tested native categories and a separate search budget calibrated to the original estimator.")
p("Two of the six Aligned paths gained a three-point local prior, yielding ScalePathBoost. Its mean paired change was -0.000508 on 83 tasks with 49 wins. The change was +0.000267 on 25 tasks with 15 wins. Reweighting the validation logits with a KL penalty improved all 498 in-sample validation mixtures in study 212. The external loss reduction over the default was only 0.000062 on that panel, and the difference reversed on transfer.")
h("Sharing affects speed and accuracy differently")
p("In the single-path pilot, a projected prototype with free transitions reduced the average selected length from 244 to 163 rounds. Loss changed from 0.433590 to 0.433582. With direct code indicators the mean was worse at 0.434728. Replacing just one path by the prototype in a full ensemble yielded 0.448261 on transfer. Replacing both yielded 0.448527 in 5.24 CPU seconds per fit, against 7.52 seconds for ScalePathBoost.")
p("On a separate US Census mobility task with 1,096,409 training rows, the joint model reached 0.585176 at 144 rounds per path. XGBoost led at 0.583414. At that horizon all three libraries beat the new estimators. On 108 pooled sources at the fixed configuration budget, ScalePathBoost achieved a lower mean loss than each library but beat CatBoost on only 44 individual tasks.")
p("For 90% of absolute attribution mass, ScalePathBoost used 55.9% of the original fields on the development panel. The corresponding figures were 60.7% for CatBoost, 56.9% for LightGBM and 58.4% for XGBoost. The overlap of the top three fields between fits was 90.4% for ScalePathBoost.")
note("These are descriptive results. The source mix affects the ordering. Neither task selection nor the repeated studies provide an independent population sample. Source and split details are indexed in research/context210/reproduce.md.")
end()

begin(10,"09   /   discussion","Relation to prior work and reproducibility")
p("Decision tables and symmetric trees share tests across a depth [1, 2]. The model here can keep the test while changing cut maps by parent. It then asks which part of a common coefficient function survives projection onto those maps. Centered directions are related to ordered variance decompositions and hierarchical shrinkage [3, 4]. Tree recursions for exact model averaging are well established [5, 6]. Group-specific random effects in Bayesian trees offer an important alternative [7].")
p("Our narrower contribution is a comparison of coefficient sharing, nested pruning and recurring shared levels in a fixed quadratic step. We show a signal regime with strict finite separation, and a failure of a single transition that can be corrected on fresh balanced samples. Neither result guarantees that adaptive search will find the relevant partition. A difficult open case is a regime that changes which signal matters without shifting the mean on its own.")
h("Limitations and controls")
p("The Gaussian integrals condition on the map, the same-sample Hessians and the code proposals. The gates are not calibrated hypothesis tests after search. Changing the step can change every later split. A future benchmark should compare continuous random deviations around a shared coefficient, independent map selection and more than one test per level at matched processing cost. The exact Shapley allocation [10] is conditional on the chosen baseline. Human understanding and causal effects were not measured.")
h("Audit trail")
p("Study identifiers map to numbered reports and result directories. A standard-library validator reconstructs fixed-design step estimates from archived binomial counts. The machine-learning environment separately replays model training. The source code includes the input hashes, horizon rules, approximation checks and a more detailed proof of the reversal.")
formula("python -BS research/context210/verify.py")
h("Selected references   /   links open the sources")
refs=[
("Lou and Obukhov (2017). BDT. Gradient boosted decision tables. KDD.","https://yinlou.github.io/papers/lou-kdd17.pdf"),
("Prokhorenkova et al. (2018). CatBoost. Unbiased boosting with categorical features. NeurIPS.","https://arxiv.org/abs/1706.09516"),
("Lengerich et al. (2020). Purifying interaction effects with the functional ANOVA. AISTATS.","https://proceedings.mlr.press/v108/lengerich20a.html"),
("Agarwal et al. (2022). Hierarchical shrinkage for tree-based models. ICML.","https://proceedings.mlr.press/v162/agarwal22b.html"),
("Ma and Soriano (2016). Efficient functional ANOVA through wavelet-domain Markov groves.","https://arxiv.org/abs/1602.03990"),
("Maniwa et al. (2024). Boosting-based sequential meta-tree ensemble construction.","https://arxiv.org/abs/2402.06386"),
("Wundervald, Parnell and Domijan (2022). Hierarchical embedded Bayesian additive regression trees.","https://arxiv.org/abs/2204.07207"),
("Chen and Guestrin (2016). XGBoost. A scalable tree boosting system. KDD.","https://arxiv.org/abs/1603.02754"),
("Ke et al. (2017). LightGBM. A highly efficient gradient boosting decision tree. NeurIPS.","https://proceedings.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"),
("Lundberg, Erion and Lee (2018). Consistent individualized feature attribution for tree ensembles.","https://arxiv.org/abs/1802.03888")]
for i,(label,url) in enumerate(refs,1):
    p(f'<link color="#00685D" href="{url}">[{i}]  {label}</link>',8.4,11.8,3,"V")
end()
c.save()
if sys.argv[1:]==["--build"]:
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_bytes(stream.getvalue())
elif sys.argv[1:] or OUT.read_bytes()!=stream.getvalue():
    raise ValueError("Report changed or unexpected argument. Use --build to regenerate.")
print("Verified", OUT)
