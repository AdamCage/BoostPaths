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
OUT = ROOT / "output/pdf/AlignedRouteBoost.pdf"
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
c.setTitle("Finding shifted interactions in boosted decision tables")
c.setSubject("Threshold parity, adaptive support growth and external validation for binary classification")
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
    text(L,27,"Binary classification    /    CPU experiments    /    Internal studies 197-209",8,"V",MUTED)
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
methods = {"hybrid":"Growing (hybrid)","grow":"Growing (only)","refine":"Aligned",**LIBS}
external = dict(aligned="Aligned",**LIBS)


begin(1,"Learning interactions","Finding shifted interactions in\nboosted decision tables")
p("An analysis of parity screening, sequential growth and reference-based explanations",
  10.1,14,10,"V",MUTED)
h("Abstract")
p("A threshold interaction may be invisible to a single-feature split. Even on the correct set of features, using the wrong cuts can suppress the signal. We study a boosted classifier that ranks products of signs, updates their thresholds by a regularized Newton criterion and lets the resulting predicates compete with ordinary splits. We derive a population recovery result for independent coordinates with a two-level parity response. It motivates a search over the starting order followed by greedy additions. On a fixed grid with four random thresholds and 2,048 observations, this search recovered all four cuts and features in 128 of 128 trials, compared with 48 for a four-feature median start. On noise it frequently selected large supports.")
p("A separate prospective test fixed the earlier alignment classifier before the model developer received the final task list. On 25 new binary tasks the mean log loss was 0.44532, versus 0.44629 for CatBoost, 0.44925 for LightGBM and 0.44659 for XGBoost. Every adjusted paired interval crossed zero. The nine bounds for explanation metrics met the diagnostic tolerance. These results establish a controlled interaction mechanism while leaving general predictive superiority and human interpretability open.")
h("Why the starting order matters")
p("Consider four independent uniform inputs with true cuts at 1/8, 7/8, 1/8 and 7/8. A median sign agrees only weakly with its corresponding true sign. Multiplying four such proxies attenuates the covariance. In contrast, the three omitted signs each have absolute mean 3/4. The squared signal of a single median sign is therefore 729 times that of the four-way median product. When all four true cuts are medians, every strict subset instead has zero gain.")
# Linear lengths show the gain relative to the best starting order in each law.
text(L,y-8,"Initial gain by subset size",8.6,"VB",TEAL)
for j in range(4):
    x=L+174+j*80
    text(x+30,y-8,str(j+1),8.35,"VB",INK,"mid")
    for i,ratio in enumerate((9.**(-j),float(j==3))):
        ybar=y-29-18*i
        c.setFillColor(FAINT)
        c.rect(x,ybar,60,10,fill=1,stroke=0)
        if ratio:
            c.setFillColor(TEAL if i==0 else BROWN)
            c.rect(x,ybar,60*ratio,10,fill=1,stroke=0)
        value=("1","1/9","1/81","1/729")[j] if i==0 else str(int(ratio))
        text(x+30,ybar+2.1,value,7.85,"VB",INK if ratio<1 else HexColor("#FFFFFF"),"mid")
text(L,y-27,"Cuts at the outer eighths",8.45)
text(L,y-45,"All cuts at the median",8.45)
y-=57
note("Relative population gain of a median product using only true features, normalized within each row. Feature count increases from left to right. Numeric labels preserve small ratios.")
h("Two questions, two distinct experiments")
p("<b>Which signals can the search recover?</b> Sections 1-4 develop the criterion and test it first on known laws. Study 206 isolates the search. Study 207 embeds the search in a complete booster. Its target is a controlled comparison with the previous version and three libraries.")
p("<b>Does the method transfer?</b> Sections 5-7 report the fixed external study of AlignedRouteBoost, followed by separate development results for the growth variant. The new variant was designed after the prospective study. Crediting it with the older external results would break the evaluation design.")
note("Research manuscript for review. The study numbers refer to local protocols, code and journals. No public registration, acceptance or journal classification is claimed.")
end()


begin(2,"Method","1   Routing inside a boosted table")
h("1.1   A small search problem at each step")
p("Write f for the current logit, p for its logistic transform, g = y - p and h = max(0.000001, p(1 - p)). For a binary sign s, maximize the local quadratic improvement of an intercept plus a signed coefficient. The ridge penalty applies to the signed coefficient only. Set H = E[h] and G = E[g]. Eliminating the intercept gives twice the improvement over the best constant update,")
formula("D(s) = (E[gs] - G E[hs] / H)² / (H - E[hs]² / H + L).")
p("Here L is a positive ridge penalty. In the implementation, sums replace expectations and the ridge is on the sum scale. A sign product on a set of columns changes sign when an odd number of their threshold outcomes change. The final tree can learn a different mapping of those outcomes to children.")
h("1.2   From proposals to paths")
p("<b>Screen.</b> At most 24 active columns and 512 discovery rows enter the initial calculation. Center the gradients using curvature, scale to signed integers of magnitude at most seven and pack their signs and three magnitude planes into words. XOR combines the sign columns. Weighted population counts recover the quantized dot product. Testing all pairs, triples and quadruples takes 12,926 sign products at width 24. This ranking approximates the full Newton score.")
p("<b>Refine.</b> AlignedRouteBoost keeps up to two triples and two quadruples per shared anchor on a 16-unit scale, at 5, 8 and 11. For each proposal, histogram the signed gradient and curvature of the other factors along the chosen coordinate. Scan its admissible cuts and accept strict improvements of D. Two sweeps use up to 2,048 rows. The leading proposal can remap the coordinate grid for that tree if it exceeds a logarithmic charge. Reusing the pilot makes the charge heuristic.")
p("<b>Grow.</b> GrowingRouteBoost adds one midpoint proposal per order from one to four. Refine each seed, then try each unused feature and its admissible cuts as one extra factor. Accept the best strict improvement, refine again and continue up to order four. A singleton cannot change the final grid. The hybrid includes the earlier anchored candidates. The growth-only ablation omits them.")
p("<b>Route.</b> A shared transformation competes at each level. Parents may assign the resulting codes to children differently. Available predicates include axis thresholds, sums, differences, products, radii and multiway grids. A multivariate choice can have descendants. Each table uses at most five encoded inputs. This retains a small local explanation game.")
h("1.3   Fitting and selection")
p("Four paths use axis predicates. Two paths can adjust the grid every fourth round, starting at round one. The six paths use curvature-centered sibling contrasts with pruning weights, including one axis path that reuses its discovery labels for likelihood scoring. Validation chooses path lengths. Refitting and a common stabilization step precede prediction. The exact schedule and code are listed on page 10.")
end()

begin(3,"Theory","2   When a single sweep suffices")
h("2.1   An error bound for a single proposed sign")
p("Assume integrable g, nonnegative h and finite positive H. For input vector Z suppose E[g | Z] = E[h | Z](a + bt), where t is the true sign and b is nonzero. Use the curvature-weighted probability measure Q with density h/H relative to the data law. For candidate s define e as the smaller sum of the two conditional misclassification rates against t over the two orientations of s.")
p("<b>Lemma.</b> If both true classes have positive Q mass, then D(s) / D(t) is at most 1 - e. Consequently only the true sign and its complement attain the population optimum, up to null sets.")
p("<i>Proof.</i> Let V and W be the Q variances of t and s. Let C be the absolute Q covariance and set r = L/H. Substitution gives")
formula("D(s) / D(t) = (C/V)² (V + r) / (W + r)  ≤  C/V  =  1 - e.")
p("The expected absolute deviation from the mean of a sign equals its variance, so C is bounded by both V and W. These bounds imply the inequality. The final identity follows by conditioning on each class of t. This relates the ridge score to the binary classification identities in [5].")
h("2.2   Recovery on a known support")
p("<b>Theorem.</b> Let the signal inputs be independent uniforms in probability coordinates. Let t be a product of signs at interior quantiles q, with a two-level conditional gradient mean a + bt and constant positive h. Start all cuts at their medians. An exact population sweep over the correct support, visiting each coordinate once in any order, recovers every target quantile.")
p("<i>Proof.</i> Before the last visit, one untouched median sign remains among the other coordinates. Thus E[s] = 0 for every trial cut u. By independence the gain equals a positive constant times")
formula("(1 - 2 |u - q|)².")
p("Indeed each corrected factor contributes one to the correlation product. Each untouched factor contributes twice the distance of its true quantile to the nearer endpoint, which is positive. The unique optimum is q. On the final visit the true product is attainable. Any wrong cut disagrees on a region of mass strictly between zero and one. The lemma therefore completes the proof, including for a single coordinate.")
h("2.3   Scope of the argument")
p("For a finite deterministic grid a sufficient condition follows from concentration of the three moments of Y, s and Ys. Bound all candidates on the deterministic population path simultaneously. If each gap in the square root of the gain exceeds twice the uniform estimation error, induction preserves each maximizing cut on the sample. This can require a large sample when the first correlation is small.")
p("These conditions hold at the first logistic step for the pure parity law. A second signal can violate them. For a fair sign R independent of uniform X, take the response probability to be 0.5 + R(0.2 + 0.1 sign(X - 0.5)). The gain of the product at an endpoint is four times its gain at the breakpoint. The supplementary derivation gives the counterexample and a finite fixed-grid bound.")
end()

begin(4,"Theory and ablation","3   Finding the support by growing a seed")
p("<b>Proposition.</b> Under the pure model of Section 2, assume all inputs are independent and the conditional mean given all inputs uses an unknown nonempty support S of size at most four. The following population rule recovers S and its cuts. Choose the best nonempty median product up to order four, refine its cuts once and append the best strictly improving factor until no improvement remains or order four is reached.")
h("3.1   Why omitted factors can help")
p("Write m for the mean of a true sign, equal to 1 - 2q, and M(A) for the product of means in a set A. Any seed containing an irrelevant coordinate has zero gain. For a nonempty subset A of S the square root of the gain is proportional to the product of (1 - |m|) inside A and |m| outside A in S. The full support has positive gain. A winning seed therefore contains every zero-mean signal factor.")
p("Condition on this seed. The gradient mean now depends on its true parity with coefficient b times M(S minus A), which is nonzero. Section 2 gives the correct cuts. At the corrected sign, write V = 1 - M(A)². Its gain is")
formula("b² M(S minus A)² V² / (H V + L).")
p("Appending a missing signal at its true cut divides the squared omitted product by m² and cannot decrease V. The gain increases strictly. The lemma on the enlarged support makes that cut optimal. Adding an irrelevant sign with mean v multiplies the squared numerator by v² and cannot reduce the denominator. Induction proves the claim. This proof assumes exact population scoring throughout.")
h("3.2   Exact recovery in finite samples")
p("Study 206 used eight independent uniform inputs. The probability of a positive label was 0.5 plus 0.3 times the parity. The true support was drawn uniformly. We evaluated seven interior cuts in eighths and a mean-scale ridge of 0.01. The table gives simultaneous recovery of the four indices and all cuts in 128 repetitions at n = 2,048 with two sweeps at each stage.")
labels = {"median":"All medians","quarter":"Quarter cuts","eighth":"Outer eighths","mixed":"Two medians","random":"Random eighths"}
sims = {(r["case"],r["method"]):r for r in rows(206,"simulation",n="2048",passes="2")}
table(["Thresholds","Median 4","Anchors 4","Grow 1","Seed only","Grow all"],
      [[v]+[sims[k,m]["exact_count"] for m in ("median4","anchors4","grow1","seedall","growall")]
       for k,v in labels.items()],[24,15,17,13,16,15],("Random eighths",),19)
note("Median 4 always starts with four columns. Anchors 4 compares three common cut positions. Grow 1 starts with one column. Seed only searches every order without growth. Grow all permits adaptive additions. Two medians combines two median cuts with 1/8 and 7/8. These are exploratory simulations.")
end()


begin(5,"Simulation","4   A complete booster on known mechanisms")
p("Study 207 fixed a primary law with 24 independent Gaussian inputs and four uniformly chosen signal columns. Threshold quantiles were drawn independently between 1/8 and 7/8. The logit was 1.5 times the product of the four signs. Each of 16 repetitions used 5,120 training observations with 1,024 held out internally, then 4,096 independent test inputs. All six methods used six paths of up to 128 rounds. The round cap was shared. CPU differed.")
h("4.1   Prediction and reconstruction of the true function")
p("Risk averages Bernoulli cross-entropy against the true probability. For each sign product, the fields that flip relative to a reference are symmetric. Divide the logit difference for that term equally among them and sum across terms. This gives the exact reference Shapley target. For each model we used eight permutation pairs including reversals per reference, four training references and 32 test rows. Error is the mean sum of absolute deviations from that target.")
laws = {(r["case"],r["model"]):r for r in rows(207)}
table(["Model","Risk","Excess","Error","Off support","CPU (s)"],
      [[v]+form(laws["interior",k],"risk excess error off cpu",[5,5,4,4,2]) for k,v in methods.items()],
      [27,13,14,13,19,14],("Growing (hybrid)",))
note("Off support is the mean sum of absolute contributions outside the true feature set. Bayes risk was 0.47505. Permutation error for the true function itself was 0.3660. Exact local enumeration for the hybrid reduced its reconstruction error to 0.6592. The common permutation score reflects both model and estimator error.")
p("All eight prespecified upper endpoints were negative. Two-sided paired Student intervals adjusted for eight comparisons gave a risk difference of -0.01004 [-0.01632, -0.00377] against Aligned and -0.04773 [-0.08716, -0.00830] against CatBoost. Corresponding error differences were -0.0646 and -1.0104. Growth alone was supplementary.")
h("4.2   Sensitivity to the law")
table(["Risk","Hybrid","Aligned","CatBoost","LightGBM","XGBoost"],
      [[v]+[f"{float(laws[k,m]['risk']):.5f}" for m in ("hybrid","refine",*LIBS)]
       for k,v in (("partial","Two medians"),("edge","Outer eighths"),("varying","Fifth effect"),("main","Additive"))],
       [23,15,15,15,17,15],height=18.5)
note("The fifth-effect logit multiplies the four-way sign by 1.5 plus 1.25 times another sign. Additive uses four terms of magnitude 0.75. Both draw raw thresholds uniformly from -0.65 to 0.65. At outer eighths all three libraries have lower risk than the hybrid, despite its improvement over Aligned.")
end()

begin(6,"External evaluation","5   A prospective comparison across sources")
p("Study 201 fixed AlignedRouteBoost before its developer received the final source list. Source collection had started and the broad domains were known. The registration consists of local plans, program versions and file digests. There was no independently certified time stamp. Study 202 checked the CPU allocation rule on four familiar datasets. Study 203 then used 25 previously unseen collections.")
h("5.1   Units, splits and scoring")
table(["Source family","Tasks","Rows","Aligned","CatBoost","LightGBM","XGBoost"],
      [[v,t,n]+[f"{float(next(r['logloss'] for r in rows(203,panel=k,phase='tuned') if r['model']==m)):.5f}" for m in external]
       for k,v,t,n in (("catalog","Registries",9,"58,235"),("markets","Administration",8,"35,134"),
                       ("measure","Measurements",8,"54,290"),("all","All sources",25,"147,659"))],
      [22,9,12,13,14,16,14],("All sources",),20,8.05)
note("Task-macro log loss. The measurement family includes sport. The registry sources cover Europe and Australia. Administrative collections come from the United States and Colombia. Source-level results appear on page 9.")
p("The 117,720 development rows and 29,939 test rows had 6 to 16 original fields per task, represented by 6 to 72 numeric columns. Splits used time, groups or distinct profiles. Duplicate feature profiles could cross neither the outer nor the internal split. Two fits omitted 10% of available internal training profiles with protected references. Every task contributed its average of both scores on the entire test split. Neither the rows nor the two fits were counted as independent tasks.")
h("5.2   A minimum training budget for each library")
p("After warm-up, we measured the complete single-thread process CPU for the candidate on each fit. Each library tried its six fixed numerical configurations and, where possible, at least one with native categorical handling. Further deterministic proposals varied hyperparameters until total search CPU plus the six current refits reached the target or 512 trials. Discarded refits and overhead appear in total runtime only. The indivisible final trial and minimum set can overshoot the candidate budget.")
p("Each path allowed 768 rounds with patience 50. Validation determined the horizon and the top six within each library. Entropy weights allowed excess validation loss of the larger of 0.0005 and 1.5 divided by validation size. Test outcomes were excluded from tuning. Replays use the stored trial count, avoiding a different stopping point when machine load changes.")
h("5.3   Decision rule")
p("For each library compare paired task losses with two-sided t intervals at level 1 - 0.05/3. All upper endpoints must be negative before nine one-sided explanation comparisons can support the joint claim. Independent, exchangeable sources are approximate assumptions given shared regions, time shocks and purposive inclusion.")
end()

begin(7,"Results","6   Average risk and uncertainty")
def models203(phase):
    return {r["model"]:r for r in rows(203,phase=phase,panel="all")}

tuned,fixed = models203("tuned"),models203("fixed")
table(["Method","Log loss","Brier","ROC AUC","Rank","CPU (s)"],
      [[v]+form(tuned[k],"logloss brier auc rank cpu",[6,5,5,2,2]) for k,v in external.items()],
      [23,17,15,17,12,16],("Aligned",))
note("Primary regime with a CPU floor for each library. Mean rank uses log loss. Runtime includes training overhead. Smaller is better except for ROC AUC. CatBoost leads on Brier, AUC and rank.")
h("6.1   Paired differences in log loss")
effects = {r["rival"]:r for r in rows(203,"effects",phase="tuned",panel="all",metric="logloss")}
def axis(value):
    return L+97+(value+.011)*270/.016
top = y-12
line(axis(0),top+7,axis(0),top-69,MUTED,1.1)
for i,(k,v) in enumerate(LIBS.items()):
    yy=top-i*29
    r=effects[k]
    text(L,yy-3,v,9.25,"VB")
    for bound in ("low","high"):
        pos=axis(float(r[bound]))
        line(pos,yy-4,pos,yy+4,TEAL,1.35)
    line(axis(float(r["low"])),yy,axis(float(r["high"])),yy,TEAL,2)
    c.setFillColor(TEAL)
    c.circle(axis(float(r["delta"])),yy,3.8,stroke=0,fill=1)
    text(R,yy-3,f"{float(r['delta']):+.5f}     {r['wins']}/25 wins",8.6,"V",INK,"right")
for tick in (-.01,-.005,0.,.005):
    text(axis(tick),top-83,"0" if not tick else f"{tick:+.3f}",8,"V",MUTED,"mid")
y=top-95
note("Figure 1. Aligned minus each library, with 98.33% paired intervals. The vertical line denotes equal log loss. Negative differences favor Aligned. A win is a strictly smaller loss beyond numerical tolerance.")
table(["Rival","Lower limit","Upper limit","Median difference","Win sign test"],
      [[v]+form(effects[k],"low high",[6,6])+[med,pval] for (k,v),(med,pval) in zip(
          LIBS.items(),[("+0.000623","0.424"),("-0.001780","0.690"),("-0.002137","0.424")],strict=True)],
      [18,18,18,25,21],height=18,fs=8.4)
note("The final column shows two-sided, unadjusted sign-test p values across tasks. Interval limits refer to mean differences. Neither diagnostic replaces the prespecified joint criterion.")
p("The smallest mean loss did not meet any of the three superiority tests. Against CatBoost the median paired difference was +0.00062. Omitting the day-length forecast changed the mean difference to +0.00050. Omitting the tide residual task gave +0.00016. Removing the measurement family gave +0.00148. The negative difference against LightGBM survived every single-task and family deletion. The paired sign tests were also inconclusive.")
h("6.2   How tuning changed the comparison")
table(["Library","Trials","Median ratio","Peak ratio","Fixed loss","Tuned loss"],
      [[v,str(t),r,peak,f"{float(fixed[k]['logloss']):.6f}",f"{float(tuned[k]['logloss']):.6f}"]
       for (k,v),(t,r,peak) in zip(LIBS.items(),[(461,"1.395","7.880"),(5864,"1.003","1.056"),
                                               (3770,"1.005","1.164")],strict=True)],
      [19,12,19,15,17,18],fs=8.35)
note("Ratios use counted CPU divided by the candidate target. All 150 minimum budgets were met. Of 10,095 trials, 2,057 used native categories on 14 tasks. The fixed prefix cost 4.96, 0.61 and 1.02 CPU seconds on average in table order. Extra search increased the mean test loss of each library in this particular comparison.")
end()


begin(8,"Explanation and transfer","7   What the explanation checks measure")
h("7.1   A reference game that can be solved exactly")
p("For a target and a reference, define a coalition value as the logit after replacing the reference fields in that coalition by their target values. Linearity of Shapley values and the null-player property allow each additive table to be explained on its own inputs. Five encoded inputs per table imply at most 32 local coalitions. Grouping a one-hot field keeps its indicators together. The game is reference-dependent. It gives no causal interpretation.")
p("Study 203 used common permutations for all models. Compactness records the fraction of fields carrying 90% of absolute attribution mass. Stability records top-three overlap between refits. Masking compares the effect of replacing important fields with the effect for random fields. These measure different properties from the analytic reconstruction error in study 207.")
table(["Method","Fraction for 90%","Top-three overlap","Mask win rate"],
      [[v]+form(tuned[k],"fraction90 top3 mask_win",[4,4,4]) for k,v in external.items()],
      [24,25,27,24],("Aligned",))
note("Smaller fractions and larger overlap and masking scores are preferred. For tuned controls, all nine one-sided 1 - 0.05/9 upper bounds on harm were below 0.03. The largest was 0.02008. The predictive gate failed, so these checks are diagnostic. With fixed controls the overlap bound against XGBoost was 0.03291.")
p("Across Aligned fits, the weighted shares of trees with a multivariate split and with further branching below such a split averaged 31.9% and 28.5%. The maximum group sum discrepancy was below 1.6 times 10 to the power -14. In 86 tractable comparisons with full enumeration the largest individual discrepancy was below 6.3 times 10 to the power -15.")
h("7.2   Export and execution")
p("Study 204 stored each distinct coordinate map as a virtual column while tying all copies to the same input player. Predictions and sampled explanations were bitwise identical before and after serialization. Across eight models median warm speedups were 15.03 for one prediction, 2.11 for a batch and 1.92 for explaining 32 rows against one reference. On 1,096,409 training rows and 203,591 test rows the batch time fell from 885.6 to 411.7 ms. The measurements compare two implementations of the same predictor.")
h("7.3   Development transfer of the growth policy")
p("Study 208 reused 83 familiar tasks and the fixed six-configuration controls. Hybrid averaged 0.433822 versus 0.433700 for Aligned, 0.434291 for CatBoost, 0.437452 for LightGBM and 0.437855 for XGBoost. The hybrid minus Aligned difference was +0.000122 [-0.000067, +0.000311]. Its 40 wins, 30 losses and 13 ties offer insufficient support for replacing the original candidate.")
end()

begin(9,"Evidence by task","8   Where the external result comes from")
p("The table lists test log loss averaged over the two fits in study 203. The final column is Aligned minus CatBoost. The two highlighted measurements account for much of the mean advantage over CatBoost. Source identifiers match the loaders, split definitions and interactive report.")
import json
registry=json.loads((ROOT/"results/203/protocol.json").read_bytes())
points={(r["task"],r["model"]):float(r["logloss"]) for r in rows(203,"tasks",phase="tuned")}
data = []
for k in ("catalog","markets","measure"):
    for t in sorted(registry["panels"][k]):
        data.append([t,str(registry["data"][t]["n_test"])] +
                    [f"{points[t,m]:.5f}" for m in external]+
                    [f"{points[t,'aligned']-points[t,'catboost']:+.5f}"])
table(["Source","Test n","Aligned","CatBoost","LightGBM","XGBoost","Diff."],data,
      [19,10,14,14,15,14,14],("daylength","tidalres"),17.8,8.35)
note("First nine rows are registries, next eight administration, final eight measurements. Test n counts rows before averaging, with a common test set for both fits. Displayed differences use unrounded inputs.")
p("Daylength predicts the sign of a future deviation in day length using retrospective Earth orientation measurements. Tidalres compares future observed water height against an astronomical forecast. Their advantage need not extend to registries or unseen deployment periods.")
end()

begin(10,"Discussion and sources","9   Scope, limitations and reproducibility")
h("9.1   Related work and what remains open")
p("Lou and Obukhov [1] already discuss parity and one-pass backfitting in boosted decision tables. Their free-cell squared-error criterion can also recover cuts in an idealized known-support model. Classical boundary results [2], searches for logical tree predictors [3] and iterative forest interaction recovery [4] further limit broad novelty claims. Our focus is the ridge score for one sign, its starting order and the recovery argument when the support is unknown. A direct, cost-matched comparison with free-cell backfitting is still needed.")
p("The theorem requires independent inputs, a pure two-level conditional signal and exact population moments. Quantization, changing gradients, a finite pilot and multiple candidate selection can all break it. In study 206 on pure noise at n = 2,048, the all-order growth search selected 3.77 fields on average. Its single-step population log loss was 0.69620 versus 0.69336 for an intercept. With a weak singleton signal it selected excess fields in 110 of 128 trials. Growth requires effective stopping.")
p("<b>A first-step safeguard.</b> Study 209 tested a separate remedy on fresh samples. Under the constant Bernoulli null, condition on total positives. For each sign, double the smaller inclusive hypergeometric tail and cap it at one. Multiply by four times the number of grid signs of that order. A union bound over all four orders controls the probability of any acceptance at 0.05, including adaptive search on these labels. Choosing between a grown sign, a singleton and abstention gave 5 false splits in 384 null samples. All 1,661 exact four-way recoveries in 1,920 trials were retained. This argument does not cover later adaptive rounds.")
p("The external comparison covers binary tasks and three libraries [6-8]. It cannot establish performance in regression or multiclass prediction. The proxies and additive identities complement attribution methods [9]. User comprehension remains unmeasured. An independent benchmark such as [10], broader task sizes and matched search designs would test transfer.")
h("9.2   Reproduction")
p("Python 3.13.1 with NumPy 2.3.2, Numba 0.67.0, CatBoost 1.2.10, LightGBM 4.7.0 and XGBoost 3.4.1. The repository holds the lockfile, split and training digests, CPU ledgers, registered controls and all task-level scores. Some source snapshots require separate retrieval. The supplement at research/seal201/reproduce.md lists the replay commands. See research/seal201/gain.md and research/grow206/theory.md for proofs and research/seal201/related.md for the free-cell analysis.")
h("References")
refs=[
("Lou and Obukhov (2017). BDT. Gradient boosted decision tables. KDD, Algorithm 2.","https://yinlou.github.io/papers/lou-kdd17.pdf#page=3"),
("Elomaa and Rousu (2000). On the splitting properties of common attribute evaluation functions.","https://www.cs.helsinki.fi/TR/C-2000/1/"),
("Lau, Schikowski and Schwender (2024). logicDT. Machine Learning 113, 933-992.","https://link.springer.com/article/10.1007/s10994-023-06488-6"),
("Basu et al. (2018). Iterative random forests to discover predictive and stable high-order interactions.","https://arxiv.org/abs/1706.08457"),
("Powers (2011). Evaluation. Precision, recall, informedness, markedness and correlation, Eq. 22.","https://arxiv.org/abs/2010.16061"),
("Chen and Guestrin (2016). XGBoost. A scalable tree boosting system. KDD.","https://arxiv.org/abs/1603.02754"),
("Ke et al. (2017). LightGBM. A highly efficient gradient boosting decision tree. NeurIPS.","https://proceedings.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"),
("Prokhorenkova et al. (2018). CatBoost. Unbiased boosting with categorical features. NeurIPS.","https://arxiv.org/abs/1706.09516"),
("Lundberg, Erion and Lee (2018). Consistent individualized feature attribution for tree ensembles.","https://arxiv.org/abs/1802.03888"),
("Erickson et al. (2025). TabArena. A living benchmark for machine learning on tabular data.","https://arxiv.org/abs/2506.16791")]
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
