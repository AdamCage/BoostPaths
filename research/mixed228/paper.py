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
OUT = ROOT / "output/pdf/HiddenSwitch.pdf"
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
c.setTitle("Learning a split that changes which feature matters")
c.setSubject("From disagreement to conditional Newton updates and exact reference attributions")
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
    text(L,27,"Binary classification    /    CPU experiments    /    Internal studies 221-228",8,"V",MUTED)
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


begin(1,"Statistical learning   /   binary outcomes","Learning a split that changes\nwhich feature matters")
p("A conditional search for multivariate decision trees",13,18,14,"V",TEAL)
p("<b>Abstract.</b> A useful split can leave the label distribution unchanged in both children. It can still determine which variable predicts the label within each child. We study a binary threshold model with this property. Starting from two observable main effects, a known reduction to learning on disagreements exposes the hidden split. We derive a population recovery result with estimated thresholds, a conditional holdout check, and a Newton update that removes every function of the two expert signs in a local curvature metric.")
p("On a designed four-sign switch, a product search recovered all six relevant fields in 128 of 128 samples. The resulting ensemble reduced expected test log loss from 0.5944 to 0.5078 in a separate series. One four-leaf tree retained 99.92% of the mean reduction. On 108 previously examined datasets the direct tree never replaced a boosted trajectory. This contrast motivates a second experiment in which the same structure competes for individual boosting steps. With eight additional predictors, step competition reduced risk from 0.5715 to 0.4959 on new simulated samples. On the application panel the mean change was +0.00017, with a paired interval spanning zero.")

def box(mid,cy,label,width,selected):
    col=TEAL if selected else MUTED
    c.setFillColor(FAINT if selected else HexColor("#F3F5F7"))
    c.setStrokeColor(col)
    c.setLineWidth(.9)
    c.roundRect(mid-width/2,cy-13,width,26,5,fill=1,stroke=1)
    text(mid,cy-3,label,9,"VB",col,"mid",width-8)

y-=23
mid=W/2
for i in (-1,1):
    center = mid+i*119
    color = TEAL if i<0 else MUTED
    line(mid,y-13,center,y-51,color,1.3)
    text(mid+i*94,y-27,"positive" if i<0 else "negative",8.6,"V",color,"mid")
    for j in (-1,1):
        line(center,y-77,center+j*55,y-105,color,1.)
        box(center+j*55,y-118,("V" if i<0 else "W")+(" = -1" if j<0 else " = +1"),88,i<0)
    box(center,y-64,"Test the "+("first" if i<0 else "second")+" expert",154,i<0)
box(mid,y,"U = product of four threshold signs",243,True)
y-=148
note("Figure 1. In the example the root changes the next test. The response is balanced in either subtree. The four leaves have separate estimated logits. A local predicate reads at most four input columns.")
h("Scope of the evidence")
p("All experiments concern numeric binary classification. We separate fresh draws of a known law from diagnostic reuse of application data. A lower log loss is better. A paired difference is the proposed method minus its comparator. The repository includes the training code, protocols, row-level generation seeds, aggregated task results, an interactive example and independent arithmetic checks.")
note("Research manuscript for internal review. Experiments 221 through 228. The two learning strategies are SwitchRouteBoost and CompetingRouteBoost. No venue or publication status is implied.")
end()

begin(2,"01   /   statistical model","The selector is invisible in the marginal law")
p("Let V and W be independent, balanced threshold signs on two different fields. Let Z be a block of other features independent of both expert fields. The selector U is any sign determined by Z. Write p for the probability of U = +1 and m = 2p - 1. Let R = 2Y - 1 for a binary label Y. For a positive logit magnitude b define")
formula("T = (V + W + U(V - W)) / 2,      P(Y = 1 | X) = logistic(bT).")
p("The conditional mean of R is kT with k = tanh(b/2). The rule uses V if U is positive and W otherwise. In the controlled experiment U is a product of four independently shifted signs. Their cuts lie between the first and third quartiles, giving |m| at most 1/16. The expansion of T contains fifth-order terms.")
h("Proposition 1. Two visible fields and an invisible root")
p("If 0 &lt; p &lt; 1, each expert has a univariate label signal with an identifiable orientation. The entire selector block is independent of the label. With Xv and Xw denoting the expert fields, the conditional means are")
formula("E[R | Xv] = kpV,        E[R | Xw] = k(1 - p)W,        E[R | Z] = 0.")
p("<b>Proof.</b> In the first expectation the unused expert has zero mean and the event selecting V is independent of its value. The second follows by exchange. Conditional on Z the selected sign remains balanced. The last mean determines the law of a binary response. Thus any measurable split using Z alone has zero population label gain at the root. This statement allows wider tests involving an expert to carry information.")
h("How much information is missing?")
p("On agreements, T is fixed by the two signs. On disagreements the conditional mean of R given the signs is kmV. The two events each have probability one half. Writing H for binary entropy in nats, the excess of the best possible loss given V and W over the loss given all inputs is")
formula("0.5 [ H((1 + km) / 2) - H((1 + k) / 2) ].")
p("For b = 1.4 and our shifted cuts, this ranges from 0.09754 to 0.09789 nats. The gap compares information sets. It is not a bound on the performance of a learner that can inspect Z. At an endpoint p = 0 or p = 1 one expert vanishes from the model. Close to these endpoints, finding the weaker expert becomes difficult.")
h("A known reduction")
p("On disagreements D between V and W, we have T = VU. The signed target VR then has conditional mean kU. Predicting (1 + VR)/2 on D is precisely the binary deferral reduction described by Clivio et al. [1]. The next question is whether a product split remains identifiable after estimating both expert signs from data.")
end()

begin(3,"02   /   identification","What survives imperfect expert thresholds?")
p("Condition on the inner training sample. For a new observation, A and B denote fitted signs on the correct two fields, ordered to match V and W. Their threshold errors need not agree. Define rA = E[AV], rB = E[BW] and d = P(A differs from B). Suppose d is positive.")
h("Proposition 2. A centered score identifies the rule")
p("On the fitted disagreement event D, the pseudo-response AR has conditional mean")
formula("E[AR | Z, D] = k [rA - rB + (rA + rB)U] / (4d).")
p("If both alignments are positive, 0 &lt; p &lt; 1 and the dictionary contains U, maximizing the squared centered covariance of AR with a candidate sign s(Z), divided by the variance of s plus any common nonnegative ridge, recovers the selector up to orientation. The signed association with AR resolves orientation.")
p("<b>Proof.</b> The product of A with the indicator of disagreement is (A - B)/2. The cross moments E[AW] and E[BV] vanish. Disagreement is independent of Z. Substitution of the label mean and division by d gives the displayed formula. In particular E[ARU | D] = k [p rA + (1 - p) rB] / (2d), which is positive.")
p("For the optimization, let v and v0 be the variances of s and U. Let c be the nonzero slope of the conditional mean above. Since U and s are signs, |Cov(U,s)| is bounded by E|U - EU| = v0. Exchanging the signs gives a bound of v. Under the conditional law given D, with zero score for constants,")
formula("Cov(AR,s)² / (v + ridge)  ≤  c² min(v,v0)² / (v + ridge).")
p("The bound increases up to v0 and decreases thereafter. U attains it at v0. Equality there requires s to equal U or its negative almost surely, by equality in the covariance bound. This proof includes nonzero mean selectors and unequal error rates.")
h("From a function to its input fields")
p("For independent continuous coordinates on their quantile scales, two products with orientations e and f and cut vectors q and r have an elementary inner product. Assign a zero cut to an omitted coordinate. All included cuts are interior.")
formula("E[Us] = e f  product over j of (1 - 2 |qj - rj|).")
p("This follows by counting the probability of falling between each pair of cuts. Unit absolute agreement requires identical supports and cut quantiles. Physical thresholds can be ambiguous in gaps of zero mass. A finite search can miss the population optimum through subsampling, shortlist truncation or field misidentification.")
h("The role of disagreement")
p("If the expert signs are exact, the conditional mean of AR given Z on all rows is k(1 + U)/2. Restricting to disagreements removes the intercept and doubles the slope. It also removes half of the observations in expectation. Study 224 controls the number retained so that a change in sample size cannot by itself explain the contrast.")
end()


begin(4,"03   /   procedure","Learning and checking one candidate")
p("The model fits two signs and a selector using the inner training set. It then checks a single directed hypothesis on validation outcomes. This separation is important because the dictionary contains many more candidates than a univariate scan.")
h("Training search")
p("<b>1. Choose experts.</b> Use the strongest regularized, squared centered label scores for threshold signs on two different original fields. Reject thresholds leaving fewer than one sixteenth of the sampled rows on either side. Use at most 24,576 rows for this screening step. Orient each sign toward the positive class.")
p("<b>2. Search the remaining fields.</b> On at most 4,096 disagreement rows, form AR. Keep up to 24 remaining columns. Evaluate one- to four-sign products at three starting quantiles using packed bits. Shortlist eight candidates per order and starting point. Refine cut positions and the field set, then orient the winner by its signed training association. The marginal ablation uses R on the general training sample. The axis ablation limits selector size to one.")
p("<b>3. Fit the tree.</b> Test the learned selector in the root. Use A or B in its two children. Estimate log odds in each leaf with a pseudocount of one per class. These four logits can differ between subtrees even on rows where A and B make the same binary prediction.")
h("Proposition 3. Conditional false admission bound")
p("On independent validation inputs let d be A times the fitted selector sign. Within each of the two disagreement directions, subtract the mean of d to obtain w. Set w to zero on agreements. For Q positive, admit the contrast if")
formula("S = sum(w R)  >  sqrt(2 Q log(1 / alpha)),      Q = sum(w²).")
p("Condition on the training procedure and all validation inputs. Assume the labels are conditionally independent and their probabilities are constant within each disagreement direction. Under this null, the probability of admission is at most alpha. Indeed, S has zero conditional mean by centering. The range of each term has length 2|w|, so Hoeffding's inequality gives an upper tail bounded by exp(-x²/(2Q)). Set x to the stated threshold. For Q zero, the procedure abstains.")
p("If the latent expert response is T, the conditional mean under our model is k(Q - 2L), where L sums |w| over disagreement rows with d different from T. This follows from wd = |w| and sum(wd) = Q. When L is zero and b = 1.4, Q of at least 83 gives a lower power bound of 0.95 at alpha = 0.01 by the same lower tail argument.")
note("The null can fail on ordinary tables with unrelated predictors. The proof covers one fixed orientation and split. It does not justify choosing orientation on validation labels or automatically apply to label-stratified sampling. The longer proof in research/switch221/theory.md also bounds the effect of preliminary threshold errors.")
end()

begin(5,"04   /   controlled task","A root without a change in class balance")
p("Study 221 drew 128 independent training samples with 24 randomly positioned inputs under the silent law of Section 1. We used 4,096 search, 1,024 validation and 4,096 test rows per sample. On each sample we recorded the expert columns and whether the correct subset of four selector fields was recovered. Routing error counts a wrong field even when both experts predict the same sign.")
tbl = []
for m,label in (("switch","AR on disagreements"),("marginal","Original labels"),("axis","One selector field")):
    r=one(221,case="silent",model=m)
    tbl.append([label,str(round(float(r["both"])*128)),str(round(float(r["passed"])*128)),*form(r,"error risk",[5,5])])
table(["Search","All six","Admitted","Route error","Tree loss"],tbl,[40,13,16,16,15],("AR on disagreements",))
note("Table 1. All three procedures recovered the two expert fields in all 128 samples. The main rule passed the contrast check in 0 of 128 pure-noise samples and 1 of 128 additive controls.")
h("An independent set of draws from the same mechanism")
p("In study 222 each ensemble has six paths, with up to 128 rounds per path. SwitchRouteBoost proposes one additional four-leaf tree. It replaces the worst path if its contrast passes at 0.01 and it beats the best path by more than one total validation nat. We then transfer the physical cuts to the nearest full-data gaps and refit the leaves. Path weights and a fieldwise adjustment use the baseline procedure. The direct search adds computation.")
data=[]
for m,label in (("switch","SwitchRouteBoost"),("scaled","ScalePathBoost"),("axis","Axis control"),("marginal","Marginal control"),*LIBS.items(),("hybrid","GrowingRouteBoost")):
    r=one(222,case="silent",model=m)
    data.append([label,*form(r,"risk observed error cpu",[5,5,4,2])])
table(["Estimator","Risk","Log loss","Attr. error","CPU sec"],data,[39,15,15,16,15],("SwitchRouteBoost",))
note("Table 2. Means on 16 fresh samples. Risk uses true test probabilities. Log loss uses sampled labels. Bayes risk is 0.49736. Attribution error uses a common permutation budget. CPU time was measured without an equal-time cap.")
p("All 12 upper limits of paired two-sided t intervals were negative under a 0.05 familywise Bonferroni correction for two outcomes and six comparators. GrowingRouteBoost was an additional comparison. The estimated risk reduction against ScalePathBoost was 0.08653 nats, with adjusted interval [0.07724, 0.09582]. In a simpler one-field regime LightGBM achieved lower loss than our model, 0.45564 versus 0.46400.")
end()

begin(6,"05   /   ablations","Separating the label, sample and learner")
p("Study 224 used 64 further silent samples. The same two expert signs were fitted on 4,096 training rows. We crossed the target with the training subset. A random subset of all training rows was matched to the number of disagreements. The four product searches used the same field and cut search procedure. Six conventional classifiers learned binary expert correctness on precisely the same disagreements as the main search.")
data=[]
for m,label in (("D_AR","Product, disagreements, AR"),("D_R","Product, disagreements, R"),("all_AR","Product, random subset, AR"),("all_R","Product, random subset, R"),*((a+"_"+str(d),b+", depth "+str(d)) for a,b in LIBS.items() for d in (4,8))):
    r=one(224,model=m)
    data.append([label,*form(r,"error",[5]),*(["-","-","-"] if m=="D_AR" else [*form(r,"delta high",[5,5]),r["wins"]])])
table(["Selector","Error","Diff.","Upper limit","Wins"],data,[46,14,13,17,10],("Product, disagreements, AR",),18.6,8.35)
note("Table 3. Error is the fraction routed to the wrong field. Differences and wins refer to the first row minus its comparator. The intervals use 64 independent units, with a two-sided Bonferroni correction for nine comparisons.")
p("Eight upper limits fell below zero. The joint criterion failed because the contrast with a random subset using AR was inconclusive. This is compatible with the model. With ideal experts, E[VR | Z] = k(1 + U)/2 even before filtering. The labels already carry selector information after multiplication. Conditioning on disagreements doubles the slope.")
h("How much of the gain comes from the ensemble?")
p("Study 225 isolated the 16 selected silent trees from study 222 after examining the ensemble results. The standalone tree had risk 0.507905 versus 0.507839 for the ensemble. The selection procedure still needed six alternative paths. These figures cannot be used to claim training cost savings.")
p("For each of 32 test examples, average reference Shapley values over four training anchors, then sum absolute feature errors against the analytic true-logit game. Exact errors were 0.15273 for the tree and 0.16312 for the ensemble. With 16 common permutations per reference the estimated errors were 0.57722 and 0.57325. The ordering reversed. The exact allocation explains the fitted function relative to an anchor. Its agreement with the data law is a separate property.")
end()


begin(7,"06   /   boosting","From replacing an ensemble path to one step")
p("Study 223 tested the direct tree on 108 previously examined binary tasks. Across two fits per source, 202 of 216 searches proposed a rule. The contrast passed in 31. Every one of these 31 trees lost to the best single path before the one-nat safety margin was applied. The smallest total deficit was 22.42 nats. The direct rule therefore left every prediction unchanged. A useful interaction might still explain part of a residual.")
h("An update specific to the switching component")
p("At current logits F, let g be the response minus the fitted probability and let h be its Bernoulli curvature, floored at 0.000001. For an estimated selector S let w be zero on agreements. Within each disagreement stratum A = a let w equal A times S minus its appropriately signed weighted mean. Equivalently, on that stratum")
formula("w = a [ S - sum(h S) / sum(h) ].")
p("For any function v of A and B, sum(h w v) vanishes because v is constant within each stratum. A single projected Newton update solves a local ridge problem. Before shrinkage, its coefficient is")
formula("beta = sum(g w) / [4 + sum(h w²)].")
p("We compare four steps at the same prefix. The ordinary baseline tree uses its existing path recipe. A four-cell update on (A,B) ignores S. A switch update fits four independent values defined by the root and the selected expert. The projected step uses beta times w. For each new cell, the unconstrained value is its gradient sum divided by four plus its curvature sum. Each alternative is rescaled to a maximum magnitude of at most four, then multiplied by 0.24. Choose the lowest training log loss after the trial step. Ties favor the original tree.")
h("An intervention on a fixed prefix")
data=[]
for m,label in (("pair","Pair only"),("switch","Switch tree"),("contrast","Projected contrast"),("compete","Competition")):
    q=one(226,case="real",stage="quarter",model=m,rival="next")
    t=one(226,case="real",stage="last",model=m,rival="next")
    data.append([label,*form(q,"delta low high",[6]*3),*form(t,"delta",[6])])
table(["Candidate","Quarter","Lower","Upper","Last step"],data,[31,17,17,17,18],("Competition",))
note("Table 4. Study 226. Changes from the ordinary step on the same path. Limits describe the quarter point only. Each of 108 tasks receives equal weight. The last-step interval for competition includes zero.")
p("Competition improved the early step on 60 tasks and worsened it on 26. In 32 fresh silent samples it selected the projected direction every time. In 32 samples with an additional 1.5U logit term it always chose the switch tree. Only a full trajectory can show whether repeated choices preserve these effects.")
end()


begin(8,"07   /   real data","An early advantage did not persist")
p("Study 227 lets these candidates compete in every round of the second of six trajectories in ScalePathBoost. The expert signs and the selector come from the inner training sample. Newton coefficients depend on the current margins. A validation curve determines path length. On refitting we transfer physical thresholds and let the candidates compete again at each round. The other five paths are unchanged before ensemble assembly.")
p("The 83 development and 25 transfer tasks were previously examined. Each task contributes two fits with the same held-out test objects. Experiments preserve the previous designs, split hashes, label definitions and preprocessing. Both fits are combined within a task. Source means are equally weighted. The library comparison [6-8] uses six fixed settings per task. Additional candidate search is an unmatched computational expense.")
data=[]
for m,label in (("all","CompetingRouteBoost"),("scaled","ScalePathBoost"),("switch","Switch step only"),("pair","Pair step only"),*LIBS.items()):
    d=[one(227,panel=k,model=m) for k in ("develop","transfer","all")]
    data.append([label,*[form(v,"logloss",[6])[0] for v in d],*form(d[-1],"auc top3",[4,4])])
table(["Method","83 tasks","25 tasks","Pooled","AUC","Top 3"],data,[34,15,15,15,10,11],("all","CompetingRouteBoost"),19,8.05)
note("Table 5. The first three numeric columns show log loss. ROC AUC and overlap of the top three attributed fields are pooled. Higher values are preferred for both of the last two columns.")
h("The choices changed materially")
p("Of 45,288 final second-path steps, 42,703 were ordinary, 1,015 used the expert pair, 1,169 used a switch tree, and 401 used the projected contrast. At least one alternative entered 190 of 216 fits. Allowing all candidates shortened the trajectory from 50,954 total rounds in the original implementation. The mean test change versus ScalePathBoost was +0.000171 with a descriptive 95% paired interval from -0.000080 to +0.000422. Forty-two tasks improved, 57 worsened and nine tied.")
p("Against CatBoost, the mean change was -0.000643 with interval [-0.003220, +0.001934]. Only 46 tasks improved. The intervals versus LightGBM and XGBoost also included zero. Reusing the same tasks during method development limits the interpretation of all these intervals.")
h("Why the two studies can disagree")
p("An intervention on a fixed prefix holds the path to that point constant. A repeated choice changes subsequent residuals, split proposals, stopping times and mixture weights. Training loss also rewards flexible candidates. These data offer no general reason to replace the original method on a new application.")
end()

begin(9,"08   /   stress test","A switch with additional predictive signals")
p("Study 228 adds eight independent balanced signs to the silent logit. Each has coefficient 0.35 in the primary mixed law. In a second law, dominant, the first coefficient rises to 1.65. The paired laws use the same test features and uniforms for outcome generation. There are 16 new draws per law, with the same sample sizes and prediction and attribution targets as in study 222.")
data=[]
for m,label in (("all","CompetingRouteBoost"),("scaled","ScalePathBoost"),("pair","Pair step only"),("direct","Direct replacement"),*LIBS.items(),("switch","Switch step only")):
    q=one(228,case="mixed",model=m)
    d=one(228,case="dominant",model=m)
    data.append([label,*form(q,"risk error",[5,4]),*form(d,"risk error",[5,4])])
table(["Method","Mixed risk","Attr. error","Dominant risk","Attr. error"],data,[34,16,15,20,15],("CompetingRouteBoost",),19,8.05)
note("Table 6. Expected log loss and common-budget attribution error. Bayes risks on these test inputs were 0.47608 and 0.40780. The last row is a supplemental ablation excluded from the primary family.")
p("In the mixed law all 12 upper limits were negative against the six primary controls using the corrected intervals from Section 4. Risk decreased by 0.05550 nats relative to direct replacement and by 0.07562 relative to ScalePathBoost. In this setting a single four-leaf tree cannot represent the independent additive terms. Restricting competition to the ordinary step and switch tree was almost as accurate and reduced attribution error. We cannot attribute the primary advantage to the projected step alone.")
h("An identifiable failure before any tree is grown")
p("Let H denote the additive logit and let k be the expectation of tanh((1.4 + H)/2). Simultaneous sign reversal preserves label balance within each regime. The signed correlations for the expert fields are pk and (1 - p)k. For an additive sign Xj, the correlation is E[Xj tanh((1.4 + H)/2)]. Enumeration of the 256 additive patterns gives a sharp change in ranking.")
p("The mixed experts have correlations from 0.247 to 0.280 against 0.109 for each additive field. The dominant field reaches 0.489 against at most 0.204 for either expert. It displaces one true expert even in the population screen. Both experts and all four selector fields were recovered 16 times in the mixed law. The dominant field entered all 16 fitted pairs in the second law, alongside just one true expert. The selector still used the correct four fields in 11 cases.")
note("The other trees retain access to all features. The ranking failure restricts the proposal and does not impose a lower bound on the loss attainable by the ensemble.")
end()

begin(10,"09   /   discussion","Prior work, limits and reproducibility")
p("Learning who is right when experts disagree has a direct precedent in the binary reduction of Clivio et al. [1]. Jordan and Jacobs [2] learn hierarchical mixtures with probabilistic gates. Model-based recursive partitioning [3] looks for changes in fitted parameters across covariates. Interaction forests [4] include a two-field qualitative partition akin to sign parity. Pure interactions and uninformative first splits have also been studied in regression forests [5].")
p("Our research question concerns a narrower setting. Two estimable threshold effects can reveal a hidden multivariate split. We quantify the impact of errors in these thresholds, evaluate a restricted product dictionary, and compare direct replacement with a switch that competes for individual boosting steps. A change in the best expert can survive even when a strong additive feature displaces one candidate. Correct recovery of the original expert pair is then impossible under the initial ranking.")
h("What would strengthen the evidence?")
p("Run matched-budget comparisons against model-based partitioning, interaction forests, learned mixtures and stronger deferral estimators. Assess more than one pair when main effects compete. Reserve unseen source families, increase the number of draws, vary correlation between blocks and assess thresholds under distribution shift. Native categorical data, regression, human comprehension and causal validity are outside the current evidence.")
h("Reproducing the evidence")
p("Run the following checks from the repository root with Python 3.13. The full training replay needs the locked environment and the previous real-data caches. The source guide is research/mixed228/reproduce.md. The offline example in results/221/Switch.html enumerates 64 choices. Reported field allocations use reference Shapley values. See [9] for related tree methods.")
formula("python -BS research/switch221/verify.py")
formula("python -BS research/step226/check.py")
formula("python -BS research/mixed228/verify.py")
h("Selected references   /   linked originals")
refs=[
("Clivio et al. (2025). Learning to defer for causal discovery with imperfect experts.","https://arxiv.org/abs/2502.13132"),
("Jordan and Jacobs (1994). Hierarchical mixtures of experts and the EM algorithm.","https://doi.org/10.1162/neco.1994.6.2.181"),
("Zeileis, Hothorn and Hornik (2008). Model-based recursive partitioning.","https://doi.org/10.1198/106186008X319331"),
("Hornung and Boulesteix (2022). Interaction forests. Computational Statistics &amp; Data Analysis.","https://doi.org/10.1016/j.csda.2022.107460"),
("Blum et al. (2025). Pure interaction effects unseen by random forests.","https://doi.org/10.1016/j.csda.2025.108237"),
("Prokhorenkova et al. (2018). CatBoost. Unbiased boosting with categorical features.","https://arxiv.org/abs/1706.09516"),
("Ke et al. (2017). LightGBM. A highly efficient gradient boosting decision tree.","https://proceedings.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"),
("Chen and Guestrin (2016). XGBoost. A scalable tree boosting system.","https://arxiv.org/abs/1603.02754"),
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
