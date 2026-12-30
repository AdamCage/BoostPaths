"""A reproducible, self-contained technical note for the explanatory part of 240."""
from fractions import Fraction
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.cube240.moments import verify, weight
from research.shift239 import paper as layout
from research.shift239.paper import (INK, MUTED, TEAL, FAINT,
                                     L, R, c, p, note, h, line, text, table, formula)

OUT = ROOT/"output/pdf/ReferencePairs.pdf"
c.setTitle("Complementary reference rows for Shapley explanations")
c.setSubject("Sampling error for exact reference games, a sharp bound and a binary estimator")
c.setAuthor("BoostPaths research draft")


def start(n,topic,title):
    layout.begin(n,topic,title)


def end():
    n,y=layout.page,layout.y
    print(f"Page {n}, free column {y-54:.1f} pt")
    if y<52:
        raise ValueError(f"Page {n} overflow")
    line(L,43,R,43)
    text(L,27,"Statistical interpretation    /    Study 240    /    Finite reference sets",8,"V",MUTED)
    text(R,27,f"{n:02d}   /   06",8,"VB",TEAL,"right")
    c.showPage()


def intro():
    start(1,"Technical note","Complementary reference rows\nfor Shapley explanations")
    p("An exact explanation for a fixed reference row can still vary when that row "
      "changes. How much uncertainty remains after averaging a finite sample of "
      "references?",12.5,17,14,"V",TEAL)
    h("Abstract")
    p("For a fixed prediction function with independent input fields, we express "
      "the mean squared error of a finite average of reference-based Shapley values "
      "as a weighted sum of functional ANOVA variances. With q independent references "
      "the sharp upper bound is 3 Var(f)/(2q). Pure two-field interactions attain it. "
      "For binary inputs we pair each reference with its bitwise complement. If "
      "the background distribution is invariant under complementation, this procedure "
      "reduces the error at every target with a nonzero population explanation. "
      "For independent fair bits the sharp bound becomes Var(f)/q.")
    p("We also show why smoothing leaf corrections in a decision table is insufficient "
      "to control attribution magnitude. In a four-bit example the sum of squared "
      "differences across edges falls by 24%, while the expected squared norm of the "
      "explanation increases for every reference sample size. Exact arithmetic checks "
      "on finite spaces accompany the proofs.")
    h("Why complementary rows work")
    y=layout.y
    for i,(name,pattern) in enumerate([("Target x",[0,1,1,0,1,1]),
                                       ("Reference z",[0,0,1,1,0,0]),
                                       ("Complement",[1,1,0,0,1,1])]):
        yy=y-20-26*i
        text(L,yy,name,9.3,"VB",INK)
        for j,b in enumerate(pattern):
            xx=L+117+j*62
            same = b==[0,1,1,0,1,1][j]
            c.setFillColor(FAINT if same and i else INK if not i else TEAL)
            c.rect(xx,yy-5,56,22,stroke=0,fill=1)
            text(xx+28,yy+1,str(b),10,"VB",TEAL if same and i else layout.HexColor("#FFFFFF"),"mid")
    layout.y-=88
    note("Figure 1. Each target bit matches exactly one of the two reference bits (pale cells). "
         "That bit contributes zero in the corresponding game. The two contribution vectors "
         "therefore have disjoint support, regardless of the model.")
    h("Scope")
    p("The bounds concern sampling of reference rows. Every individual game uses exact "
      "coalition values. The estimator can be applied after fitting a binary classifier, "
      "including a model whose explanation is computed table by table. The results "
      "concern the feature contributions. The scalar baseline requires separate analysis.")
    note("Research draft. The note derives properties of the reference estimator. The tabular "
         "comparisons in Study 240 use a different, fixed evaluation design.")
    end()


def setup():
    start(2,"Estimand and decomposition","1   Separating two sources of variation")
    p("Take a fixed score f with finite second moments on all hybrid inputs used here. "
      "For a target x and a reference z, "
      "a coalition T receives the value of f on a hybrid row that takes the fields "
      "in T from x and the remaining fields from z. A field may be a whole block "
      "of variables. Define P(x,z) as the vector of Shapley values, each equal to "
      "the expected marginal change on inserting its field in a uniform random order.")
    h("One target, several references")
    p("Write X for a random target, Z for a reference and U(x) for the mean of P(x,Z) "
      "over Z. Given q independent references, average their q contribution vectors at "
      "the same x to obtain P<sub>q</sub>(x). We measure squared Euclidean error relative "
      "to U(x). For any background law independent of the target, conditioning on X "
      "and using the variance of a sample mean gives")
    formula("q E ||Pq(X) - U(X)||² = E ||P(X,Z)||² - E ||U(X)||².")
    p("This is an error relative to a specified reference distribution. It can be "
      "nonzero even when the baseline and contributions exactly sum to the score for "
      "every reference. Conversely, a small error need not indicate that the "
      "specified background is appropriate for the application.")
    p("For example, consider the score 3x<sub>1</sub> - x<sub>2</sub> on fair binary inputs. "
      "A single game returns contributions 3(x<sub>1</sub> - z<sub>1</sub>) and "
      "-(x<sub>2</sub> - z<sub>2</sub>). Exact evaluation still leaves the sampled row z in "
      "both expressions. Averaging over the population replaces each reference bit by 1/2.")
    h("Product inputs and functional ANOVA")
    p("For the integrated bounds take X and Z as independent copies from the same "
      "product distribution over p fields. Decompose f into a constant and orthogonal "
      "components f<sub>S</sub> indexed by nonempty sets S of fields. Each component "
      "integrates to zero in each of its own fields for almost every choice of the "
      "others. It is the conditional expectation of f given those fields minus the "
      "components on strict subsets, including the mean. Denote the variance of each "
      "component by V(S). Their sum equals Var(f).")
    h("A useful orthogonality identity")
    p("For each nonempty S and each subset T of S, evaluate f<sub>S</sub> at X on T "
      "and Z on the remaining fields of S. Call this hybrid Y(S,T). Every such variable "
      "has second moment V(S). Distinct pairs of indices yield orthogonal variables.")
    p("<b>Proof.</b> At least one coordinate of one independent copy occurs in just "
      "one factor of their product. Integrating out this coordinate gives zero by the "
      "zero-integral property. This also covers overlapping sets of fields. The "
      "identity is a specialization of the hybrid moment calculation in [1].")
    note("Throughout, the query and all reference draws are independent of any training randomness. "
         "The statements can equivalently be read conditionally on a fixed fitted model.")
    end()


def integrated():
    start(3,"Integrated error","2   Which interaction orders cost the most?")
    p("For a component of size m, let C(n,k) be a binomial coefficient and define")
    formula("a(m) = (2/m) sum from k = 0 to m - 1 of 1/C(m - 1, k).")
    formula("b(m) = a(m) - 1/m.")
    h("Theorem 1. Sampling independent references")
    p("The integrated mean squared vector error is the sum of b(m) V(S)/q over "
      "nonempty S, with m the size of S. In particular it is at most 3 Var(f)/(2q). "
      "For a nonconstant score equality holds exactly when all nonzero variance "
      "components have order two.")
    p("<b>Proof.</b> For a player i in S, the restriction of a uniform permutation "
      "to S remains uniform. A particular preceding set T of size k in S excluding i "
      "has probability 1/[m C(m-1,k)]. Its marginal contribution is the difference "
      "of Y(S,T with i added) and Y(S,T). Every hybrid appears once in this linear "
      "combination. Orthogonality gives a second moment of a(m) V(S)/m for this player. "
      "This calculation is the squared row norm of the Shapley operator [2] times V(S).")
    p("Averaging conditional on X leaves only the all-target term, with coefficient "
      "1/m. Its second moment is V(S)/m². Sum over the m players, then sum the "
      "orthogonal components. The two terms in the identity on page 2 thus have "
      "coefficients a(m) and 1/m. Their difference gives b(m).")
    p("The first three values of b are 1, 3/2 and 4/3. For m at least four, all "
      "m - 2 interior binomial coefficients in row m - 1 are at least m - 1. "
      "Consequently b(m) is at most (5 - 2/(m - 1))/m, strictly below 3/2. "
      "A product of two independent fair signs attains equality.")
    def row(m):
        a = weight(m,1)
        return [str(m),str(a),str(a-Fraction(1,m)),str(a-Fraction(2,m))]
    table(["Order m","One game a(m)","Independent b(m)","Paired a(m) - 2/m"],
          [row(i) for i in range(1,7)],[82,119,132,147],accent=("2","3"),height=18.5)
    note("Table 1. Coefficients of V(S) in the second moment of one game, and in q times the "
         "integrated error. The last column requires independent fair bits. Bold rows attain "
         "the maximum in that column.")
    p("For q = 150 the integrated root mean squared error is at most 10% of the "
      "standard deviation of the score. This statement averages over the target "
      "and the references. The error at a particular input can be larger.")
    end()


def pairs():
    start(4,"A paired estimator","3   Complementary binary references")
    p("For this section fix any binary target x. Each field is a single binary player. "
      "Suppose the background is invariant under simultaneously flipping all bits. "
      "The fields may be dependent. Take q = 2k and draw k independent background "
      "rows. Pair each row z with its complement 1 - z. Compute both exact games "
      "in each pair and average all q vectors. Denote the result by A<sub>q</sub>(x).")
    h("Theorem 2. Pointwise reduction at equal evaluation count")
    p("Both estimators have mean U(x). At every binary target, the reduction in mean "
      "squared error is exactly the squared norm of the population explanation divided "
      "by q. The identity also holds separately for each coordinate.")
    formula("E ||Pq(x) - U(x)||² - E ||Aq(x) - U(x)||² = ||U(x)||² / q.")
    p("<b>Proof.</b> Symmetry gives both members of a pair the correct marginal "
      "distribution. For each field exactly one member matches the target on that "
      "field. In its game inserting the field changes no input, so its contribution "
      "vanishes. Thus the product of the two contributions is identically zero. "
      "For a coordinate with second moment M and mean u, the pair average has second "
      "moment M/2. From k independent pairs its estimated mean has variance "
      "(M/2 - u²)/k. With 2k independent rows the variance is (M - u²)/(2k). "
      "Subtracting gives u²/q. Summing over fields proves the result.")
    h("Corollary. A sharper integrated bound for fair bits")
    p("Assume now that the fields are independent fair bits and the target has "
      "the same law. Subtract the second moment of U divided by q from Theorem 1. "
      "The coefficient in q times the integrated error becomes a(m) - 2/m. The "
      "first three values are 0, 1 and 1. The preceding binomial bound gives at most "
      "(4 - 2/(m - 1))/m for m at least four, strictly below one. Consequently")
    formula("E ||Aq(X) - U(X)||² <= Var(f) / q.")
    p("For a nonconstant score equality holds exactly when all variance is in terms "
      "of order two and three. For an additive score a single complementary pair "
      "recovers the exact population contributions.")
    p("For example, two independent reference rows give integrated squared error "
      "3/4 for a product of two fair signs. A complementary pair gives 1/2. For "
      "the linear example on page 2 the error falls from 5/4 to zero. The number "
      "of exact games is two in each comparison.")
    h("What the symmetry assumption buys")
    p("A fair marginal probability in every column alone does not ensure joint "
      "symmetry. The law uniform on 000, 011, 101 and 110 gives fair marginals. "
      "Its complement has disjoint support. In this example naive pairing changes "
      "the distribution defining the explanation.")
    end()


def witness():
    start(5,"Implications for boosting","4   Smoothing and attribution magnitude")
    p("Suppose four threshold decisions index the leaves of a fixed table. Join two "
      "addresses by an edge if they differ in exactly one bit. Study 240 starts "
      "from an accepted correction r to the score in each leaf. At each address "
      "j it averages r(j) with the old neighboring corrections, then clips to the "
      "segment between zero and r(j). Take equal local masses and neighbor weights.")
    h("A four-bit example")
    p("Give the origin correction zero and every other vertex correction one. "
      "After the step, the origin is fixed, each of its four neighbors has value "
      "4/5 and every other value remains one. Each column below represents all "
      "vertices of a given Hamming weight.")
    table(["Ones in address","0","1","2","3","4"],
          [["Vertices","1","4","6","4","1"],
           ["Original","0","1","1","1","1"],
           ["Smoothed","0","4/5","1","1","1"]],
          [150,64,64,64,64,64],accent=("Smoothed",))
    p("The edge energy, computed as the sum of squared differences over unordered "
      "edges, falls from 4 to 4(4/5)² + 12(1/5)² = 76/25. Under independent fair "
      "bits the variance components are squared Walsh coefficients. At every nonempty "
      "frequency of order m the original coefficient is -1/16. The sum of signs on "
      "the four unit vectors is 4 - 2m. The new coefficient is -(9 - 2m)/80.")
    p("The second moment of the explanation with q independent references equals "
      "the squared norm of the population explanation in expectation plus the "
      "error in Theorem 1. Use weights 1/m + b(m)/q on the squared coefficients "
      "with multiplicities C(4,m).")
    table(["Reference count","Before","After","Increase"],
          [["1","7/64","113/960","1/120"],
           ["4","215/4096","19237/307200","389/38400"],
           ["Population","103/3072","1133/25600","103/9600"]],
          [132,100,123,110],height=20)
    note("Table 2. Expected squared Euclidean norm of the contribution vector. Multiplying all "
         "corrections by a positive constant scales every entry by its square.")
    p("The increase equals (103q - 23)/(9600q), positive at every finite sample size. "
      "The squared error relative to the population explanation decreases by 23/(9600q). "
      "The larger population norm more than offsets the smaller sampling error.")
    note("This construction concerns the correction in isolation. Full model scores include the "
         "original table, other paths and subsequent fitting steps. Repeated thresholds on the "
         "same physical field can create dependent bits.")
    end()


def discuss():
    start(6,"Limitations and verification","5   Applying the results")
    h("Dependence can defeat a variance-only bound")
    p("Let B be a fair bit, X = (B,B) and f(x) = x<sub>1</sub> - x<sub>2</sub>. The score "
      "is zero throughout its support. With an independent reference (C,C), the two "
      "contributions are B - C and C - B. The integrated error of q independent "
      "references is 1/(2q), despite zero prediction variance. Grouping the identical "
      "fields into one player yields zero contributions. The law is complement symmetric, "
      "so Theorem 2 still applies to the two-player game.")
    h("Practical checks")
    p("We provide a binary estimator using two calls to the fitted model's explanation "
      "method per pair. Its default target is the uniform binary background. A real "
      "sample may have unequal bit frequencies or correlated fields. Use the "
      "complementary design only when its background matches the question.")
    p("We enumerated every coalition in a nonuniform product space containing a "
      "three-level field and independently obtained ANOVA variances by subset inversion. "
      "Exact rational arithmetic also verifies all four-reference samples on a square, "
      "the four-bit witness and a correlated complement-symmetric law. A separate "
      "test compares every target and all reference pairs for a fitted binary ensemble.")
    note("Reproduce the finite checks from the <link href='https://github.com/AdamCage/BoostPaths/releases/tag/v0.71.0' "
         "color='#00685D'>Study 240 archive</link> with python -BS research/cube240/moments.py. "
         "The estimator is in research/cube240/binary.py. The model tests require the numerical environment.")
    h("Consequences for deployment")
    p("Estimate the error for a fixed application background separately from the "
      "sensitivity of the model to retraining. A small reference error can coexist "
      "with unstable model selection. None of these bounds ensures that a field "
      "replacement is physically plausible or that an explanation is useful to a person.")
    h("Relation to earlier calculations")
    p("Owen [1] analyzes hybrid second moments. Lin et al. [2] compute the row "
      "norms of the Shapley operator. Merrick and Taly [3] discuss finite reference "
      "averaging. Enouen and Liu [4] give the population attribution variance by "
      "component. Theorem 1 combines these calculations. Our paired scheme couples "
      "reference rows. Antithetic permutation schemes [5] vary the player order. "
      "We leave a full assessment of novelty to a wider literature review.")
    refs = [
        ("Owen. Variance components and generalized Sobol indices. Theorem 2.", "https://arxiv.org/pdf/1205.1774#page=7"),
        ("Lin, Covert and Lee. On the robustness of removal-based feature attributions. Page 29.", "https://arxiv.org/pdf/2306.07462#page=29"),
        ("Merrick and Taly. The explanation game. Proposition 1 and Section 4.3.", "https://arxiv.org/pdf/1909.08128#page=8"),
        ("Enouen and Liu. A detailed survey of machine learning interpretability. Equations 54 and 55.", "https://www.jmlr.org/papers/volume27/26-1976/26-1976.pdf#page=34"),
        ("Mitchell et al. Sampling permutations for Shapley value estimation. JMLR.", "https://www.jmlr.org/papers/volume23/21-0439/21-0439.pdf"),
    ]
    for i,(label,url) in enumerate(refs,1):
        p(f"<b>[{i}]</b> <link href='{url}' color='#00685D'>{label}</link>",9.25,12.7,5,"V")
    end()


def build():
    verify()
    for draw in (intro,setup,integrated,pairs,witness,discuss):
        draw()
    c.save()
    if sys.argv[1:]==["--build"]:
        OUT.parent.mkdir(exist_ok=True,parents=True)
        OUT.write_bytes(layout.stream.getvalue())
    elif sys.argv[1:] or OUT.read_bytes()!=layout.stream.getvalue():
        raise ValueError("Report changed or unexpected argument. Use --build to regenerate.")
    print("Verified", OUT)


if __name__=="__main__":
    build()
