# When does the guided search propose both generating predicates?

[Experiment 115](../115.md) · [Plan for 125](plan.md) · [Calculation](run.py) · [Checks](../../tests/test_coverage125.py) · [Numerical bounds](../../results/125/bounds.csv)

## Statement and scope

Consider a design with $n=4096$ rows. Each column is an independent uniform permutation of $n/2$ signs of each polarity. The rows within a column are dependent. Two disjoint sets of four columns have sign products $A$ and $B$. Conditional on the entire matrix the response signs $Z_i=2Y_i-1$ are independent and

$$
\mathbb E[Z_i\mid X] = a A_i + b A_i B_i,\qquad
a=2u,\quad b=2(0.4-u),\quad 0\le u\le0.4.
$$

Which columns generate the response can be fixed in advance. Use $p\ge13$ columns, choose $q=\min(p,100)$ of them uniformly without looking at signs or responses, and use $s=2867$ distinct rows selected independently of the data. Assume genuine random draws, with the full set of columns if $p=q$. On these balanced inputs the standardization used in [the learner](../../src/boostpaths/joint.py) is the identity. The analysis below operates on the original signs.

For a candidate product $S$ write $\bar S=s^{-1}\sum_i S_i$ and

$$
T(S,Z)=\frac{\langle S-\bar S\mathbf1,Z\rangle}{\sqrt{s(1-\bar S^2)}}.
$$

Treat a constant product as ineligible. Search for maximum $|T|$ among quadruples with branch proportions at least 0.1. Remove the chosen columns, multiply the response by the chosen sign product, and search again. The bit used by the code is $1\{S=-1\}$ since four is even. Flipping the binary response by this bit gives the stated signed multiplication. With $c$ ones in the bit and $h$ positive labels among them, the implemented score is $(h-c\bar Y)^2/[c(s-c)] = T^2/(4s)$ in real arithmetic.

**Proposition.** Define the likelihood ratio bound $C$, imbalance function $J$ and first-contest lower tail $W$ below. Take $e=0.10$, $d=0.13$, and positive analytical thresholds $t,z$. Write $N_q=\binom q4$, and

$$
R(v) = C\left[J(d)+2\exp(-v^2(1-d^2)/2)\right].
$$

Conditional on all eight columns being included, the chance of selecting the actual generating set of $A$ first and that of $B$ second is at least

$$
\begin{aligned}
L=\big[1
&-2C J(e)-C W(t)
-\exp\{-\tfrac12[b\sqrt{s(1-e^2)}-z]_+^2\}\\
&-(N_q-70)R(t)-69\cdot 2 C^8\exp(-t^2/2)
-(N_{q-4}-1)R(z)\big]_+ .
\end{aligned}
$$

Here $[x]_+=\max(x,0)$. The unconditional probability is at least $L\binom q8/\binom p8$ and at most $\binom q8/\binom p8$. The upper bound concerns recovery by the two scans alone. A full training round includes additional randomly sampled candidates.

At $p=100$, $u=0.08$, $t=6.5$, $z=12$, the resulting lower bound exceeds **0.94930**. At $u=0.20$ taking $t=z=12$ gives a bound above **0.99995**. The design, thresholds and proof were studied after observing 115. The thresholds are proof parameters and the classifier never uses them. These statements concern the heuristic's two proposals under a particular stochastic law. They do not predict the final four-cell competition or generalization to real tasks.

## Proof

**Transfer from iid columns.** For any specified sign vector on the chosen rows having $k$ positive entries, its probability in one balanced column is $\binom{n-s}{n/2-k}/\binom n{n/2}$, interpreting infeasible binomials as zero. Its probability in an independent fair column is $2^{-s}$. Hence

$$
C=2^s\binom{n-s}{\lfloor(n-s)/2\rfloor}/\binom n{n/2}
$$

bounds the ratio. Replacing $j$ independent columns by iid signs on these rows costs at most $C^j$ for an upper bound on the probability of any event on the selected rows. This follows by comparing each joint point mass. It also holds with the same conditional response kernel on both sides. No preprocessing, median or active set is recomputed in this auxiliary distribution. All random masks for row and column sampling may be held fixed.

For iid fair signs $D_i$, let $J(v)=\Pr(|s^{-1}\sum_i D_i|>v)$, an exact binomial tail. Replacing one column of a product by iid signs makes that product iid fair conditional on all other columns. Thus the chance that either true split has absolute mean above $e$ is at most $2C J(e)$. On the complementary event both true splits pass the minimum branch check.

**True first score.** Hold $A$ fixed, replace one column of $B$ by iid signs and use the given conditional response law. Marginalizing over this replaced column produces independent matches $1\{Z_i=A_i\}$ with common probability $1/2+u$. For $k$ positive and $l=s-k$ negative signs of $A$, let $U,V$ be the respective numbers of matches. The score is $2\sqrt{kl/s}(U/k+V/l-1)$. Consequently define

$$
W(t)=\max_{|2k/s-1|\le e}
\Pr\!\left(lU+kV\le kl+\tfrac t2\sqrt{s k l}\right),
\quad U\sim\mathrm{Bin}(k,1/2+u),\quad V\sim\mathrm{Bin}(l,1/2+u)
$$

with independent variables. Transfer gives the upper bound $C W(t)$ for $T(A,Z)\le t$ with $A$ within tolerance in the original experiment. Fixing the response while replacing this column would be invalid.

**True second score.** Analyze an auxiliary second scan that always removes the generating columns of $A$ and uses $AZ$. Conditional on the actual inputs the response signs are independent with means $a+b B_i$. Centering the candidate product cancels $a$, giving conditional expected score $b\sqrt{s(1-\bar B^2)}$ for $B$. For a unit vector of weights the sum of squared ranges of the weighted response signs is four. The one-sided Hoeffding bound yields the exponential term in the first line of $L$, on inputs with $|\bar B|\le e$.

**Rivals with unused columns.** Every first-stage quadruple containing a column outside the eight generating columns has an independent nuisance coordinate. This also holds for every incorrect candidate of the auxiliary second scan. Condition on all other coordinates and on the relevant response vector $H$, either $Z$ or $AZ$. Replacing that nuisance column by iid signs makes the candidate $S$ iid fair. If $|\bar S|\le d$, an absolute score of at least $v$ requires

$$
|\langle S,H-\bar H\mathbf1\rangle|\ge v\sqrt{s(1-d^2)}.
$$

The squared norm of the centered response is at most $s$. Two-sided Hoeffding applied to the weighted fair signs, plus $J(d)$ and the transfer factor, gives $R(v)$ per rival. There are $N_q-70$ and $N_{q-4}-1$ such rivals in the two scans.

**Remaining rivals.** There are $\binom84-1=69$ other first-stage quadruples composed only of generating columns. Replace all eight columns by iid signs. For each of these products $S$, the expectations of $S$, $Z$ and $SZ$ vanish. The last identity follows because $S$ differs from both $A$ and $AB$, and a nonempty product of independent fair signs has mean zero. Thus $Z$ and $S$ are independent binary signs on each row, and rows are independent in this auxiliary distribution. Conditional on $S$, the score for an eligible product is a unit-weighted sum of independent fair signs. A two-sided Hoeffding bound and transfer give $2C^8\exp(-t^2/2)$ per rival.

**Combination.** Outside all failure events the true first score exceeds the threshold and every rival has absolute score below it. The actual second scan then coincides with the auxiliary one, which also succeeds. The union bound needs no independence between two scans or between competing tests. In particular we never condition the distribution of second-stage scores on winning the first stage. Multiplication by the chance of drawing all eight relevant columns completes the result. $\square$

## Numerical details and limits

The [calculation](run.py) uses integers and rational numbers. The event for $W$ is summed by conditioning on $U$ and using cumulative probabilities for $V$. Each binomial atom is rounded upwards on a grid of spacing $2^{-100}$. The cutoff uses the integer square root of the squared quantity with its denominator cleared. For $x\ge0$, the reciprocal of the degree-90 Taylor polynomial of $\exp(x)$ bounds $\exp(-x)$ from above. The second true signal length is rounded down to six places. Error terms are rounded up and the final probability is rounded down on a grid of spacing $10^{-15}$. The displayed inclusion probability is separately converted to floating point for readability. [Tests](../../tests/test_coverage125.py) check small exact enumerations, ties, likelihood ratios and score scaling.

For $u=0$ the first score has no marginal advantage. The lower bound is zero. At $p=200$ the probability of including all eight generating columns already falls below 0.00338. This is a limitation of uniform column subsampling even with a perfect search inside the selected columns. The analysis in [120](../certify120/theory.md) treats the next stage on different designs with a label-independent dictionary. The two probability bounds cannot be multiplied to obtain an end-to-end guarantee.
