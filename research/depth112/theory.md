# A separation for continued branching under a per-predicate support budget

[Protocol](plan.md) · [Experiment](run.py) · [Exact risks](../../results/112/means.csv) · [Tests](../../tests/test_depth112.py)

## Proposition 1. Lower bound for restricted logit classes

Let $X_1,\ldots,X_p$ be independent uniform signs with $p\ge 2k$. Let $I,J$ be disjoint sets of size $k$. Define $A=\prod_{j\in I}X_j$, $B=\prod_{j\in J}X_j$ and

$$
p_*(X)=\Pr(Y=1\mid X)=\tfrac12+uA+vAB,\qquad
u\ge 0,\quad v>0,\quad u+v<\tfrac12 .
$$

Write $H(t)=-t\log t-(1-t)\log(1-t)$ and $R(F)=E[\log(1+\exp F(X))-p_*(X)F(X)]$. Let $F$ be any finite sum of real-valued terms, each of which omits at least one of the $2k$ relevant signs. The omitted sign can differ between terms. The terms may contain all irrelevant signs, arbitrary univariate preprocessing, and fitted parameters. The test distribution is the stipulated product measure after conditioning on training.

**Then** $R(F)\ge H(1/2+u)$. Equality requires $F=\operatorname{logit}(1/2+uA)$ almost surely. More precisely, for $p_0=1/2+uA$,

$$
R(F)-H(1/2+u)
=E\,D_{\rm KL}(\operatorname{Bern}(p_0)\Vert\operatorname{Bern}(\sigma(F))).
$$

**Proof.** Each term $h$ has $E[ABh]=0$ by integrating over any omitted relevant sign. Therefore $E[(p_*-p_0)F]=0$. Replacing $p_*$ by $p_0$ in the definition of $R(F)$ leaves it unchanged. The Bernoulli cross-entropy identity gives the claimed equality, since $H(p_0)=H(1/2+u)$ pointwise. Strict positivity of both probabilities gives the equality condition. $\square$

## Proposition 2. Two sequential gates suffice

A depth-two tree can test $A$ in its root and $B$ in its two children. Setting the leaf values to $\operatorname{logit}(1/2+ua+vab)$ for the corresponding signs $a,b$ attains

$$
R_*=\tfrac12[H(1/2+u+v)+H(1/2+u-v)]<H(1/2+u).
$$

The inequality follows by strict concavity and $v>0$. This is a representational result for a tree with arbitrary leaf values. The estimator fits regularized, clipped Newton values multiplied by a learning rate. It does not insert the Bayes logits into a learned tree.

Expanding a tree as a sum of leaf values times path indicators makes the distinction precise. With $k=4$ and depth two, a leaf with only univariate predicates uses at most two signs. With a single multivariate predicate it uses at most five. With only pairwise predicates it uses at most four. Each model in these three classes satisfies Proposition 1 for **any number of additive logit rounds**. A separate four-column correction also obeys it, including a projection or a sign product. This argument permits overlapping supports. A depth-two leaf with two four-variable gates can involve all eight signs and escape the restriction. Generalizing, axis tests plus at most one $k$-variable gate per path cannot close the gap at depth $d$ when $k+d-1<2k$.

The lower bound does not apply to depth-eight axis trees, recurrent corrections depending on earlier scores, general nonlinear postprocessing of the ensemble, or a feature constructed from all eight signs. It is not a bound for unrestricted CatBoost, LightGBM, XGBoost or the full six-path control. Conversely, an unconditional nine-sign parity defeats any additive logit model whose every leaf path uses at most eight original signs. Exact explanation cost and representational freedom trade off directly here.

## Why learning sometimes fails

For an intercept of zero, the population negative gradient has correlation $u$ with $A$, and zero with any other nonconstant parity of at most four signs. At $u=0$ every such predicate has zero first-order population correlation. After a split on $A$, a split on $B$ has conditional signed signal $vA$. Thus a greedy learner needs evidence for the first gate, a fortuitous partition or an explicit lookahead strategy. Finite-sample correlations and selection noise matter. The empirical recovery counts in [112](../112.md) concern this search procedure. They are separate from the distributional equalities above.

For the numerical check, enumerate all $2^{12}=4096$ sign combinations equally and evaluate the logistic expectation with the known $p_*$. The training columns are independently shuffled balanced signs, keeping each training median at zero. Computing the risk by exact summation eliminates test Monte Carlo error. Variation across training draws remains. The proof uses elementary orthogonality of Boolean characters and the log-loss identity. Priority for these tools is not claimed.
