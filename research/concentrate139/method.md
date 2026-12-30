# 139. Concentrating decision tables using grouped logit contributions

[Protocol](plan.md) · [Estimator](../../src/boostpaths/concentrated.py) · [Base fits](../../src/boostpaths/adaptive_paths.py) · [Operator from 116](../six116/projection.md) · [Independent tests](../../tests/test_concentrate139.py)

The method uses the size of the **average centered contribution** of an input field to decide how much of each fitted table to retain. The operation changes the predictor. Explanations are then computed for the resulting predictor. The strongest general field-level statement below is an absolute bound on the contribution of the modified tables, including on inputs outside the empirical support. Individual attributions can increase.

## What the fit measures

Let $B$ be the number of repeated fits and $d$ the number of input fields. A map $g(c)$ assigns each encoded column $c$ to one field. By default each column is a field. Each repetition fits AdaptiveTableBoost with its own validation split and seed $s+1000b$, $b=0,\ldots,B-1$. The user may supply the validation indices for each repetition. All six paths are refitted on the full training set after selection. The resulting logits $F_b$ already include the base model's validation weights and regularization. The control at `threshold=0` predicts $B^{-1}\sum_b F_b$. This control retains the original smoothing inside each base fit.

Let $R$ be all training rows if there are at most 256, otherwise the 256 rows drawn without replacement by [select_rows](../../src/boostpaths/retention.py) using seed 97041. Average over rows with their empirical multiplicities. For fit $b$, compute grouped fixed-reference Shapley values $\phi_{big}$ on $i\in R$, relative to the center of the first path of that fit. Define

$$
C_{big}=\phi_{big}-\mathbb E_{i\in R}\phi_{big},\qquad
A_g=\left(\mathbb E_{i\in R}(\mathbb E_b C_{big})^2\right)^{1/2},\qquad
S=\left(d^{-1}\sum_g A_g^2\right)^{1/2}.
$$

For threshold $\tau>0$ and $S>10^{-14}$ the field retention is

$$
r_g=\frac{\min(A_g/S,\tau)}{\tau}.
$$

Otherwise every field gets one. The default is $B=3$, $\tau=0.65$. Dividing after clipping avoids rounding the product $S\tau$ to zero for a tiny positive threshold. If all scores are one, the extra projection is skipped. Otherwise the implementation caps them at the floating-point predecessor of one so that the initial partition contains no tests. Denote the effective scores by $\tilde r_g$.

The identity

$$
A_g^2=\mathbb E_{b,i} C_{big}^2-\mathbb E_i\operatorname{Var}_b(C_{big})
$$

uses the population variance across the $B$ fits. Opposite effects cancel. A large contribution from one fit may still dominate. With a common reference, linearity also gives $\mathbb E_b C_{big}$ directly from the centered Shapley values of the **unprojected average logit**. Thus this statistic does not separately identify agreement and magnitude. With one repetition it measures magnitude alone. If all fits cancel in every field, the zero-scale safeguard retains everything.

## From fields to tests and tables

For table $t$, let $b_\ell(x)$ be the binary outcome of test $\ell$ and $G_{t\ell}$ its set of input fields. Assign

$$
q_{t\ell}=\min_{g\in G_{t\ell}}\tilde r_g .
$$

For one uniform cutoff $U\in(0,1)$, a test survives exactly when every field it needs survives. All tests use the same cutoff in this representation. Equal reliabilities enter together, including multiple columns of the same field on axis tests. Two tests survive jointly with probability $\min(q_{tj},q_{tk})$. There is no randomization at prediction time.

The axis tables use raw columns and address $\sum_{\ell=0}^{D-1}2^\ell b_\ell(x)$. Adaptive tables use standardized inputs $z=(x-\mathrm{center})/\mathrm{scale}$ and the [same scalar maps as prediction](../../src/boostpaths/adaptive_kernel.py). The maps include coordinates, linear combinations, squared radii, products and sign parity. Only the first `arity` columns of each test participate. The comparison is strictly greater than its cut. Adaptive prediction updates the address by $a\gets 2a+b_\ell$, so the first level has weight $2^{D-1}$ and the final one has weight one. To call the [shared low-bit-first routine](../../src/boostpaths/joint_six.py), the code supplies map indices $D-1,\ldots,0$ and cuts in reverse order. Gates remain indexed by the original map numbers. Reversing the gates again would assign scores to the wrong predicates.

Write $v_t(a)$ for the original table entries and $I(u)=\{\ell:q_{t\ell}\ge u\}$. Define $P_{t,u}v_t(a)$ as the empirical mean of the original predictions on $R$ among rows agreeing with address $a$ on the retained bits. If this cell is absent, use the most detailed observed coarser cell reached by dropping whole blocks of equally reliable tests. When every test is retained, use the stored value $v_t(a)$ even for an absent address. A zero-depth table stays constant. The new table is

$$
T_tv_t(a)=\int_0^1 P_{t,u}v_t(a)\,du.
$$

For a subset $I$, the interval width is

$$
\left[\min_{\ell\in I}q_{t\ell}-\max_{\ell\notin I}q_{t\ell}\right]_+,
$$

with empty minimum one and empty maximum zero. At most $D+1$ nested subsets have positive width. The implementation traverses them in decreasing cutoff order. Tests independently enumerate every subset, including zero-width subsets, and compare all stored addresses against this integral.

The estimator modifies tables in place, including the adaptive third path. Non-table corrections, intercepts, selected lengths and mixture weights are unchanged. The component objects and the flattened list refer to the same fitted paths. To evaluate the pure averaging control on shared fits one must score or copy it **before** mutation. The stored field scores describe the original fits.

## What is guaranteed

**Empirical mean and variance of one table.** Fix the fitted tables, support $R$ and scores. Let $s_1>\ldots>s_m$ be the distinct test reliabilities in one table. Let $P_k$ condition on tests with reliability at least $s_k$, and $P_0$ average over $R$. On that empirical support, the integral telescopes to

$$
T_tv_t=P_0v_t+\sum_{k=1}^m s_k(P_k-P_{k-1})v_t .
$$

The nested conditional means are orthogonal projections with $P_iP_j=P_{\min(i,j)}$. Their successive differences are orthogonal and centered. Thus the mean is preserved and the variance is $\sum_k s_k^2\|(P_k-P_{k-1})v_t\|_2^2\le s_1^2\operatorname{Var}_R(v_t)$ for tables of positive depth. The entire average **logit** preserves its mean on $R$ by linearity. Neither the mean probability nor the mean logit on a different sample is covered. Different tables can have different partitions, so individual variance contraction need not extend to their sum.

**Bound for a field, including unobserved addresses.** Let $L_t=\max_a v_t(a)-\min_a v_t(a)$, using all stored addresses. Set $h_{tg}=\max_{\ell:g\in G_{t\ell}}q_{t\ell}$, with zero for an absent field. Then $h_{tg}\le\tilde r_g$. For any two inputs $x,x'$ differing only in field $g$,

$$
|T_tv_t(x)-T_tv_t(x')|\le h_{tg}L_t .
$$

Indeed, for $u>h_{tg}$ every retained test is unchanged. The coarser fallback cells also agree, since they are defined by subsets of the same retained tests. For the remaining interval of length $h_{tg}$, each output is an original value or a convex average of original values. Their difference in absolute value is at most $L_t$. Integrating proves the bound. The same proof applies to any two bit patterns agreeing on tests outside the field's support.

Write the final logit as $F'=H+\sum_t w_tT_tv_t$, with $H$ collecting unchanged terms and $w_t$ the table coefficients including ensemble weights. For any fixed-reference game using the fitting groups, each marginal contribution replaces exactly one field. Convex averaging over coalitions and linearity give

$$
|\phi_g(F')-\phi_g(H)|\le \sum_t |w_t|h_{tg}L_t
\le \tilde r_g\sum_{t:\,g\text{ used in }t}|w_t|L_t .
$$

Zero retention removes all dependence of the modified tables on that field. The unchanged corrections may still use it. The bound can be loose when different tables cancel. It gives no multiplicative inequality relative to the original attribution.

**Counterexample.** Consider two sign variables $X,Y$ on eight rows, three copies each of $(1,1)$ and $(-1,-1)$ plus one of each mixed pair. Then $\mathbb E[Y\mid X]=X/2$. Suppose fixed scores are $0.9$ for $X$ and $0.3$ for $Y$. A table testing both fields but returning $Y$ becomes $0.3X+0.3Y$. A second table testing only $Y$ and returning $-Y$ becomes $-0.3Y$. Their sum changes from zero to $0.3X$. A formerly null player acquires a contribution and the variance of the sum increases. This is a fixed-score example for a pair of tables inside a larger ensemble. The pair alone would trigger the zero-scale safeguard.

## Scope of interpretation

Each table retains its original predicates, so a column outside their union remains a dummy player. Recomputing each table's fixed-reference game and combining it with the unchanged additive games therefore gives exact grouped logit Shapley values up to floating-point error. Use `model.explain(X, reference=ref, groups=model.groups_)` for the fitting groups. Omitting `groups` asks for separate column players. An alternative reference or grouping changes the game. A mean reference can be an invalid one-hot record. The reference game may evaluate combinations unseen during training.

This is a supervised post-fit heuristic. The reference rows are drawn without labels but their contributions use models already trained on those rows. The repetition seeds change internal splits and learners on overlapping data. The statistic is sensitive to field definitions, the reference, the selected rows and the number of fields in the RMS denominator. A weak field can attenuate an informative multivariate test. Group retention does not ensure invariance to recoding and does not guarantee smaller explanation sets, greater stability, improved human understanding, calibration or lower predictive risk. The matched averaging control separates the additional operation from the cost of fitting several ensembles.
