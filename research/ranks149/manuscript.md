# Preserving top-k explanations when compressing boosted decision tables

**Research draft.** [Protocol](plan.md) · [Inference](../../src/boostpaths/table_snapshot.py) · [Ranking certificate](../../src/boostpaths/rank_certificate.py) · [Integer proof](../norm150/proof.md) · [Related work](../stream144/related.md) · [Reproduction](../confirm143/reproduce.md)

## Abstract

A small change to a classifier can reorder its most influential fields. We study deterministic bounds on the effect of deleting additive components from a fitted logit model. We replace components by constants after training, propagate their radii to grouped fixed-reference Shapley values and certify membership of the leading set by bounding two signed contrasts per pair. For any bounded game on $d\ge 2$ players, the exact operator norms into the difference and sum of two distinct Shapley values are $2$ and $3-1/(2\lceil d/2\rceil-1)$, respectively. We also compute the exact norm from maximum game error to Euclidean attribution error for up to eight players. Sparse supports make these constants applicable to models with many input fields. Among 2,432 explanation queries on 19 compressed models at a logit budget of 0.1, the global gap rule certifies 348 top-three sets. Accounting for individual supports certifies 783. Signed comparisons certify 901, with no disagreements on certified queries. Actual membership is unchanged on 2,404 queries. The gap between certificates and observed stability quantifies an important limitation.

## 1. Setting and scope

Let $x$ be a row, $r$ a reference and $D$ a partition of the columns into $d$ fields. For $S\subseteq D$, the hybrid $x_S:r_{-S}$ takes all columns of a field from the same row. Define $v_F(S)=F(x_S:r_{-S})$ for the logit $F$. We explain the difference between $F(x)$ and $F(r)$ using the ordinary Shapley operator $A_d$. The reference and partition are held fixed for both predictors.

This is the [baseline game of Sundararajan and Najmi](https://proceedings.mlr.press/v119/sundararajan20b.html). Changes in the training set, the baseline, the grouping or the conditional distribution of the remaining features define other questions. Our certificate is deterministic for the specified pair of predictors, and assumes exact arithmetic. Verification of ranks under random approximation error for one fixed predictor is studied by [Goldwasser and Hooker](https://proceedings.mlr.press/v286/goldwasser25a.html). The [robustness analysis of Lin, Covert and Lee](https://proceedings.neurips.cc/paper_files/paper/2023/file/fbbda4e85a6641bf425be3a6cfd84d20-Paper-Conference.pdf) includes a Euclidean attribution bound of $2\sqrt d$ times the maximum prediction perturbation. Our analysis uses the same perturbation for all coordinates. [Additional precedents](../stream144/related.md) include ensemble pruning, exact verification, and the Shapley matrix.

Write $F-\widetilde F=\sum_t e_t$, where each omitted term has been centered and satisfies $\sup_x |e_t(x)|\le r_t$. The weights are included in $r_t$. Its field support $D_t$ may be a conservative superset of the fields that can affect it. For a terminal table with possibly multivariate splits, use the union of input fields used by its tests. The midpoint of the extreme leaf values gives radius half the range. For a direction with response in $[-1,1]$ use the absolute slope. The linear responses use inputs clipped to $[-4,4]$, so use four times the absolute slope times the coefficient 1-norm. These bounds cover all hybrid rows. Path intercepts and term offsets enter the replacement constant. No renormalization is made. Pruning occurs only after the final smoothing step, retaining any indirect effect a discarded path had on surviving fitted tables.

Set $R=\sum_t r_t$. Then the maximum logit perturbation is at most $R$. Binary log loss is 1-Lipschitz in the logit and the logistic function is $1/4$-Lipschitz. Thus loss and probability perturbations are bounded by $R$ and $R/4$, independently of labels. A decision is preserved whenever the absolute compressed logit exceeds $R$. The implementation removes complete paths in increasing order of their summed radii, retaining at least one path. For a fixed additive budget this removes a maximum number of paths, by the minimum cost of any subset of a specified cardinality. This criterion does not optimize the number of deleted trees, latency or memory.

## 2. Sharp pair contrasts

Write $\phi=A_de$ for a game $e$ with $|e(S)|\le1$ for every coalition, including the empty and full coalitions. Denote the matrix column for $S$ by $a_S$. For $k=|S|$, $0<k<d$, the coefficient of player $i$ is $1/[k\binom dk]$ if $i\in S$, and $-1/[(d-k)\binom dk]$ otherwise. Both endpoint columns are constant, with entries $-1/d$ and $+1/d$.

**Theorem 1.** For every $i\ne j$ and $d\ge2$,

$$
\sup_{\|e\|_\infty\le1}|\phi_i-\phi_j|=2,\qquad
\sup_{\|e\|_\infty\le1}|\phi_i+\phi_j|=C_d
=3-\frac{1}{2\lceil d/2\rceil-1}.
$$

**Proof.** Each supremum is the 1-norm of the corresponding row difference or sum. The sign of the coefficient at each coalition gives an attaining game, with arbitrary values at zero coefficients. For the difference only coalitions containing exactly one member of the pair contribute. Their fraction at size $k$ is $2k(d-k)/[d(d-1)]$. Multiplying by $1/k+1/(d-k)$ gives $2/(d-1)$ at each interior size, proving the first equality.

For the sum the endpoints contribute $4/d$. The contributions at size $k$ from coalitions containing zero, two, and one member of the pair, respectively, are

$$
\frac{2(d-k-1)}{d(d-1)},\qquad
\frac{2(k-1)}{d(d-1)},\qquad
\frac{2|d-2k|}{d(d-1)}.
$$

The first two terms summed over $k$, together with the endpoints, give 2. For $d=2m$ the remaining absolute values sum to $2m(m-1)$. For $d=2m+1$ they sum to $2m^2$. Substitution proves the second equality. A depth-$d$ table with one distinct binary input per level realizes any such sign game on the hybrids of a zero reference and an all-ones input. Sharpness is over the game class. A given fitted table may have a much smaller oscillation. $\square$

## 3. From term supports to a membership test

Let $\psi=A_d v_{\widetilde F}$ and $\phi=A_d v_F$. For a term depending only on $D_t$, the order of its active players in a random permutation of $D$ is uniform. Thus we can apply the theorem at $d_t=|D_t|$ and extend the answer by zeros. Set $b_i=2\sum_{t:i\in D_t}r_t$. The single-coordinate error is bounded by $b_i$ by the marginal formula. For each distinct pair define

$$
B^-_{ij}=b_i+b_j-\sum_{t:i,j\in D_t}2r_t,\qquad
B^+_{ij}=b_i+b_j-\sum_{t:i,j\in D_t}(4-C_{d_t})r_t.
$$

**Corollary 1.** The perturbations of $\phi_i-\phi_j$ and $\phi_i+\phi_j$ are bounded by $B^-_{ij}$ and $B^+_{ij}$. Indeed a term touching just one field contributes at most $2r_t$. If it touches both fields replace the two separate bounds totaling $4r_t$ by Theorem 1. The triangle inequality across terms finishes the proof. Coefficients need only be accumulated for pairs that share at least one omitted term, using $O(d+\sum_t d_t^2)$ memory or less.

Let $T$ consist of the $k$ largest absolute compressed attributions. For each $i\in T$ write $\sigma_i=\mathrm{sign}(\psi_i)$, taking $+1$ at zero. For every $j\notin T$ require

$$
|\psi_i|-\sigma_i\psi_j>B^-_{ij}
\quad\text{and}\quad
|\psi_i|+\sigma_i\psi_j>B^+_{ij}.
$$

Both inequalities together imply $\sigma_i\phi_i>|\phi_j|$. Every selected field therefore outranks every excluded field in absolute value. No assertion is made about the relative order inside $T$. A failed check is inconclusive. The rule contains the sufficient condition $|\psi_i|-|\psi_j|>b_i+b_j$, which in turn contains the global $4R$ gap test. An example with a single omitted two-field table of unit radius and compressed attributions $(3,0.5)$ passes the signed rule and fails both simpler checks.

## 4. A Euclidean guarantee for sparse terms

For $N_d=\|A_d\|_{\infty\to2}$, a dual formula using uniform size-$k$ subsets is

$$
N_d^2=\frac4d+\max_{\|u\|_2=1,\ u\perp\mathbf1}
\left[\sum_{k=1}^{d-1}\frac{d}{k(d-k)}
\mathbb E_k\left|\sum_{i\in S}u_i\right|\right]^2,\qquad d\ge2.
$$

The [finite proof](../norm150/proof.md) derives this identity and computes the exact squared norms for one through eight players by two enumeration procedures. The values in order are $4,4,4,4,62/15,104/25,2236/525,212/49$. For eight fields the game with endpoint values $-1,+1$ and interior signs of subset sums of $(-5,-5,-5,3,3,3,3,3)$ gives an explicit lower bound attaining the computed maximum. Therefore, for any number of input fields, when each omitted additive term uses at most eight fields,

$$
\|\phi-\psi\|_2 \le \sum_{t:d_t>0}N_{d_t} r_t \le \frac{\sqrt{212}}7 R.
$$

The first inequality follows by linearity, deletion of dummy players and the triangle inequality. The support condition must be checked on the actual inputs of each term. Four multivariate split levels alone need not meet it. The models of studies 144 and 149 use at most eight columns per adaptive table, at most eight per symmetric tree and at most four per direction, with no recursive margin input.

For general $d\ge2$ put $H_d=\sum_{k=1}^{d-1}[k(d-k)]^{-1/2}$. A uniform subset has $\mathbb E_k(\sum_{i\in S}u_i)^2=k(d-k)/[d(d-1)]$ by sampling without replacement. Cauchy–Schwarz gives

$$
N_d^2\le 4/d+d H_d^2/(d-1).
$$

For a lower bound average the bracket in the variational formula over $u$ uniform on the sphere of the $(d-1)$-dimensional zero-sum subspace. The projection of $\mathbf1_S$ to this subspace has norm $\sqrt{k(d-k)/d}$. The mean absolute first coordinate of a uniform unit vector in dimension $m$ is $a_m=\Gamma(m/2)/[\sqrt\pi\,\Gamma((m+1)/2)]$, by the beta integral for $m>1$, and $a_1=1$. The maximum is at least this spherical average, giving $N_d^2\ge4/d+d\,a_{d-1}^2 H_d^2$. Since $H_d\to\pi$ by the integrable endpoint Riemann sum (also used in [Chen et al., Remark A.8](https://arxiv.org/pdf/2506.05216)) and $a_m\sim\sqrt{2/(\pi m)}$ by Stirling's formula, the limit inferior of $N_d$ is at least $\sqrt{2\pi}$ and its limit superior at most $\pi$. These inequalities leave the limiting value open.

## 5. Empirical validation

[Study 144](../144.md) checks two architectures, three mechanisms, twelve seeds and four budgets. Exhaustive coalition checks cover eight reference pairs per fit. [Study 145](../145.md) evaluates six large tasks. These two studies validate the numerical implementation and compare prediction costs. [Study 149](../149.md) evaluates the rank certificate at one fixed fit on each of twenty development tasks. Uncompressed predictions must reproduce the archived hashes before compression. We compare exact grouped explanations on 32 test rows and four references per task. The numerical margin is $10^{-10}$. No formal outward rounding is implemented.

| Logit budget | Models losing paths | Queries on those models | Global | Field | Signed pair | Actually unchanged |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000001 | 0 | 0 | — | — | — | — |
| 0.001 | 2 | 256 | 256 | 256 | 256 | 256 |
| 0.01 | 6 | 768 | 457 | 557 | 569 | 766 |
| 0.1 | 19 | 2,432 | 348 | 783 | 901 | 2,404 |

At budget 0.1, among genuinely pruned models, mean log loss increased by 0.0000344 and the mean fraction of removed steps was 17.8%. Most of the coverage gain over the global rule comes from using supports. The extra signed comparison certifies 118 more sets than the support-only rule. No false certificate occurred over all budgets. Queries are dependent and this table reports counts rather than inferential tests. The sets of compressed models change across budgets.

## 6. Limitations and tests before submission

Intervals for individual terms ignore compatibility of extrema across the omitted ensemble. The resulting bounds can be conservative even at moderate budgets. The ranking experiments reuse development tasks, one training seed per task and four reference rows. Inference still stores both packed scoring arrays and a copy of the retained paths for explanation. Further work should compare tight verification for small axis-aligned cases, optimize pruning against a measured latency budget, and assess certificate coverage on independent models. No priority claim for the operator identities or the enumeration method is assumed. The finite norm proof, the contrast certificates and end-to-end measurements can be evaluated independently.
