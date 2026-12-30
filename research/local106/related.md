# 106. Local Newton corrections on a selected pair of fields

[Protocol](plan.md) · [LocalPairBoost](../../src/boostpaths/local_pair.py)

The research question is whether a single, selectively activated neighbourhood correction improves a strong tabular classifier enough to justify storing observations at inference time. The main contribution to test is the combination of a low-dimensional search, a regularized update on the logit scale and a rule for declining the update. Each ingredient has substantial precedent. This is a targeted comparison with primary sources, without a claim of priority.

## What is already known

**Guided local estimation.** [Fan, Wu and Feng (2009), Section 3.3](https://arxiv.org/pdf/0911.4021#page=7) fit an additive local correction to an existing parametric guide on the link scale. [Fan and Chen (1999)](https://collaborate.princeton.edu/en/publications/one-step-local-quasi-likelihood-estimation/) study one-step local quasi-likelihood estimation. Together they anticipate much of the statistical construction. Here the guide is a fitted ensemble, potentially using many more variables than the two determining the neighbourhood. The correction is a local intercept with a uniform nearest-neighbour window. The asymptotic results for those estimators do not automatically cover a fitted ensemble, four fixed neighbourhood sizes or adaptive selection of the two coordinates.

For a query $x$, let $N$ be its $k$ nearest construction rows in the selected standardized pair, $f_i$ the base logits and $p_i=\sigma(f_i)$. A local intercept $u$ with offsets $f_i$ has penalized objective

$$
J_x(u)=\sum_{i\in N}\{\log(1+\exp(f_i+u))-y_i(f_i+u)\}+\tfrac12u^2 .
$$

Minimizing its quadratic Taylor approximation at zero over $[-3,3]$ gives exactly

$$
d(x)=\operatorname{clip}_{[-3,3]}
\frac{\sum_{i\in N}(y_i-p_i)}{1+\sum_{i\in N}p_i(1-p_i)}.
$$

The unconstrained expression is also the [XGBoost leaf update, equation 5](https://arxiv.org/pdf/1603.02754#page=3) with unit ridge penalty and logistic loss. A tree uses a fixed partition. Here each query defines an overlapping set. The update solves the local quadratic approximation only. The positive denominator offset shrinks the step and clipping caps its magnitude even when the estimated curvature is small.

**Local probability adjustment.** [Luo et al. (2022)](https://arxiv.org/abs/2102.10809) use similarity in a feature representation to recalibrate predictions locally. A particularly close comparison is [Wang, Yu and Ming (2026), LAPE, equations 1–5](https://arxiv.org/pdf/2610.30652#page=4). They combine an anchor probability with smoothed neighbour class frequencies and select neighbourhood size and mixing strength locally through weighted leave-one-out scoring. They also investigate cross-fitting. In 106, the neighbours supply residuals and curvatures, and a single pair, size and multiplier serve all queries. The training residuals are in-sample, so a nearly interpolating base can suppress useful residual signal. [Multiaccuracy Boost](https://arxiv.org/abs/1805.12317) also uses residual structure to alter a classifier, with iterative auditing and a different subgroup objective. Reducing mean log loss alone establishes neither local calibration nor multiaccuracy.

**Spatial models.** [Nakaya et al.](https://www.geog.leeds.ac.uk/groups/geocomp/2009/PDF/Nakaya_et_al.pdf) combine global and local terms in geographically weighted generalized linear models. [Sigrist (2022)](https://www.jmlr.org/papers/v23/20-322.html) integrates boosting with Gaussian processes and grouped random effects. These are relevant comparators for spatial dependence. The index in 106 uses standardized Euclidean coordinates, with no geographic covariance model or physical distance scale.

## What the selection rule guarantees

The [implementation](../../src/boostpaths/local_pair.py) requires at least 2,000 construction rows. It retains up to four columns with at least 256 distinct values each, ranked by cardinality. A pair of columns and $k\in\{4,16,64,256\}$ define one direction. With $m$ eligible retained columns there are $M=4\binom m2\le24$ candidates. With fewer than two columns there is no search. Arbitrary IDs and post-outcome fields must be excluded upstream, since high cardinality can promote them.

Write $f,d,y$ for the vectors on the inner validation rows and let $L$ be their **summed** logistic loss. Set

$$
q(z)=\tanh(z/2)/(2z),\qquad q(0)=1/4,\qquad
S=d^\top(y-\sigma(f)),\qquad D=\sum_i q(f_i)d_i^2 .
$$

The [Jaakkola–Jordan quadratic bound](https://www2.stat.duke.edu/~scs/Courses/Stat376/Papers/Variational/JaakkolaJordan2000.pdf) yields

$$
L(f)-L(f+ad)\ \ge\ aS-\tfrac12 a^2D .
$$

For $D>0$, the maximizing multiplier is $a=\operatorname{clip}_{[0,1]}(S/D)$. For $D=0$ the code takes zero. The inequality holds simultaneously for the fitted candidates, even after selecting the largest lower bound $G$. Acceptance requires $G>\log(2M)$. This certifies an observed loss decrease for those inner predictions. The final model refits the base and rebuilds the residuals, scaling and index on the full outer training block. The certificate does not carry over to that new function or its test loss.

**A useful idealized check on the cutoff.** Suppose the logits and directions are fixed before observing the validation labels and the labels are conditionally independent Bernoulli variables with means $\sigma(f_i)$. For $A(z)=\log(1+e^z)$, the same quadratic bound gives

$$
\log \mathbb E e^{tS}
=\sum_i[A(f_i+td_i)-A(f_i)-td_i\sigma(f_i)]
\le t^2D/2.
$$

This is the Bernoulli concentration mechanism in the [Kearns–Saul inequality](https://arxiv.org/abs/1210.3248). Since $G\le (\max(S,0))^2/(2D)$ for $D>0$, a one-sided Chernoff bound and a union bound give $\Pr(\max G>u)\le M e^{-u}$ for positive $u$. The chosen threshold gives only an upper bound of **one half** under this ideal null. It supplies no 5% error guarantee. In the actual procedure the base lengths and weights also depend on these validation labels, and nearby observations can be dependent. Even the ideal calculation therefore has no direct error-control interpretation for 106. The cutoff is a heuristic.

## Exact attribution and practical limits

For the fitted scaled correction $h$, define $h_{00},h_{10},h_{01},h_{11}$ by switching neither, the first, the second or both coordinates from one reference to the query. Add $h_{00}$ to the base logit and add the two contributions

$$
\phi_1=\tfrac12(h_{11}-h_{00}+h_{10}-h_{01}),\qquad
\phi_2=\tfrac12(h_{11}-h_{00}-h_{10}+h_{01}).
$$

If both columns belong to the same player, its entire contribution is $h_{11}-h_{00}$. These identities follow from the two orders of the [baseline Shapley game](https://proceedings.mlr.press/v119/sundararajan20b.html) and linearity across low-dimensional terms, as in [Hu and Wang (2023)](https://arxiv.org/abs/2309.02417). They concern a fixed model and reference on the logit scale. Hybrid latitude–longitude points can be physically implausible. Exact algebra provides no guarantee of ranking stability or human understanding.

**Spatial transfer.** Disjoint feature profiles and addresses still allow training and test rows a few metres apart. Compare interpolation with buffered or region-held-out evaluation, repeating selection inside each training block. Report train-to-query distance distributions, using physical distances for geographic audits. [Linnenbrink et al. (2024)](https://gmd.copernicus.org/articles/17/5897/2024/index.html) show how validation can match the deployment distribution of nearest-neighbour distances. A distant query still obtains $k$ neighbours in 106. There is no radius-based abstention. Ties at the $k$th distance can make the answer sensitive to row order. Querying the same maximum $k$ in selection and deployment keeps the search convention consistent within a fixed index.

**Retention and cost.** With an active correction the estimator stores the standardized coordinate pairs, their means and scales, and per-row residuals and curvatures. The original two coordinates are recoverable up to numerical precision. For $0<p_i<1$, the sign of $y_i-p_i$ reveals the binary training label. Treat the fitted index as sensitive row-level data. Clipping the output does not anonymize the stored values. Memory scales with the number of training rows, and deployed predictions query up to 256 neighbours even when the selected $k$ is smaller.

**Evidence still needed.** The [protocol](plan.md) identifies earlier errors on junction and sftrees as motivation. The size-based switch between CompactBoostSix and TailBoost also uses prior results. Both panels are development evidence. On fresh sources, compare the same base with and without the correction, cross-fitted versus in-sample residuals, a neighbour-frequency mixture, and the same correction attached to each library. Report losses across all tasks, activations, clipping rates, latency and storage. A result restricted to activated tasks cannot estimate the benefit of running the selector on a new panel.
