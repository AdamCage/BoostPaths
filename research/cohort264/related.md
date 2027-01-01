# 264. CohortBoost in relation to earlier work

The narrow research question is whether the information assigned to a **particular
split** should depend on how that split distributes each subject's measurements
across children. Repeated observations, weighting subjects equally, covariance
adjustments in trees and boosting with random effects all have substantial prior
literature. This note identifies close precedents and the combination worth testing
in the [study design](plan.md). It makes no claim of priority.

## What is being adjusted

At one fixed parent, let $c_i=T_i-q$ for a candidate binary predicate $T_i$,
with $q$ its mean under weights $w_i h_i$. The unweighted curvature $h_i$
includes the stabilizer. Let $z$ denote the corresponding centered, weighted
negative gradient. The [kernel](../../src/boostpaths/cohort_paths/kernel.py)
computes

$$
v=\sum_i w_i h_i c_i^2,\quad
M=\sum_u\left(\sum_{i\in u} w_i\sqrt{h_i}c_i\right)^2,\quad
J_*=\max(v,M),\quad A=v/J_* .
$$

For $v>0$ the algorithm substitutes $(Az,Av)$ in the shared-threshold profile
of [WeaveBoost](../weave262/plan.md). For an isolated jump with ridge $\lambda$
the solution is $z/(v+\lambda/A)$. With no ridge the isolated jump is unchanged,
while its optimized quadratic gain becomes $z^2/J_*$. With several parents the
substitution also changes their relative contributions, the shared jump and
the contrast penalty calculation. A description based solely on a stronger
ridge would miss these effects.

**The closest algebraic precedent is magnitude adjustment.**
[Ribatet, Cooley and Davison (2012), §2.1](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A22n217.pdf)
scale a composite log likelihood using the dimension divided by the trace of
$H^{-1}J$, where $H$ is sensitivity and $J$ is score variability. In one
dimension this is $H/J$. Taking $H=v$ and the working value $J=J_*$ gives
exactly $A$ and adjusted curvature $Av=v^2/J_*$, the scalar Godambe information
formula. The distinctive choices here are the subject load $M$, the floor at
$v$, and recomputation for every candidate inside a regularized boosting
algorithm. This algebra provides no likelihood-ratio reference distribution for
an adaptively selected split.

**The closest tree precedents address dependence during partitioning.**

* [Fokkema and Zeileis (2024)](https://link.springer.com/article/10.3758/s13428-024-02389-1)
  use cluster-level parameter stability tests in generalized linear mixed model
  trees. They sum observed score contributions within clusters before forming
  covariances. This is especially close in its use of clustered scores for
  splitting. CohortBoost squares candidate-specific sums of **loadings**
  $w_i\sqrt{h_i}c_i$ under a common standardized shock. An empirical cluster
  sandwich would instead involve sums of realized score contributions, e.g.
  $w_i c_i(y_i-p_i)$ in a logistic score. The two can disagree even at a
  fixed threshold. CohortBoost uses its proxy for prediction and shrinkage,
  without an instability test.
* [Rabinowicz and Rosset (2022), RETCO, §§4–4.1.1](https://jmlr.org/papers/volume23/21-0885/21-0885.pdf)
  account for correlation in split selection, stopping and fitted values,
  including extensions to forests and gradient boosting. Their regression
  formulation uses prediction-error criteria for correlated data and can
  account for dependence across branches and between training and future
  observations. The local binary approximation here gives up that joint
  treatment in exchange for an inexpensive threshold scan.
* [Saha, Basu and Datta, RF-GLS](https://doi.org/10.1080/01621459.2021.1950003)
  use generalized least squares to incorporate spatial dependence in forest
  fitting. [Saha and Datta's binary extension](https://arxiv.org/abs/2302.13828)
  connects squared loss and Gini impurity and considers spatial prediction.
  These methods show that a dependence-aware split criterion is already
  available for binary data. Here the working structure is subject membership
  and the update is a scalar reweighting of a logistic contrast.

The computational distinction is also narrow. Ordered scans of gradient and
curvature totals are standard in [Chen and Guestrin (2016), XGBoost, §3](https://arxiv.org/pdf/1603.02754).
In CohortBoost let $D_u$ and $L_u$ be the total and current prefix loads in
subject $u$, with per-row load $w_i\sqrt{h_i}$. With the prefix as the indicated
child, $M=\sum L_u^2-2q\sum L_uD_u+q^2\sum D_u^2$. The last sum is fixed within
the parent. A crossing row updates the first two sums using just its subject's
state. The extra work after binning is linear in rows plus bins for each
scanned axis, with subject-indexed storage and row lists. This bound concerns
the scan, excluding encoding, fitting other components and repeated tree levels.

## Boosting and mixed-model alternatives

| Earlier approach | Relationship to this study |
|---|---|
| [Sigrist, Gaussian Process Boosting](https://arxiv.org/abs/2004.02653) and [Latent Gaussian Model Boosting](https://arxiv.org/abs/2105.08966) | GPBoost combines boosted mean functions with explicit Gaussian processes or grouped random effects. The latent Gaussian formulation includes binary outcomes and joint estimation of covariance parameters. It is a particularly useful additional benchmark for prediction on unseen subjects. |
| [Asadi et al. (2026), GMEXGBoost](https://link.springer.com/article/10.1186/s12874-025-02751-7) | Combines XGBoost estimation of fixed effects with generalized linear mixed model random effects. CohortBoost uses membership at training time and deploys a shared predictor without a fitted subject intercept. |
| [Pande et al. (2017), boosted multivariate trees](https://doi.org/10.1007/s10994-016-5597-1) | Boosts a marginal longitudinal model with feature-by-time effects. The proposed subject adjustment requires neither a common time axis nor an explicit trajectory model. |
| [Liang and Zeger (1986), GEE](https://doi.org/10.1093/biomet/73.1.13), [Lee (2005), GEE decision trees](https://doi.org/10.1016/j.csda.2004.07.003) and [Wang et al. (2024), GEEB](https://link.springer.com/article/10.1186/s40537-023-00875-5) | Generalized estimating equations target marginal means with a working association structure. Lee uses GEE in finding splits. GEEB fits estimating equations to boosting residuals on sampled feature subsets. Here each cut gets its own working variability and the existing tree profile performs the update. |
| [Young and Shah (2024), sandwich boosting](https://academic.oup.com/jrsssb/article/86/5/1286/7667645) | Learns weights to improve estimation of a linear coefficient in grouped partially linear models. The estimand in 264 is predictive loss on new subjects. Its weights and local correction follow explicit formulas. |
| [Sela and Simonoff (2012), RE-EM trees](https://doi.org/10.1007/s10994-011-5258-3) and [Xia, Friese and Banerjee (2021), residual-based trees](https://intlpress.com/api/bgcloud-front/resource/pdf/volume/1806634403193401346-1806634403193401346-2adffacc3cffd8a669204c92be6f49eb.pdf) | RE-EM alternates tree and random-effects estimation. Xia et al. use residuals from a null generalized linear mixed model for clustered binary outcomes. These alternatives explicitly fit a dependence model before or alongside tree construction. |

## Weighting, validation and limits

[Hoffman, Sen and Weinberg (2001)](https://doi.org/10.1093/biomet/88.4.1121)
developed within-cluster resampling.
[Williamson, Datta and Satten (2003)](https://doi.org/10.1111/1541-0420.00005)
use inverse cluster-size weighting in marginal estimating equations when cluster
size may be informative. The [grf implementation](https://grf-labs.github.io/grf/reference/regression_forest.html)
also supports equal cluster weights through subsampling. Giving each subject
equal mass targets a uniformly sampled subject followed by a uniformly sampled
record. A random record from the entire population can have a different risk.
Shared molecule labels additionally raise a separate question about prediction
from all conformations together, discussed in [263](../external263/estimands.md).

Weight normalization matters. With $N$ rows and $U$ subjects, the study uses
$w_i=N/(U n_u)$. By weighted Cauchy–Schwarz, $M\le(\max_u\sum_{i\in u}w_i)v$
within a parent. Thus $U/N\le A\le1$ for those weights. The global and balanced
controls bracket the **multiplier** on a fixed candidate. They need not bracket
test risk. With raw $1/n_u$ weights the local correction would always be one.
The [cluster variance discussion of Cameron and Miller (2015), §II](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015.pdf)
also illustrates why both regressor and disturbance dependence matter.

The assumed common shock can cancel across the two children. Even independence
can exceed the proxy with unequal weights. Consider subjects with two and six
rows, weights $2$ and $2/3$, equal curvature $h$, and half of each subject on
each side. Then $M=0$ and $v=2h$. Independent row shocks of variance $h$ give
score variance $\sum_i w_i^2h c_i^2=8h/3$. Thus $J_*$ is a working approximation.
The [simulation design](simulation.md) also considers independent subgroups of
observations within subjects. Correlation between parents, errors in the fitted
probabilities, the stabilizer and adaptive selection further limit inference.

For publication, preserve subject-disjoint training, stopping, calibration and
evaluation for new-subject claims. [Chaibub Neto et al. (2019)](https://doi.org/10.1038/s41746-019-0178-x)
document the risk of learning identity from repeated measurements. Report
weighting alone, global scaling, local scaling and their matched library
controls separately. On fresh sources include a binary random-effects benchmark
with its prediction rule specified for unseen subjects, measure training cost,
and report both visit-level and subject-level risks where meaningful. The four
repeated-measurement tasks informed development through study 263. The five
remaining tasks test the identity case. Neither set can establish general
superiority on new clustered cohorts.
