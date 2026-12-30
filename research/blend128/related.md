# 128. Perturbing validation weights across boosting paths and horizons

[Protocol](plan.md) · [Study](run.py) · [Estimator](../../src/boostpaths/adaptive_paths.py) · [Independent checks](../../tests/test_blend128.py)

**Pseudo-BMA+ is a close precedent.** [Yao, Vehtari, Simpson and Gelman, Eq. 7](https://sites.stat.columbia.edu/gelman/research/unpublished/combine_predictive.pdf) draw Dirichlet weights for observations, compute weighted sums of pointwise leave-one-out log predictive densities, normalize exponentials across models within each draw and average the resulting model weights. Experiment 128 applies the same sequence of operations to a holdout matrix with a structured prior, paired discrete multipliers and a temperature. The distinctive empirical question is whether these choices improve selection of both trajectory and stopping time when the trajectories are subsequently refitted. The normalization and averaging rule by itself has a direct antecedent.

## What is averaged?

Let $j=(k,t)$ index an observed prefix $t$ of path $k$, $\ell_{ij}=\log(1+\exp f_{ij})-y_i f_{ij}$ its validation loss and $n$ the number of validation rows. For $K$ paths with observed lengths $T_k$, the [existing prior](../../src/boostpaths/tail.py) is

$$
\pi_{kt}=\frac{1}{K}\frac{(20+t)^{-1}}{\sum_{v=1}^{T_k}(20+v)^{-1}}.
$$

Permute $m=\lfloor n/2\rfloor$ copies of each sign and, for odd $n$, one zero, to obtain $s$. One pair uses $w_i^\pm=1\pm a s_i$, $0\le a\le1$. Both draws have mass $n$. The same row weights score **every** path and prefix. For temperature $\tau$ and $R$ pairs the weights are

$$
p_j(w)=\frac{\pi_j\exp(-\sum_i w_i\ell_{ij}/\tau)}
{\sum_l\pi_l\exp(-\sum_i w_i\ell_{il}/\tau)},\qquad
\bar p_j=\frac1{2R}\sum_{r=1}^R[p_j(w_r^+)+p_j(w_r^-)] .
$$

Zero amplitude or zero pairs gives ordinary exponential weighting. Averaging the losses before normalization would give this same ordinary rule for *every* amplitude because the paired perturbations cancel. The nonlinearity of normalization is essential. For even $n$ and $a=1$, each draw doubles half the rows. Relative to scoring that half once, this halves the effective temperature. With odd $n$ the unpaired row receives unit weight in both draws.

The path weight is $W_k=\sum_t\bar p_{kt}$. Normalize *after averaging* to obtain $q_{kt}=\bar p_{kt}/W_k$. This conditional distribution weights each draw's length distribution by the mass it gave that path. Averaging per-draw conditional distributions equally would usually differ. If a path underflows to zero weight, the code assigns it one fitted step. Such a path can still influence [cross-path smoothing](../six116/projection.md), whose attribution votes ignore $W_k$.

The default takes the lower conditional median as a **single** horizon. For coverage $c>0.5$, find the first $t_*$ with cumulative mass at least $c$. Keep masses before $t_*$ and put the entire remaining tail on $t_*$. Thus crossing $0.5$ switches the form of the estimator. Coverage one recovers the original conditional distribution up to floating-point effects. With folded masses $q'_t$, intercept $b$ and fixed additive increments $h_u$, the deployed prefix sum before smoothing satisfies

$$
\sum_{t=1}^{t_*}q'_t\left(b+\sum_{u=1}^{t}h_u(x)\right)
=b+\sum_{u=1}^{t_*}\Pr_{q'}(T\ge u)\,h_u(x).
$$

This is the [096 prefix identity](../tail096/related.md). It applies to stateless refitted increments. Replacing the tail by $t_*$ changes a full conditional logit average by at most $(1-c)\max_{t>t_*}|f_t(x)-f_{t_*}(x)|$ on a common path, with zero error for an empty tail. This bound excludes the single-median branch, changes caused by refitting and subsequent projection. The final ensemble averages logits, equivalent to taking a weighted geometric mean of odds. Averaging probabilities is a different decision rule.

## Precedents and scope

| Primary source | Relationship to the estimator |
|---|---|
| [Efron, 1979](https://sites.stat.washington.edu/courses/stat527/s14/readings/ann_stat1979.pdf) and [Rubin, 1981](https://people.eecs.berkeley.edu/~jordan/sail/readings/rubin.pdf) | The ordinary nonparametric bootstrap samples with replacement, giving multinomial counts. The Bayesian bootstrap assigns random probabilities through uniform spacings, equivalently a Dirichlet law. The multipliers in 128 are bounded, discrete and paired. They implement neither law. |
| [Breiman, Bagging Predictors](https://www.stat.berkeley.edu/~breiman/bagging.pdf), [Clyde and Lee, Bagging and the Bayesian Bootstrap](https://proceedings.mlr.press/r3/clyde01a.html), [Huggins and Miller, BayesBag](https://arxiv.org/pdf/2007.14845) | Bagging averages versions of a predictor fitted on resampled data. BayesBag averages posterior probabilities across bootstrap datasets to stabilize model selection. Here all draws reuse fixed predictions and alter validation evidence only. A single subsequent refit per path costs much less than retraining every draw. Bayesian posterior calibration does not follow. |
| [Lacoste et al., ICML 2014, §3.2](https://proceedings.mlr.press/v32/lacoste14.pdf) and [Tsamardinos et al., BBC-CV](https://doi.org/10.1007/s10994-018-5714-4) | The former estimate which predictor minimizes risk using a common matrix of losses. The latter bootstrap selection on saved out-of-sample predictions to estimate performance after tuning. Here soft weights are assigned to every evaluated prefix. The procedure supplies no bias-corrected risk estimate. |
| [Caruana et al., ICML 2004](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf), [Wenzel et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/481fbfa59da2581098e841b7afc122f1-Paper.pdf), [Wei, Yang and Wainwright, 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/a081cab429ff7a3b96e0a07319f1049e-Paper.pdf) | Validation-based ensemble selection, diversity from hyperparameters and averaging boosting iterates are established ideas. Here path identity and iteration share a probability table. A draw weights individual losses without optimizing the predictive loss of the combined ensemble. |
| [Hammersley and Morton, 1956](https://doi.org/10.1017/S0305004100031455) and [Shah and Samworth, Definition 1](https://www.statslab.cam.ac.uk/~rjs57/SSFinal.pdf) | Antithetic variates and disjoint half-sample pairs have direct precedents. Complementary pairs stability selection aggregates variable selections. Its error bounds do not automatically apply to these normalized weights or to medians of selected horizons. |
| [Papandreou and Yuille, Perturb-and-MAP](https://www.cs.jhu.edu/~ayuille1/Pubs10_12/PapandreouYuille_PerturbAndMap_ieee-c-iccv11.pdf) | Both methods perturb scores. Perturb-and-MAP optimizes a noisy energy. Here noise is correlated across prefixes through shared rows, and every draw retains a soft distribution. Only a zero-temperature limit with unique minimizing loss reduces the draw to a single winner. |

## Two exact diagnostics

**Scale of the perturbation.** Fix the loss matrix and draw a uniform sign vector independently of it. For $n>1$ and any difference of two loss columns $d_i$, exchangeability gives $\mathbb E s_i^2=2m/n$ and $\mathbb E s_i s_j=-2m/[n(n-1)]$ for $i\ne j$ because $\sum_i s_i=0$. Consequently

$$
\operatorname{Var}\left(\frac{a}{\tau}\sum_i s_i d_i\right)
=\frac{a^2}{\tau^2}\frac{2m}{n-1}\sum_i(d_i-\bar d)^2 .
$$

The factor $2m/(n-1)$ becomes $1$ for odd $n$ and $n/(n-1)$ for even $n$. With the same total mass, the analogous factors for multinomial counts and $n$ times uniform Dirichlet weights are $1$ and $n/(n+1)$, respectively, by their covariance matrices. Similar second moments can conceal different tail behavior. A candidate advantage constant across observations is untouched, even when both candidates have highly variable individual losses.

**Two candidates versus three.** Let $d$ be the unperturbed log mass ratio of exactly two candidates, including the prior. One pair adds opposite shifts $\pm r$ to $d$. Elementary simplification of the two logistic probabilities gives

$$
\frac{\sigma(d+r)+\sigma(d-r)}{2}
=\frac12\left(1+\frac{\sinh d}{\cosh d+\cosh r}\right).
$$

The average lies between $\sigma(d)$ and $1/2$, preserving the ranking. With three equally weighted candidates, two validation rows, unit amplitude and temperature, take loss vectors $(4,4)$, $(8.5,0.5)$ and $(4.5,4.5)$. The first candidate has lowest total loss. The second gets the largest average normalized mass, winning decisively on one half. These are feasible binary log losses. The [tests](../../tests/test_blend128.py) check both cases. Treating the perturbation as a universal temperature increase would miss this behavior.

For independent pairs conditional on a fixed matrix, the sample mean of each paired mass converges to its expectation. The two draws within a pair are dependent. Variance reduction against two independent draws requires negative covariance for the quantity under study. Pairing alone gives no such guarantee for a general multicandidate mass. A conditional quantile can change discontinuously if limiting cumulative mass lands exactly on the threshold. Neither convergence nor numerical agreement predicts test risk.

## Development evidence and what remains to be tested

In the [128 journal](../../results/128/runs.jsonl) `adaptive` and `ordinary` have identical validation-curve hashes on all 50 designs, with some selected horizon changing on each design. The direct matched comparisons below use one split per task. The [summary table's](../../results/128/means.csv) `wins` column instead compares to the historical PairedTableBoost.

| Panel | Tasks | Lower log loss with perturbation | Mean Δ log loss | Mean Δ AUC |
|---|---:|---:|---:|---:|
| 100 | 26 | 14 | +0.0000195 | −0.003721 |
| 118 | 24 | 13 | −0.0002311 | −0.000660 |
| Combined | 50 | 27 | −0.0001008 | −0.002252 |

Differences are `adaptive` minus `ordinary`. The small mean log-loss improvement is uneven across the two familiar panels and accompanies lower mean AUC on both. These data supported development. They cannot establish superiority on a fresh panel.

For a stronger test, fix the validation matrix, prior, temperature, refit rule and number of score evaluations. Compare ordinary weighting, independent half samples, complementary pairs, multinomial and Dirichlet weights, then separate a single median from folded prefix mixtures. Vary only the perturbation stream to measure Monte Carlo variability. Separately repeat the full split, selection and training procedure. For grouped observations, perturb independent groups and report how unequal group sizes affect total mass. A common seed is used by several procedures in the current estimator, so an independent perturbation seed is preferable for conditional diagnostics.

Validation outcomes already affect which prefixes are evaluated through patience and hence the prior normalization. Resampling the saved rows does not reproduce the search under a new stopping history. The [shared implementation](run.py) reuses fits across the declared arms with matching path settings. Its cache key assumes fixed training settings outside those arms. Additional studies varying depth, penalty, seed or patience need distinct cache keys. Projected logit explanations remain exact for the resulting fitted model, while explanation stability across fits requires separate measurement.
