# What one sweep establishes for threshold parity

The [population result](gain.md) concerns a **single sign coefficient** with a ridge penalty and an unpenalized intercept. At a constant starting logit, take independent continuous inputs, the correct support and a conditional mean with two distinct levels indexed by the true parity. Starting at marginal medians, exact coordinate maximization recovers every interior cut in one pass. Uniqueness concerns quantile positions. Thresholds inside the same gap in a marginal distribution can be observationally identical.

## Closest algorithmic precedent

[Lou and Obukhov, BDT, §3.2 and Algorithm 2](https://yinlou.github.io/papers/lou-kdd17.pdf#page=3) explicitly motivate backfitting with parity. They remove a test, optimize its replacement given the other tests and discuss using one pass. Their search can change the feature and evaluates squared error with a separate mean in each cell. The [alignment score](../../src/boostpaths/route_alignment.py) fixes the proposed features during refinement and ties every cell with the same parity to a common prediction. The subsequent routing table has more freedom.

**A comparison derived here.** Even the one-pass property has a close analogue. Consider the population squared-error version of a free-cell table on the same known support, one test per feature. Write $t_j$ and $s_j$ for true and trial signs and let $E[Y\mid X]=a+b\prod_j t_j$. By independence, the variance explained by cell means is

$$
\operatorname{Var}(E[Y\mid s_1,\ldots,s_d])
=b^2\left(\prod_j E\!\left[E[t_j\mid s_j]^2\right]
-\left(\prod_j E[t_j]\right)^2\right).
$$

For two interior cuts on one variable the nested upper tails have strictly positive covariance. Each factor is therefore positive and reaches one exactly when the trial sign determines the true sign, hence at the correct quantile. This idealized free-cell fit recovers the cuts in a sweep from **any interior initialization**. This observation concerns fixed features and unpenalized cell means. It makes no claim about the full BDT algorithm. A matched comparison should measure the finite-sample cost of fitting up to $2^d$ means versus pooling them into two levels.

## Other nearby results

* [Elomaa and Rousu (2000)](https://www.cs.helsinki.fi/TR/C-2000/1/) and [their 2004 extension](https://sci2s.ugr.es/keel/pdf/specific/articulo/Efficient_multisplitting_revisited_2004.pdf) reduce candidate cuts on an ordered attribute using segments of constant class proportions. Section 4 of [the supplement](gain.md) has a related boundary argument for signed gradient and curvature moments. A boundary maximizer alone need not select the signal breakpoint. The median argument keeps the trial parity centered until the final update.
* [Basu et al., iRF, Eq. 6 and simulations](https://arxiv.org/pdf/1706.08457#page=19) study recovery of interacting variables under thresholded XOR, including a threshold chosen to retain marginal signal. [Donick and Lera](https://arxiv.org/pdf/2009.14572#page=5) optimize depth-two lookahead blocks for XOR-like patterns. [Behr et al.](https://arxiv.org/pdf/2102.11800#page=4) prove forest interaction recovery under a model with disjoint basic interactions. Support recovery and exact cut recovery conditional on support are separate targets.
* [Li et al., Appendix A.3](https://arxiv.org/pdf/1911.13068#page=11) fit eight-way XOR with blockwise neural network optimization. [Tu et al., §§2–3](https://arxiv.org/pdf/1405.6804#page=2) discuss coordinate descent for boosting and use layered logical classifiers for XOR. These are precedents for fitting XOR with iterative procedures. Their updated parameters differ from the individual thresholds in the profiled Newton score.

## The binary bound and its limits

Under the conditional moment assumption in [Lemma 1](gain.md), use the curvature-weighted law $Q$ and orient $s$ for nonnegative covariance with $t$. Write $A=C/V=1-e(s)$ and $B=C/W$ in the lemma's notation. These are Youden's index and its reverse, also called informedness and markedness. Their product equals squared Matthews correlation [as discussed by Powers, Eq. 22](https://arxiv.org/pdf/2010.16061#page=7). For $W>0$ the normalized ridge $\rho=\lambda/H$ gives

$$
\frac{D(s)}{D(t)}=\frac{W}{W+\rho}AB+\frac{\rho}{W+\rho}A^2\le A .
$$

The zero-variance candidate has zero gain. At zero ridge and positive variances the bound also follows from a classical inequality. Squared maximal correlation is bounded by the Dobrushin coefficient of the binary channel from $t$ to $s$ [reviewed by Polyanskiy and Wu, Eqs. 7–9](https://people.lids.mit.edu/yp/homepage/data/simple-IMA.pdf#page=5). The specific connection here is the ridge-weighted mixture and its use on the last coordinate. No priority claim is implied.

**Null search.** Under a constant conditional response mean the first-step population gains vanish. Maximizing empirical gains still selects noise. [Boulesteix (2005)](https://epub.ub.uni-muenchen.de/1776/1/paper_407.pdf) illustrates how even a single ordered cut search changes the null law. The fixed-grid gap condition does not calibrate the pilot's logarithmic charge, learned bins, reused screening rows or later boosting rounds. A null experiment should repeat the entire search on exchangeable null labels and evaluate the selected rule on untouched data.
