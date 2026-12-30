# CompactBoost in relation to prior work

This targeted review covers papers available by 29 December 2026. It distinguishes the algorithm selected in [085](plan.md) from earlier BoostPaths variants. It does not establish priority for a combination of methods.

## Related work

### Choosing and combining weak learners

The closest precedent for comparing different learners on a separate fraction of each boosting batch is [Zang and Isbell, MBoost, IJCAI 2007, Algorithm 1](https://ijcai.org/proceedings/2007/0185.pdf). They resplit the data at each round, fit several hypotheses, select and weight a hypothesis using validation examples, and update the example weights on that subset. This predates the use of within-round validation in BoostPaths. [Sigrist, KTBoost, Algorithm 1](https://arxiv.org/pdf/1902.03999) compares a tree with a penalized kernel regression update by empirical risk. [Parnell et al., SnapBoost, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/7fd3b80fb1884e2927df46a7139bb8bf-Abstract.html) samples a subclass at each Newton step, including trees and linear regressors on random Fourier features. Even fitting two weak learners per iteration has precedents. [Lu et al., AISTATS 2020, §3](https://proceedings.mlr.press/v108/lu20a/lu20a.pdf) fit a residual and an error-corrected residual for acceleration.

The distinguishing question here is whether a second direction can **complement a particular tree**. On a search round, let $u$ be the scaled tree increment, $v$ a scaled candidate correction, and $b=F+u$ the proposed logit. The update is $b-su+tv$ with $(s,t)\in[0,1]^2$. The [solver](../../src/boostpaths/pulse_kernel.py) scores each displacement $d=-su+tv$ on the complement of the proposal rows by

$$
(y-\sigma(b))^\top d - \tfrac12\lVert d\rVert_Q^2 - \lambda\lVert d\rVert_Q,
\qquad Q_{ii}=\frac{\tanh(b_i/2)}{2b_i},\quad Q_{ii}(0)=\tfrac14.
$$

The curvature follows the [Jaakkola–Jordan logistic bound, Eq. 4](https://proceedings.mlr.press/r1/jaakkola97a/jaakkola97a.pdf). The tree can be retained in full, attenuated, or removed. The bound concerns observed loss on the comparison rows relative to the tree proposal. Previous rounds can already depend on those labels. The penalty therefore has no general confidence-level interpretation. The two coefficients and intermittent search were introduced earlier in [PulseBoost, 076](../fast076/method.md).

### Products of stumps and sparse projections

**The strongest overlap for the threshold search is PRODUCTBASE.** [Kégl and Busa-Fekete, ICML 2009, §2.3, Fig. 3 and Remark 1](https://icml.cc/Conferences/2009/papers/231.pdf) fit products of classifiers by reoptimizing one factor at a time against transformed labels. They explicitly describe parity on thresholded real features. [Reyzin, AAAI 2014](https://www.levreyzin.com/assets/pdf/Reyzin14.pdf) studies sparse parity functions as weak learners for binary inputs. Both the representation and cyclic optimization have clear precedents.

CompactBoost first [screens products](../../src/boostpaths/contrast_kernel.py) of orders two through four at approximately balanced cuts, with up to 96 proposed subsets per order and up to 768 screening rows. For the leading subset of each order, [two cyclic sweeps](../../src/boostpaths/compact_kernel.py) may adjust the binned thresholds while keeping the columns fixed. Write $z_i\in\{-1,1\}$ for a product, $r_i$ for the log-loss residual, $h_i$ for its positive curvature weight, and $\bar z_h=\sum_i h_i z_i/\sum_i h_i$. The search ranks cuts by

$$
\frac{[\sum_i r_i(z_i-\bar z_h)]^2}{\sum_i h_i(z_i-\bar z_h)^2+\lambda_2}.
$$

An improved version competes alongside the original on the comparison rows. Moving thresholds cannot recover a discarded subset, and a higher proposal score need not improve final test loss.

Sparse projection boosting also has a long history. [Zhang et al., CVPR 2008](https://iacl.ece.jhu.edu/proceedings/cvpr2008/papers/016.pdf) regularize projection pursuit with an L1 penalty for additive regression and classification. [Kraus et al., IGANN, 2024, Fig. 1](https://doi.org/10.1016/j.ejor.2023.06.032) boost neural functions with individual-feature connectivity. [Enouen and Liu, SIAN, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5a3674849d6d6d23ac088b9a2552f323-Abstract.html) select sparse sets of higher-order interactions and fit additive subnetworks. [Behzadimanesh et al., 2026](https://arxiv.org/pdf/2609.06426) boost oblique rules learned with sparse logistic regression.

The [085 implementation](../../src/boostpaths/compact.py) uses greedy ridge selection for linear and tanh directions. A separate proposal applies tanh to a difference of two squared projections. Its axes come from a restricted, zero-diagonal matrix of residual-weighted second moments, related to [Li's principal Hessian directions](https://doi.org/10.1080/01621459.1992.10476258). The restriction, removal of diagonal entries and ordinary eigendecomposition limit the analogy. A bound on the number of input columns per term permits exact local attribution even when many columns enter the ensemble.

### Exact attribution for sums of small functions

For a fixed reference $r$ and groups of encoded columns, the game is $v(S)=F(x_S,r_{\bar S})$ on the **logit** scale. We average across four references in [087](../compact087/plan.md). This is a baseline game in the sense of [Sundararajan and Najmi, ICML 2020](https://proceedings.mlr.press/v119/sundararajan20b.html). [Jullum, Redelmeier and Aas, §2, Theorem 2.2](https://arxiv.org/pdf/2106.12228) distinguish a game with groups as players from summing individual attributions and give sufficient conditions for equality in their setting. The two operations can also differ for fixed references.

The underlying computation has direct precedents. [Wang, Wang and Inouye, Shallow ShapNet, ICLR 2021, Theorem 2](https://arxiv.org/pdf/2104.02297) obtain exact Shapley values by aggregating sparse modules. [Hu and Wang, 2023 preprint, Proposition 1](https://arxiv.org/pdf/2309.02417) explicitly derive summation of component values for known functional decompositions under additivity and the dummy property. [Filom et al.](https://arxiv.org/abs/2302.08434) exploit the small feature sets and symmetry of oblivious trees for marginal attributions. [Gorji, Amrollahi and Krause, FourierSHAP, NeurIPS 2025, Theorem 2](https://papers.neurips.cc/paper_files/paper/2025/file/1b331c20064e37e204a5bcd12481bfac-Paper-Conference.pdf) derive exact contributions for a sparse Boolean Fourier representation. Approximating a predictor by that representation can introduce a separate error.

For $F=\beta+\sum_j f_j$, restrict a uniform permutation of groups to the groups used by $f_j$. The restricted order is uniform, and every other group has zero marginal effect on that term. Linearity then gives the full attribution by addition. With $k_j$ input columns or split tests per term, a conservative arithmetic bound per object and reference is $O(p+\sum_j k_j2^{k_j})$ for $p$ encoded inputs and nonconstant terms. The default tree depths are six and four. Each added projection or product uses at most four columns. [Discrete terms](../../src/boostpaths/shapley.py) switch all altered bits of a group together. [Smooth terms](../../src/boostpaths/compact_kernel.py) enumerate assignments to their distinct groups. Conditioning missing features on observed ones, transforming the final logit to a probability, or feeding previous logits into nonlinear terms would require a separate argument.

For example, consider the product of three signs with endpoints $(-,+,-)$ and $(+,-,+)$. Each individual player receives $-2/3$ by symmetry. If the first two signs encode one category, switching them jointly leaves the product unchanged. Their joint attribution is zero and the third player receives $-2$. Summing their individual values would give $-4/3$. This illustrates why explanation tests must specify the players as well as the reference. More generally, an even number of sign flips on separate players gives zero contribution to every player in a single product despite a potentially strong interaction. Recovering a true interaction therefore calls for a separate test.

## Evidence and limits of the contribution

Relative to 076, the candidate contribution is an integrated training procedure that removes nonlinear dependence on previous logits, caps the width of corrections, refines thresholds, and reuses the remaining rows for leaf estimation on rounds without search. The selected penalty increases as $0.5+2.2t/(t+15)$ for zero-based iteration $t$. Optional depth pooling and dense linear corrections are disabled. The candidate solver, the logistic bound, the parity representation, and the Shapley identity all have antecedents.

* **Selection.** The [085 pilot](pilot.py) compared 24 configurations over three stages on 53 familiar tasks. The selected [move_decay](../../results/085/threshold.csv) averaged 0.431970 log loss, slightly above [PulseBoost](../../results/076/tuning.csv) at 0.431854. These are development results. The 24-row diagnostic in 085 uses a mean reference and encoded columns.
* **Explanation audit.** In [087](../compact087/findings.md), a common permutation design on 20 familiar tasks required 47.52% of original feature groups for 90% of absolute attribution mass, versus 51.16% for PulseBoost. With the prespecified three-percentage-point margin and correction across 15 comparisons, only five of nine comparisons against the three libraries passed. None of the three refit-stability comparisons passed. Exhaustive checks of 48 small games agreed within $1.7\times10^{-14}$. Exact computation, concentration of attribution mass, and usefulness to people are separate claims.

## Falsifiable comparisons for a paper

1. **Threshold search.** Compare fixed cuts, fixed-support refinement, and a PRODUCTBASE-style learner allowed to replace a column. Match both the number of scored proposals and, separately, total CPU. Vary threshold displacement, order, nuisance dimension and correlation. Record true-support recall before refinement, acceptance after refinement, and independent log loss. Gains confined to cases where the true subset was supplied establish a conditional fitting result.
2. **Value of mixed steps.** At identical frozen logits and candidate lists, compare a single winner on comparison rows, random family choice, the diagonal $s=t$, the additive edge $s=0$, and the full rectangle. Evaluate on a fresh third block. Repeat end-to-end with a matched tree-only control and separate switches for leaf reuse and the penalty schedule. The [086 ablations](../components086/plan.md) change entire training trajectories and serve a different purpose. A gain in the surrogate alone is insufficient.
3. **Value of bounded support.** Compare CompactBoost with PulseBoost, [GA²M](https://www.microsoft.com/en-us/research/publication/accurate-intelligible-models-pairwise-interactions/), IGANN, SIAN and the three tree libraries on new sources. Fix grouping, score scale and background, quantify approximation error separately, and jointly report predictive loss, attribution time, compactness and refit stability. For a human-interpretability claim, measure users' ability to anticipate predictions under realistic feature changes, with randomized presentation and a predefined accuracy and time endpoint.

These are proposed tests. The [088 protocol](../holdout088/plan.md) addresses predictive comparisons with predefined controls. It cannot settle claims about mechanisms, missing competitors or human understanding.
