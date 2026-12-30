# 188–192. Prior work on scoring and refitting tree prunings

**The narrow research question is whether held-out evidence for a proposed tree can usefully shrink a different, refitted logit update.** Both the split-sample weighting rule and the full-sample refit have close precedents. So do exact pruning averages, boosted meta-trees and parity search. The strongest candidate contribution is their particular combination with curvature-centred sibling contrasts and a bounded search for multiway routes. This targeted review leaves priority for that combination open.

## A direct precedent for the two sets of coefficients

[Yang, 2003, Algorithm 1, pp. 786–787](https://www3.stat.sinica.edu.tw/statistica/oldpdf/a13n313.pdf#page=4) fits regression models on one half, computes weights proportional to their predictive Gaussian likelihoods on the other half, then combines estimates **fitted on the entire sample**. Step 5 explicitly switches from sample size $n/2$ to $n$. This is adaptive regression by mixing (ARM). [Yu, Yang and Yang, 2022, Algorithm 2, p. 705](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A32n203.pdf#page=11) give the logistic version of the weighting rule with a complexity prior and a product of Bernoulli probabilities, then average the weights over repeated splits.

[188](run.py) grows a routing tree on discovery rows $A$. Its [kernel](../../src/boostpaths/ratio_kernel.py) estimates centred sibling increments on those rows. Let $T$ range over its rooted prunings, $\pi_T$ be their probabilities under the branching prior, $f$ the current logits and $u_T^A$ the sum of retained proposed increments excluding the common intercept. Write $L_B$ for Bernoulli likelihood on scoring rows $B$ and $s$ for the proposal scale. Then

$$
R_T=\frac{L_B(f+s u_T^A)}{L_B(f)},\qquad
Z=\sum_T \pi_T R_T,\qquad
w_T=\frac{\pi_T R_T}{Z}
=\frac{\pi_T L_B(f+s u_T^A)}{\sum_U\pi_U L_B(f+s u_U^A)}.
$$

The reference likelihood cancels in the normalized weights. Algebraically this is one split of logistic ARM on a structured family. The reference matters for interpreting $Z$. Here fitting one contrast per sibling set defines every candidate by truncation, so there is no separate logistic optimization for each pruning. The standard held-out [189 update](../../src/boostpaths/ratio_boost.py) holds these weights fixed while recomputing centred Newton contrasts on the rows of the current fit, with quadratic power ½ instead of the proposal's 1. This changes their scale and potentially their centring. It adds a common refitted intercept and applies a shared step limit and learning rate. The resulting average is in logit space. These are plug-in estimates with no integration over coefficient uncertainty or alternative routing structures. The likelihood of the deployed step can differ from every quantity used to construct $Z$.

## Exact computation and the limits of inference

A reached node $v$ has fixed ancestor shifts. Its log likelihood change $\ell_v$ compares adding its proposed child shifts with stopping there. Path increments telescope and sibling branches score disjoint rows. For continuation probability $q$, the [upward recursion](../../src/boostpaths/subtree_kernel.py) is

$$
Z_v=(1-q)+q\exp(\ell_v)\prod_c Z_c,\qquad Z_{\rm leaf}=1.
$$

A node with fewer than two occupied discovery children passes through its descendants. A downward pass gives marginal inclusion probabilities. Multiplying each refitted contrast by its inclusion probability implements the weighted sum without enumerating prunings. The deployed table still contains the original routes, so soft shrinkage alone gives no reduction in support.

This is a form of [context-tree weighting, Willems, Shtarkov and Tjalkens, 1995](https://research.tue.nl/p/en/research-outputs/the-context-tree-weighting-method-basic-properties). [Kontoyiannis et al., §3.1](https://arxiv.org/pdf/2007.14900) derive exact Bayesian evidence for discrete context trees. [Helmbold and Schapire, 1997](https://www.satyenkale.com/teaching/coms4771/content/HelmboldSc95.pdf) and [Mourtada, Gaïffas and Scornet, AMF, §1.4](https://arxiv.org/pdf/1906.10529) already aggregate decision-tree prunings efficiently. In AMF, exponential weights track cumulative online loss on randomized partitions. Here prediction errors are evaluated in a batch on a supervised tree. Online regret guarantees require their own analysis.

[Maniwa et al., §§3–4.1](https://arxiv.org/pdf/2402.06386) already build boosted ensembles of meta-trees, each averaging prunings of a representative tree. Their regression formulation fits residuals with Bayesian terminal models. A [2022 classification report](https://ken.ieice.org/ken/paper/20220722FCLs/eng/) and [Ichijo and Matsushima's MLSP 2025 paper](https://doi.org/10.1109/MLSP62443.2025.11204340) deserve full algorithm comparisons before any priority claim. For these two reports I verified the abstract or [conference record](https://2025.ieeemlsp.org/en/BEST-PAPER-AWARDS.html) only.

[Universal inference, Wasserman, Ramdas and Balakrishnan, equations 3–5](https://arxiv.org/pdf/1912.11436) supplies the relevant split likelihood argument. In [188](run.py), condition on all features, the split, discovery labels and proposal randomness. If the scoring labels independently follow the specified baseline and the proposals and prior are fixed under this conditioning, each likelihood ratio has expectation one by summing its numerator over all label vectors. Hence $E[Z]=1$ and $\Pr(Z\ge20)\le0.05$. This concerns a single, correctly specified null. The refit happens afterwards.

In [189](../transfer189/plan.md), the initial intercept uses labels from the current fit and subsequent rounds inherit earlier updates. Disjoint indices alone cannot ensure the conditional argument. The reuse control even scores on the discovery rows. Reversing roles at the next round in `swap` changes the predictor. The crossfit variant of universal inference averages two ratios for the same null. Sequential significance, unbiased importance and calibration of refitted predictions remain unproved.

## Other ways to separate search from evaluation

[Adler and Painsky, CVB, §3](https://arxiv.org/pdf/2109.05468#page=12) rank features by foldwise performance of fitted splits, apply CART splitting and stop on estimated generalization error. [Zhang, Zhang and Li, UnbiasedGBM, §5.2](https://ijcai.org/proceedings/2023/0515.pdf#page=5) reserve separate samples to find each feature's threshold, choose the feature, and decide whether its gain warrants splitting. In 188 the entire proposed routing structure precedes scoring, and descendant evidence affects ancestor retention. A strong split excluded by discovery cannot be recovered by reweighting.

## The 190 interaction search

[Drake and Ventura, IJCAI 2009](https://www.ijcai.org/Proceedings/09/Papers/176.pdf) search for large Walsh coefficients with boosting in mind. [Reyzin, AAAI 2014](https://www.levreyzin.com/assets/pdf/Reyzin14.pdf) uses sparse parities as AdaBoost learners. [Thanei, Meinshausen and Shah, JMLR 2018](https://jmlr.org/papers/volume19/16-515/16-515.pdf) screen product interactions by inner products through randomized closest-pair search. Bit-plane dot products also have established precedents such as [BISMO](https://arxiv.org/pdf/1806.08862).

The [190 screen](../../src/boostpaths/bit_screen.py) enumerates orders 2–4 among at most 24 sampled encoded columns, up to 12,926 terms on at most 512 discovery rows. Each sign tests whether the binned coordinate reaches 8 on its 0–15 scale. The pilot quantizes $g-h\sum g/\sum h$ to integers from −7 to 7. XOR, bit masks and population counts compute the centred ridge score $(r^\top z_c)^2/(\|z_c\|^2+\lambda)$ exactly for quantized residuals $r$ and centred sign parity $z_c$. Correlated or imbalanced signs can give lower-order effects nonzero scores. This is a screening statistic, with no general guarantee of interaction purity.

The winning subsets populate [routing candidates](../../src/boostpaths/fork_kernel.py) with a 4×4 grid for pairs or full binary cells for triples and quadruples. The downstream routing can learn effects other than parity. [190](../route190/run.py) matches dictionary size at the root and uses synthetic laws aligned with the screen. The actual number of histogram evaluations can differ as trees grow. [198](../198.md) and [199](../199.md) examine displaced thresholds.

## Critical comparisons

Compare CVB and UnbiasedGBM directly at matched search budgets. On identical routes compare held-out weights, their best single pruning, Gaussian integration and a terminal-prior meta-tree. The restricted control in 189 already keeps the proposal sample for coefficient estimation at half power. A fixed-tree factorial comparison should vary fit rows and power separately, then compare averaging probabilities with averaging logits. For [191](../screen191/plan.md) compare exact real-valued scoring, packed scoring, and additional random proposals at equal time. The [192 profiles](../../src/boostpaths/route_profiles.py) change several settings together and are [selected on familiar data](../hedge192/plan.md). Only two balanced paths swap sample roles and the shared profile uses no held-out ratios. A profile victory alone cannot establish the value of independent scoring, parity search or explanation quality.
