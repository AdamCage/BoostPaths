# Study 251. What the validation experiment adds

[Manuscript](theory.md) · [Earlier review of split rules](../common250/related.md) · [Counterexamples](separation.py) · [Protocol](plan.md)

## Winner probabilities

[Lacoste et al.](https://proceedings.mlr.press/v32/lacoste14.html) use holdout evidence to estimate how probable it is that a predictor is the best one, including a bootstrap implementation. This is the closest precedent for our weighting target. [Rubin](https://people.eecs.berkeley.edu/~jordan/sail/readings/rubin.pdf#page=2) gives the Bayesian bootstrap construction. [Yao, Vehtari, Simpson and Gelman](https://arxiv.org/abs/1704.02030) discuss stacking and bootstrap stabilization of pseudo-BMA. Optimizing the score of a pooled predictor, averaging scores through exponential weights and counting how often a candidate wins are different procedures.

We condition on validation logits after early stopping. Each possible validation row defines one direction of class-preserving change. Integrating the argmin exactly along every direction eliminates sampling error for this law. The comparator samples independent Dirichlet weights in each class with a concentration chosen to match both moments. It uses the same fitted predictors, row losses and logit combination. The 512 draws introduce sampling noise. We give closed-form examples with three candidates and with a growing collection in which the theoretical winner probabilities can become almost disjoint. Both examples concern specified loss arrays. Neither supplies evidence that these arrays are typical of fitted boosters.

## Pooling and robustness

For binary outcomes averaging logits implements a logarithmic opinion pool. [Heskes](https://papers.neurips.cc/paper/1413-selecting-weighting-factors-in-logarithmic-opinion-pools.pdf#page=1) discusses the cross-entropy decomposition for these pools. We use its disagreement term to distinguish the cost of choosing worse constituents from the benefit of combining them. The algebra is standard. Our extra calculation expresses the first cost on validation as a sum over changes of the minimizing line, with sharp constants under two laws. Validation loss is reused, so this gives no unbiased estimate of future risk.

Exact bounds on linear expectations with moment constraints are classical. See [Bertsimas and Popescu](https://epubs.siam.org/doi/abs/10.1137/S1052623403430610). Conditioning on a single row leaves one bounded random amplitude with a fixed mean. The loss of interest is constant on finitely many winner intervals. In this case two endpoints suffice in the closure. We use that reduction for signed field comparisons, where different contrasts may have different worst laws.

[Laberge et al.](https://www.jmlr.org/papers/v24/23-0149.html) study consensus about attributions in a set of well-performing models. Our set consists of mixtures reachable by changing the conditional amplitude laws, keeping the validation directions, stopping times and background fixed. [Lundberg, Erion and Lee](https://arxiv.org/abs/1802.03888) provide an important point of reference for exact attribution in tree ensembles. We use an explicit substitution game over fields, including all columns representing one field. The operation has limitations under feature dependence, as illustrated by the need to specify a removal mechanism in [Covert, Lundberg and Lee](https://jmlr.org/papers/v22/20-1316.html).

## Predictors and scope

[Hornung and Boulesteix](https://doi.org/10.5282/UBM%2FEPUB.75269) already consider splits on two variables in Interaction Forests. [Agarwal et al.](https://proceedings.mlr.press/v162/agarwal22b.html) connect hierarchical shrinkage and orthogonal tree components. Our primary single-configuration model specializes a control from [study 250](../250.md). We reuse gains on one side of an axis when the next histogram bin on that side is empty. The frozen checks demand matching predictions and topology. The change to proposal four additionally allows subsampling. The transfer law also applies to three other boosting libraries.

This review identifies close precedents. A priority claim would require a wider search covering perturbation methods, model averaging and stability of post-selection explanations, together with independent empirical replication.
