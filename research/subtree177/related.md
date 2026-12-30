# 177. SubtreeBoost and earlier work on averaging tree prunings

**The broad priority claim fails.** Prior work covers exact averaging over prunings, Bayesian shrinkage of tree coefficients, and even boosting in which each new predictor averages subtrees of a representative tree. The narrower research question is whether *curvature-weighted sibling contrasts* make this strategy useful inside second-order logistic boosting on data-dependent multiway tables. This targeted review establishes overlap. Priority for that exact combination remains open.

## The closest precedent is a boosted meta-tree

[Maniwa, Ichijo, Nakahara and Matsushima, 2024 preprint, §§2.2, 3 and 4.1](https://arxiv.org/pdf/2402.06386) describe a representative CART tree whose prunings form a meta-tree. They use a Bayesian predictive average within a meta-tree. Their GBDT variant learns the residual of the current predictor at each stage. The paper also discusses different weighting schemes across meta-trees. This directly anticipates sequential fitting of pruning mixtures. Their regression formulation uses conjugate models at terminal nodes. The main technical comparison for 177 concerns the prior on fitted functions and the resulting evidence for a split.

There are also earlier and later reports from the same research group.

* [Dobashi et al., 2021](https://www.mdpi.com/1099-4300/23/6/768) combine multiple representative trees in a Bayesian forest. [Nakahara et al.](https://arxiv.org/abs/2306.07060) address uncertainty over feature assignments by MCMC. In 177 the search selects one particular routing structure per round.
* [Maniwa et al., IEICE IT2022-28](https://ken.ieice.org/ken/paper/20220722FCLs/eng/) describe sequential construction for classification. [Ichijo et al., ISITA 2024, pp. 70–74](https://doi.org/10.23919/ISITA60732.2024.10858211) also address classification using an ensemble of meta-trees. Binary classification alone offers little basis for a priority claim.
* [Ichijo and Matsushima, IEEE MLSP 2025](https://doi.org/10.1109/MLSP62443.2025.11204340) explicitly study application to boosting. The [conference listing](https://2025.ieeemlsp.org/en/BEST-PAPER-AWARDS.html) confirms authorship and title. For the 2022 and 2024 classification reports and the 2025 MLSP paper I could verify abstracts or bibliographic records only. A manuscript should obtain and compare the full algorithms, especially their loss, leaf priors, and stagewise update, before claiming any first.

## What the current integral actually averages

The [estimator](../../src/boostpaths/subtree.py) grows a routing table using a subsample and the existing [ForkTable search](../../src/boostpaths/fork_kernel.py). On the rows of the current fit it computes residuals $y-p$ and curvatures $h=\max(p(1-p),10^{-6})$. The following identity applies **conditional on the fixed routes and these working quantities**.

For one sibling set let $G$ and $H$ be the vectors of child residual and curvature sums. A parent has one contrast block $d$ with $H^\top d=0$. Let $B$ have Euclidean-orthonormal columns spanning that hyperplane. With prior precision $\lambda I$ on the coordinates, power $a$, and $k$ columns of $B$, the active block has

$$
A=\lambda I+aB^\top\operatorname{diag}(H)B,\qquad
b=aB^\top G,\qquad
\bar d=BA^{-1}b,
$$

$$
\log L=\tfrac12\left(b^\top A^{-1}b-\log\det A+k\log\lambda\right).
$$

A descendant contrast has zero curvature-weighted sum over its support. Every ancestor is constant there. Distinct branches have disjoint support. These facts remove the cross terms in the quadratic, including those with the common intercept. This is orthogonality **between blocks**. Multiway coordinates inside one block can remain correlated. The [kernel](../../src/boostpaths/subtree_kernel.py) computes the same integrals without building $B$.

Under `nested`, a reachable active node continues with prior probability $q$. Its evidence relative to stopping is combined by

$$
Z_v=(1-q)+qL_v\prod_c Z_c,\qquad Z_{\rm leaf}=1.
$$

Nodes with fewer than two occupied children pass through their descendants without paying a split penalty. A downward pass multiplies conditional continuations along the path. Each fitted contrast is multiplied by its marginal inclusion probability. The resulting raw step includes the intercept, while `logz` excludes the common intercept evidence. The `local` alternative switches independent contrast blocks on or off, allowing descendants of an omitted split. It therefore averages a larger class of coefficient patterns.

The [independent dense check](../../tests/test_integral177.py) enumerates 82 rooted prunings and 512 independent patterns on a fully occupied tree with arities 2, 3, 2. It also checks empty and single-child branches. This establishes agreement on small instances before clipping. At runtime the implementation clips the *averaged logit step* to ±4, scales it, then continues boosting. Averaging probabilities, averaging clipped steps and sampling complete ensembles would give different estimands. Reusing the outcomes for split selection and integration leaves selection uncertainty outside the calculation. Neither a calibrated posterior for the classifier nor a compression guarantee follows. Deployment keeps the full table.

## Other direct antecedents

| Earlier result | Consequence for the claim |
|---|---|
| [Buntine, Learning Classification Trees, 1992, pp. 8–10 of the manuscript](https://www.eecis.udel.edu/~shatkay/Course/papers/BuntineClassificationTrees.pdf#page=8) | Bayesian smoothing and averaging for classification trees already reduce a sum over alternative prunings to a weighted prediction along the traversed branch. Buntine works with class probabilities. The current implementation sums changes of a fitted working logit. |
| [Willems, Shtarkov and Tjalkens, 1995](https://research.tue.nl/p/en/research-outputs/the-context-tree-weighting-method-basic-properties) and [Kontoyiannis et al., Bayesian context trees](https://arxiv.org/abs/2007.14900) | Context-tree weighting recursively mixes stopping and continuing. Bayesian context trees give an explicit prior and exact inference for variable-memory discrete processes. The product recursion is established. Here the local evidence belongs to a Gaussian working contrast at an internal node. |
| [Helmbold and Schapire, predicting with prunings](https://www.satyenkale.com/teaching/coms4771/content/HelmboldSc95.pdf) and [Mourtada, Gaïffas and Scornet, AMF](https://arxiv.org/abs/1906.10529) | Both show efficient aggregation over decision-tree prunings. AMF applies a CTW variant to online Mondrian forests, with cumulative predictive losses and random partitions. Its online performance bounds do not carry over to repeatedly selected batch Newton updates. |
| [Ma and Soriano, Markov groves](https://arxiv.org/abs/1602.03990), [Li and Ma, WARP](https://arxiv.org/abs/1711.00789), [Castillo and Ročková, Bayesian CART](https://arxiv.org/abs/1910.07635) | Spike-and-slab wavelet trees, exact upward and downward inference, and the link from tree sparsity to Haar shrinkage all have precedents. With two children of equal mass the contrast direction here is proportional to $(1,-1)$. With unequal masses it is proportional to $(H_2,-H_1)$. The distinctive design choice is a block prior in child-value coordinates, with masses recomputed each boosting round. Strict ancestry also differs from a general Markov prior that permits reactivation. |
| [Chipman, George and McCulloch, BART, 2010](https://doi.org/10.1214/09-AOAS285) and [Cinquin et al., Variational Boosted Soft Trees](https://arxiv.org/abs/2302.10706) | BART puts a prior on a sum of trees, uses posterior backfitting and supports binary outcomes via probit. Variational boosted soft trees approximate parameter uncertainty with differentiable routing. Study 177 integrates only within a single proposed hard tree and carries forward a point update. |
| [Chen and Guestrin, XGBoost, §2](https://arxiv.org/pdf/1603.02754), [Agarwal et al., ICML 2022, including Fig. S8](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf), [LightGBM path smoothing](https://lightgbm.readthedocs.io/en/v4.2.0/Parameters.html#path_smooth) | Newton leaf regularization and shrinkage toward ancestors are established in boosted trees. Hierarchical shrinkage scales parent-to-child differences using sample counts. LightGBM recursively smooths child estimates toward parent estimates. The 177 gate also depends on the local fit gain, determinant penalty and, for nested gates, descendant evidence. |

## Comparisons still needed

The [development study](plan.md) and [four arms](run.py) compare the existing unpruned update, local and nested gates, and half power. Their later trees can differ because earlier updates change the gradients. A useful publication would isolate the following effects.

1. **Terminal priors versus contrast priors.** On identical stored routes and residuals implement a meta-tree control with a separate scalar Gaussian prior per terminal value. Its stop likelihood integrates one intercept over that node and its continue likelihood multiplies child evidences. Match prior predictive scale, keep the same continuation probability, and label this a Newton adaptation. A reproduction of Maniwa et al. §4.1 on squared-error regression would test the published formulation directly.
2. **Shrinkage versus averaging.** Compare count-based hierarchical shrinkage, its curvature-based adaptation, tuned LightGBM path smoothing, and a single maximum-posterior pruning under the same evidence. Evaluate a fixed-tree update first and then refit whole paths. Include a depth-matched independent gate baseline. With constant $q$, an active node below $d$ active ancestors has marginal prior inclusion $q^{d+1}$ under nesting and $q$ under the present local control. Their contrast combines dependence with stronger prior shrinkage at depth.
3. **Power versus ridge.** At fixed routes and working data the active mean at power $a$ equals the unit-power mean with ridge $\lambda/a$. The determinant ratio also matches, while the quadratic gain is multiplied by $a$. A half-power comparison alone confounds smaller updates with changed inclusion weights. Vary these separately, keeping the tree-search ridge fixed.
4. **Selection and external validity.** Independently grow routes and estimate the evidence on disjoint rows, alternating roles to measure the cost of data reuse. Compare to binary BART, AMF under a documented online ordering and tuned CatBoost, LightGBM and XGBoost under matched search and CPU budgets. Use fresh datasets and report calibration, paired loss, latency and the same attribution diagnostics. Any interpretability claim needs separate evidence. Soft shrinkage can leave all tested fields in use.

The defensible contribution is an implementation and a testable hypothesis about the choice of contrast prior and shrinkage in logistic boosting. A claim of general superiority or original invention of subtree averaging would exceed the available evidence.
