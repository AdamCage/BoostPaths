# StrandBoost and prior work on kernel regression and variance components

The closest precedents depend on the step being examined. **HSIC Lasso** gives the form of the sparse regression. **Restricted Haseman–Elston regression** gives its variance-component interpretation under a moment model. **Group-adaptive ridge regression** already learns shrinkage from moments. The distinctive question here is how to join these steps when rows from the same entity cannot provide evidence of a shared effect.

## Which pairs carry evidence?

Let $M^A_{ij}$ indicate that two rows share a cell of partition $A$. Each row in group $g$ has weight $1/n_g$. On pairs from different groups, fit additive endpoint effects $s_i+s_j$ by least squares with weights $W_iW_j$. Write $P$ for the residual projection. It acts on the observed edges of a complete multipartite graph. Each ordered pair of groups has total weight one.

With singleton groups this is exactly [Székely and Rizzo's U-centering, Definition 2](https://real.mtak.hu/44934/1/pdcov.pdf#page=5), applied to off-diagonal entries. [Zhang, Theorem 2.2](https://arxiv.org/pdf/2608.01364v4#page=5) explicitly derives the additive endpoint regression for a complete graph. The more general normal matrix is a weighted signless Laplacian. Uniqueness on components containing odd cycles follows from the familiar bipartite null-space criterion of [Cvetković, Rowlinson and Simić, Corollary 2.2](https://dspace.stir.ac.uk/bitstream/1893/18460/1/Signless%20Laplacians%20Open%20Archive.pdf#page=4).

Inverse cluster-size weighting has a long history in marginal estimation, including [Williamson, Datta and Satten](https://doi.org/10.1111/1541-0420.00005). [Liu et al.](https://proceedings.neurips.cc/paper/2021/file/51be2fed6c55f5aa0c16ff14c140b187-Paper.pdf) retain empirical HSIC and derive its null distribution under cluster dependence. Here cluster membership enters the projection itself. Filling forbidden blocks with zeros and then centering on the full graph would include those blocks in the least-squares fit.

A useful boundary case is a key constant within every group. Its projection reduces to ordinary U-centering on $G$ groups. Its score can then be computed on group-mean responses. When keys vary within a group, the within-group deviation term in [equation (1)](theory.md) retains row-specific information.

## Sparse regression in the space of pairs

For $F^A=PM^A$, $Y_{ij}=y_i y_j$ and $q_A=\|F^A\|$, the [joint fit](../../src/boostpaths/strand_paths/solver.py) on eligible directions minimizes

$$
\frac12\left\|PY-\sum_A t_A F^A/q_A\right\|^2
+\lambda\sum_A t_A+\frac{0.02}{2}\sum_A t_A^2,\qquad t_A\ge0.
$$

The inner product counts both orientations. Orthogonality gives $\langle F^A,PY\rangle=\langle F^A,Y\rangle$. For binary labels, the projected label-equality kernel is exactly $2PY$. With $n\ge4$ singleton groups, dividing the score by $n(n-3)$ gives [Song et al.'s unbiased HSIC statistic](https://www.jmlr.org/papers/volume13/song12a/song12a.pdf#page=6) for the equality kernel and the linear label kernel. The algebraic identity holds sample by sample. Unbiasedness as a population estimator requires the corresponding sampling and fixed-kernel assumptions.

[Cortes, Mohri and Rostamizadeh](https://www.jmlr.org/papers/v13/cortes12a.html) learn nonnegative kernel combinations by centered alignment. [Yamada et al., equation (3)](https://www.cs.ubc.ca/~lsigal/Publications/nc2014yamada.pdf#page=5) fit a centered response kernel by nonnegative Lasso on centered feature kernels. Their [LAND formulation, equations (1)–(2)](https://arxiv.org/pdf/1608.04048#page=4) also normalizes the kernels. [Chen, Wang and Zou](https://doi.org/10.3390/e28091027) use nonnegative elastic-net regularization with a self-supervised target. StrandBoost uses the weighted edge norm and leaves the response in probability-product units. The positive semidefinite matrix in its optimization is the Gram matrix of **partition residuals**. Individual residual arrays need not be positive semidefinite kernels on rows.

## What qualifies as a variance component?

[Elston et al.](https://pubmed.ncbi.nlm.nih.gov/10861893/) used mean-corrected response products in Haseman–Elston regression. [Yue et al., sections 2.1–2.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604792/) formulate variance estimation as regression on vectorized covariance matrices, allow subsets of moment equations and impose nonnegativity in REHE. [Rao's MINQUE](https://doi.org/10.1016/0047-259X(71)90001-7) minimizes a norm subject to unbiasedness restrictions on quadratic estimators. [Zhai et al.](https://doi.org/10.3389/fmicb.2018.00509) perform sparse variance-component selection by penalized likelihood.

Under the [conditional moment model](theory.md), the unpenalized estimating equations satisfy $\mathbb E[b\mid X]=C\theta$. A bounded additive probability model supplies one sufficient construction. An arbitrary mean pattern can also create a match signal. Nonnegativity, penalties and screening can introduce bias. A tuple coefficient alone cannot establish an interaction after conditioning on its parent fields.

## From moments to predictions

[Gao and Owen](https://arxiv.org/abs/1602.00346) compute moments and shrinkage predictions efficiently for unbalanced crossed effects. [Ghosh, Hastie and Owen](https://arxiv.org/abs/2105.13747) fit crossed logistic effects by iteratively reweighted penalized least squares. [Van de Wiel et al.](https://doi.org/10.1002/sim.6732) and [van Nee et al.](https://doi.org/10.1002/sim.9162) estimate group-specific ridge penalties using empirical Bayes moments. Those groups organize coefficients. The exclusion groups here organize observations and can cut across many cells.

For active keys, StrandBoost converts $\hat\theta_A=t_A/q_A$ into a working logit variance $\min\{9,\hat\theta_A/[p(1-p)]^2\}$ at prior probability $p$. This is a capped first-order approximation. The reciprocal scales a joint logistic ridge fit. [Pargent et al., section 2.7](https://arxiv.org/pdf/2104.00629#page=8) already cross-fit mixed-model encodings. [CatBoost](https://papers.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf#page=7) constructs categorical combinations and ordered target statistics. Sigrist's [GPBoost](https://arxiv.org/abs/2004.02653) and [latent Gaussian model boosting](https://arxiv.org/pdf/2105.08966#page=6) combine boosting and random effects, including likelihood-based estimation with a Laplace approximation for non-Gaussian responses.

## Scope of the contribution

The specific construction combines a closed-form intergroup projection, [cell-intersection counts](../../src/boostpaths/strand_paths/moments.py) that avoid storing all row pairs, and adaptive shrinkage for [categorical, discretized and recurrence tables](../../src/boostpaths/strand_paths/atlas.py). The [theory](theory.md) characterizes exactly when a partition disappears under this projection and bounds the score covariance under a constant-mean null. The implemented charge uses empirical prevalence. The field screen can use labels. The fixed-dictionary bounds do not certify the deployed selection rule.

Within BoostPaths, [257](../loom257/plan.md) explored pair support and target statistics, [259](../relay259/plan.md) selected corrections using held-out logistic gains, and [260](../crest260/plan.md) calibrated existing tree paths. Study 261 asks whether estimating shared signal **before fitting the cell logits** improves the combined predictor. These precedents support a claim about this combination and its analysis. They leave priority and predictive superiority open.
