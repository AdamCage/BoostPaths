# ProfileBoost and the choice of a split in a partially linear model

The closest precedents are **STIMA** for comparing splits in a joint regression, **orthogonal gradient boosting** for anticipating a coefficient refit while searching and **GPBoost** for the geometry of the Newton step. The question in study 265 is narrower. If a single coefficient on a learned table score can move during tree growth, how much does allowing that move **for every candidate threshold** change the selected tree and its predictions?

## What is already possible in a joint regression?

[Dusseldorp, Conversano and van Os, STIMA, §2, pp. 517–518](https://doi.org/10.1198/jcgs.2010.06089) compare candidate splits by the increase in explained variance in a model containing linear main effects and tree indicators. After each added indicator they refit all regression coefficients. This is a direct precedent for taking the linear part into account when ranking splits. STIMA adds one split to a regression trunk. ProfileBoost tests one threshold across eligible parents and fits a vector of jumps. It holds the root and earlier jumps fixed in the current Newton approximation.

[Seibold et al., PALM trees, §2.2, steps (a)–(b)](https://arxiv.org/pdf/1612.07498#page=5) estimate global coefficients given the tree, then grow a tree treating the global term as a fixed offset. The distinction between a fixed offset and a freely varying slope matters here. ProfileBoost fixes a vector of scores $B$ for training. Each candidate can induce a different optimum for the **same scalar slope increment**. The algorithm commits one shrunken increment per tree.

## Where the score comes from

Let $H$ be the positive diagonal working curvature and $g$ the negative gradient at the start of the tree. Write $u$ for the current unshrunk root and accepted jumps evaluated on the rows, and $e=g-Hu$. Let $X$ have one column per eligible parent, equal to the right indicator minus its curvature-weighted mean inside that parent and zero outside. Define

$$
D=X^\top H X+\lambda I,\quad c=X^\top H B,\quad z=X^\top e,\quad
a=B^\top H B+\rho,\quad b=B^\top e .
$$

The disjoint column supports make $D$ diagonal. Centering gives $X^\top H u=0$ since $u$ is constant within each parent. Eliminating the slope from the regularized quadratic gives $M=D-cc^\top/a$ and $\ell=z-cb/a$. The score before the field penalty, relative to moving the slope alone and in twice-gain units, is

$$
Q=\ell^\top M^{-1}\ell
=\ell^\top D^{-1}\ell+
\frac{(c^\top D^{-1}\ell)^2}{a-c^\top D^{-1}c}.
$$

The [kernel](../../src/boostpaths/profile_paths/kernel.py) accumulates the three scalar products on the right across parents. It also tracks a fourth for a control. For jump vector $w$ the increase in field energy is $w^\top M w$. Thus the [history penalty from study 255](../energy255/theory.md) acts in the same geometry used to score the cut. The penalty $\rho$ applies to the slope increment within this tree. Earlier trees retain their coefficients.

This is weighted partial regression with ridge rows appended to the design. [Lovell, equations (7)–(13)](https://repec.wesleyan.edu/pdf/mlovell/2005012_lovell.pdf#page=3) gives the Frisch–Waugh–Lovell identity for ordinary least squares. Residualizing only the working response misses the change in the Gram matrix. An earlier [BoostPaths implementation, study 085](../compact085/method.md), already used Schur complements to add coordinates to a ridge projection.

[Yang et al., equation (14), Algorithm 1 and Proposition 3](https://proceedings.mlr.press/v238/yang24b/yang24b.pdf#page=5) score a rule after projecting out the span of earlier rules, refit rule weights and accelerate prefix evaluation. For one column $X$, $H=I$, zero penalties and a nondegenerate projected column, $Q$ is the square of their unstabilized objective with projection space $\operatorname{span}(B)$. ProfileBoost uses a block of centered columns, positive ridges and only one adjustable direction. With positive slope ridge the residual operator in observation space is generally no longer an orthogonal projector.

## Mixed models and the location of the linear effect

With $\rho>0$, the observation-space weight after eliminating the slope is

$$
H-HBB^\top H/a=(H^{-1}+BB^\top/\rho)^{-1}.
$$

This gives an exact generalized least squares interpretation of the working quadratic for response $H^{-1}e$. [Saha, Basu and Datta, RF-GLS, equation (5)](https://arxiv.org/pdf/2007.15421#page=10) already compare splits through a global GLS fit of node means. [Sigrist, GPBoost, equations (6)–(7) and Algorithm 1](https://arxiv.org/pdf/2004.02653#page=8) gives a Newton criterion with a general precision matrix and a hybrid approach that chooses the structure before a GLS leaf update. The rank-one covariance above is a special case of that metric. Here $B$ is a predictive score and its fitted slope is used at inference. The calculation estimates no covariance parameters and integrates no latent binary-response model. [LaGaBoost, Algorithm 1](https://arxiv.org/pdf/2105.08966#page=10) takes a likelihood approach with a Laplace approximation for latent Gaussian effects.

[Shi, Li and Li, equations (3)–(5) and §4.1](https://arxiv.org/pdf/1802.05640#page=3) evaluate candidate children with their own regularized linear regressions and use histogram statistics. [OC1, equation (1)](https://arxiv.org/pdf/cs/9408103#page=2) puts a linear combination in the routing condition. In ProfileBoost the slope is shared across all rows. Routing still tests a single encoded column. This preserves the decomposition into tree and table logits and permits the [existing exact original-field Shapley calculation](../../src/boostpaths/strand_paths/model.py) by linearity.

## What the controls isolate

[Pargent et al., §2.7](https://arxiv.org/pdf/2104.00629#page=8) cross-fit mixed-model encodings and use a full training fit at prediction time. Study 265 [refits the entire dictionary](../../src/boostpaths/profile_paths/offset.py) on each group complement and centers the sum of the three [Strand blocks](../strand261/related.md) there. Training folds share data. Exclusion of each group's own labels from its score provides no independence guarantee for the subsequent adaptive search. [Young and Shah, Sandwich Boosting, Algorithm 1](https://arxiv.org/pdf/2307.11401#page=13) use group cross-fitting to estimate a partially linear coefficient with learned weights. Their inferential guarantees concern a different target.

The [experiment](run.py) separates growth from final calibration.

| Comparison | Interpretation |
|---|---|
| [Study 262, defer](../weave262/plan.md) versus after | Independently grown trees with late table calibration versus one slope update after each tree. This also changes the trajectories used for early stopping. |
| After versus residual | Replace $z$ with $\ell$ when choosing jumps. Both use diagonal $D$ and update the slope after the tree. |
| Residual versus profile | Account for the slope response to each cut. This changes the score, fitted jumps and energy charged to the field. |
| Profile versus late or bare | Reuse the profiled tree paths. Late drops the carried slope and estimates new block weights at calibration. Bare removes table readout while retaining the influence of tables on growth and stopping. |

The [calibrator](../../src/boostpaths/profile_paths/model.py) swaps stopping and calibration roles across validation groups. In the main arm it carries the mean learned slope into the tree basis and permits further block corrections. A comparison of final predictors includes these downstream changes. The recorded alternative choices at the same training state isolate immediate ranking changes. Neither comparison establishes priority, exact optimization of a whole tree, or a predictive advantage outside the evaluated tasks.
