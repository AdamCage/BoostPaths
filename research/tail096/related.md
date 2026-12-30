# TailBoost in relation to earlier work

This note covers the prefix experiment in 096 and the extensions in 097–099. The strongest candidate contribution is **a specific estimator that learns how far to follow each boosting path and uses agreement between those paths to regularize existing tree tables**. Several individual operations have close or exact precedents. This is a targeted comparison of primary sources, with no assertion of priority for the combined procedure.

## Aggregating paths and stopping times

Index the observed prefixes by $j=(k,t)$, with raw scores $f_j$ and summed binary logistic losses $L_V(f_j)$ on validation set $V$. Let $S$ contain the rows retained for scoring the mixture. The [implementation](../../src/boostpaths/tail.py) minimizes, over simplex weights,

$$
(1-b)\sum_j w_j L_V(f_j)
+ b\frac{|V|}{|S|} L_S\left(\sum_j w_j f_j\right)
+ \tau D_{\mathrm{KL}}(w\Vert\pi).
$$

Each of six paths gets equal prior mass, split in proportion to $1/(20+t)$ among its evaluated prefixes. By default $b=\tau=0.5$. The mixture uses up to 4,096 validation rows. The individual losses always use all validation rows.

**Very high overlap with Q-aggregation.** For $S=V$ and $b=0.5$, the first two terms are precisely the negative of [Rigollet (2012), equation 3.4](https://arxiv.org/pdf/0911.2919), up to a factor of two, for Bernoulli responses with the logit as natural parameter. The KL risk in that paper concerns predictive distributions. TailBoost also applies KL to the vector of weights. [Dai, Rigollet and Zhang (2012), equation 3.1](https://arxiv.org/pdf/1203.2507) already allow exactly this penalty and a variable mixing coefficient for squared loss. [Lecué and Rigollet (2014), equation 1.3](https://arxiv.org/pdf/1301.6080) analyze strongly convex, Lipschitz losses with a linear log-prior penalty. Thus a claim to have invented the interpolation, including its logistic form, would be untenable.

**The endpoints are familiar.** At $b=0$, $w_j\propto\pi_j\exp[-L_V(f_j)/\tau]$ is exponential weighting, as in the variational formulation of [Dai et al., section 2](https://arxiv.org/pdf/1203.2507). At $b=1$ the result is KL-regularized logit stacking. Its odds are the weighted geometric mean of the input odds, exactly the Bernoulli version of [Heskes’s logarithmic opinion pool](https://papers.neurips.cc/paper_files/paper/1997/hash/59f51fd6937412b7e56ded1ea2470c25-Abstract.html). The objective explicitly distinguishes a prior on weights from KL between the predictive distributions.

The solver uses a [generalized conditional gradient step](https://arxiv.org/abs/1211.6302) with an entropy subproblem and the [Jaakkola–Jordan logistic quadratic bound](https://www2.stat.duke.edu/~scs/Courses/Stat376/Papers/Variational/JaakkolaJordan2000.pdf). If $s$ solves the linearized loss plus KL, the gap $\tau D_{\mathrm{KL}}(w\Vert s)$ bounds optimization error for this **untrimmed empirical objective**. It says nothing directly about test loss. Validation labels influence the prefix horizon and hence prior normalization. Logistic curvature can approach zero. Row subsampling can separate the two loss terms. Folding, full-data refitting and tree smoothing further change the predictor. Transferring an oracle inequality would require addressing each of these issues.

## Averaging the iterates and storing the result

[Wei, Yang and Wainwright (2017)](https://papers.neurips.cc/paper/7187-early-stopping-for-kernel-boosting-algorithms-a-general-analysis-with-localized-complexities.pdf) study the average of successive kernel boosting iterates. [Caruana et al. (2004)](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf) use validation data to select ensembles from a large library. Both precedents narrow the claim about learning from intermediate fits.

TailBoost places a joint distribution on configurations and stopping rounds. Within each path it folds the mass after the conditional 99th percentile onto that round, then refits up to that round. For stateless increments $h_u$, intercept $a$ and folded conditional weights $p_t$, changing the order of summation gives

$$
\sum_t p_t\left(a+\sum_{u\le t}h_u(x)\right)
=a+\sum_u\Pr_p(T\ge u)h_u(x).
$$

This elementary identity permits one stored copy of each tree or correction with a nonincreasing multiplier. It is exact for a **fixed refitted path with the folded weights**, before smoothing. It need not survive a change to the state received by a recurrent increment. The concrete choice of dictionary, weighting rule and refit procedure is worth testing. The identity alone has low novelty.

## Using explanations to change the fitted trees

**Attribution itself has extensive precedent.** The logit explanation uses the [baseline Shapley game of Sundararajan and Najmi (2020)](https://proceedings.mlr.press/v119/sundararajan20b/sundararajan20b.pdf). Exact tree attribution is established by [Lundberg et al.](https://arxiv.org/abs/1802.03888), and [Hu and Wang (2023)](https://arxiv.org/abs/2309.02417) explicitly exploit decomposition into lower-order functions. For a fixed reference, linearity and the dummy property allow enumerating each summand's active players separately. Supports can overlap between terms. Repeated tests of the same player move together. Disjoint supports are unnecessary. Exactness concerns the specified reference and raw score. Neither conditional expectations under dependent covariates nor causal contributions follow.

The separate use of disjoint **rows** for construction and comparison on hybrid search rounds is local. Past updates may use the same labels, and some leaf estimates use both subsets. The stronger separation of partition construction and effect estimation in [Athey and Imbens (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4941430/) illustrates why statistical honesty cannot be inferred here.

**Attribution as a regularizer is also established.** [Erion et al. (2021)](https://www.nature.com/articles/s42256-021-00343-w) optimize attribution priors using expected gradients. [Saadallah (2025, preprint)](https://arxiv.org/abs/2507.23665) proposes SHAP entropy and stability penalties for training, including boosted trees. The narrower idea in [retention.py](../../src/boostpaths/retention.py) is to evaluate exact per-column contributions on up to 256 training rows against each path's center, center each contribution across rows and standardize by path-wide RMS. Every nondegenerate path votes equally, independently of validation mass.

For column $j$, the signal is the mean squared value across rows of the **average standardized contribution**. Cancellation across paths can reduce it, as can small individual effects. The default shrinkage uses this amplitude, with stronger attenuation for small signals. The separate disagreement-ratio penalty has default coefficient zero. Large training sets above the inner 16,384-row cutoff disable this smoothing under the current defaults. No unbiased estimate of feature reliability is implied.

**Smoothing has close mathematical precedents.** [Blais, O’Donnell and Wimmer, definition 2.13](https://www.cs.cmu.edu/~odonnell/papers/product-dists.pdf) independently keep or redraw coordinates under a product distribution. [Van der Maaten et al. (2013)](https://proceedings.mlr.press/v28/vandermaaten13.html) integrate feature corruption into training losses. [Agarwal et al. (2022)](https://proceedings.mlr.press/v162/agarwal22b.html) regularize existing trees by shrinking predictions along ancestor paths. TailBoost applies a column-specific product noise operator directly to the fitted tree tables. Each redraw uses an empirical marginal and shares one value across all cuts of that column. The transformations commute across columns. A path intercept adjustment restores the mean logit on the reference rows. Projection and product corrections are unchanged.

The **moderate, unresolved novelty risk** concerns this particular combination of cross-path signals and exact table transformation. The computed average integrates independent replacements for tree scores. Correlated fields and mutually exclusive dummy columns can produce unsupported inputs. Grouping dummy columns for final explanations does not repair this modeling assumption.

## Large-sample path

[LightGBM’s GOSS](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) keeps high-gradient rows and samples among the rest. The closer precedent is [Ibragimov and Gusev (2019), theorem 2](https://proceedings.neurips.cc/paper_files/paper/2019/file/5c8cb735a1ce65dac514233cbd5576d6-Paper.pdf). Their MVS inclusion probabilities use a capped multiple of $\sqrt{g_i^2+\lambda h_i^2}$. The [sixth path](../../src/boostpaths/tail_tree.py) above the size cutoff uses this magnitude with $\lambda=1$, mixes normalized magnitudes with 20% uniform mass and draws a fixed-size systematic sample allowing repeated rows. It reweights gradients and Hessians by inverse sampling mass for split construction and estimates leaves on all rows.

This is a sampling variant with **high prior overlap**. [Douc, Cappé and Moulines (2005)](https://arxiv.org/abs/cs/0507025) give a counterexample to universal variance improvement under systematic resampling. Correcting linear totals does not guarantee unbiased split selection or optimal variance.

## What would strengthen the contribution

The most informative controls transfer the identical prefix procedure to established libraries, compare with single stopping points and both aggregation endpoints on the same trajectories, and hold refits fixed while switching between no smoothing, uniform retention and attribution-dependent retention. Report performance, cost and stability separately. Only an independent task panel can test choices made using the development results. No result on predictive loss alone establishes comparable interpretability.
