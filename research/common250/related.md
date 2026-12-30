# Study 250. Relationship to previous work

[Manuscript](theory.md) · [Prior review](../shared249/related.md) · [Bridge to diversityForest](forest.md) · [Exact certificate](proof.py)

## What is shared

The [symmetric tree construction in CatBoost](https://arxiv.org/abs/1706.09516) motivates coupling decisions at a level. The [orthogonal stump interpretation of hierarchical shrinkage](https://proceedings.mlr.press/v162/agarwal22b.html) helps distinguish a ridge on centered split coefficients from a penalty on local shape. The current estimator fits weighted contrasts using the local curvature and can stop different parents independently. [Study 249](../249.md) already introduced the opening charge, the axis anchor, the common pair and selective adoption. The replication target is exactly its common variant.

[Hornung and Boulesteix](https://doi.org/10.5282/UBM%2FEPUB.75269) use bivariable splits within random forests. Their [diagram of seven partitions](https://www.en.ibe.med.uni-muenchen.de/mitarbeiter/mitarbeiter/hornung/vortraege/hornung_roes2021.pdf#page=4) is the relevant split vocabulary. The novelty claim cannot rest on using XOR, a corner or a pair inside a tree. We compare to their [actual probability forest](https://search.r-project.org/CRAN/refmans/diversityForest/html/interactionfor.html), compiled from [version 0.6.0](https://cran.r-project.org/src/contrib/Archive/diversityForest/). The number of trees is limited and the adapter does not invoke R preprocessing.

## Which part of the path result is specific

Using distances to transfer a score from one discrete state to another fits the framework of generalized [distance transforms](https://cs.brown.edu/people/pfelzens/papers/dt-final.pdf#page=2) after a sign change. [Haynes, Eckley and Fearnhead](https://arxiv.org/abs/1412.3617) compute optimal changepoint segmentations over continuous penalty ranges. More generally, an optimum among finitely many affine functions of price has a piecewise linear value and ordered slopes. Neither this observation nor the use of an upper hull should be claimed as a new theorem.

Our question is narrower. If four corners and XOR can serve as centers, two additional single-variable cuts are available locally and branch labels are exchangeable, how many different slopes can actually occur? Re-centering any free solution reduces the naïve upper bound. An integer obstruction improves it for one residue class. The matching construction uses realizable Newton tables and does not rely on arbitrary independent rewards for the seven masks. The proof concerns the optimal value and its edit counts at a fixed level. It excludes isolated ties between templates. Even when the value has few pieces, many equally good trees can coexist. This result was developed during the experiment, beyond the initial empirical plan. A broader priority review would still be needed before submission.

## Comparison and interpretation

[TreeSHAP](https://arxiv.org/abs/1802.03888) motivates exact tree explanations. [Covert, Lundberg and Lee](https://jmlr.org/papers/v22/20-1316.html) make explicit the choice of removal rule. The game used here substitutes whole fields from a reference observation. Both operands in a gate must be resolved from the same coalition. [Study 247](../guarded247/checks.md) specifies how changes of reference weights are assessed. The fixed-baseline constraint is model dependent. Without human evaluations, concentration and stability cannot establish equal user comprehension.

[Performance profiles](https://arxiv.org/abs/cs/0102001), [anytime benchmarking](https://dis.ijs.si/tea/Publications/Tusar17Anytime.pdf) and [the review of hyperparameter optimization by Bischl et al.](https://doi.org/10.1002/widm.1484) motivate separate reporting by search effort. The exact timing calculation comes from [study 249](../shared249/theory.md). Here it is applied to two pools, with and without the forest. The search grid is small, every trajectory is run to completion for measurement and the cap is retrospective. The sensitivity analysis has no probabilistic guarantee.
