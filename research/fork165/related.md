# ForkTableBoost and the cost of sharing split rules

[Estimator](../../src/boostpaths/fork_table.py) · [Level selection and attribution](../../src/boostpaths/fork_kernel.py) · [Controlled experiment 165](plan.md) · [Factorial comparison 167](../routes167/plan.md)

The research question is whether **a second multivariate proposal at a given depth can recover useful variation between parents while keeping the union of input columns small enough for exact explanations**. Earlier work covers level sharing, mixed split families, sparsity, additive attribution and the combinatorial objective itself. The narrower empirical question concerns their combination. This targeted review cannot establish priority.

## How much symmetry remains?

[Kohavi and Li, IJCAI 1995, §§2–3, 5](https://ijcai.org/proceedings/1995/0139.pdf) define obliviousness through a common feature at a level. Their EODG induction selects a level-wide split before graph reduction and discusses oblique and multiway extensions. [Lou and Obukhov, BDT, KDD 2017, §§1–3](https://yinlou.github.io/papers/lou-kdd17.pdf) boost real-valued decision tables indexed by Boolean tests. They study backfitting earlier cuts while other cuts remain fixed. [Prokhorenkova et al., CatBoost, §4](https://arxiv.org/pdf/1706.09516) use the same split criterion at every node at a given depth. These designs give a strong baseline for sharing a single complete rule.

In ForkTableBoost a **proposal** identifies a transformation and its input columns. A separate **branch map** sends the resulting discrete codes to children. At each depth the fanout is fixed by the path, with two, four or eight branch slots per parent. A selected parent uses one of at most two proposals. A parent can also take a constant branch and split again later. Three of the six paths use pooled maps. The others allow parent-specific maps fitted by [greedy subdivision of bins](../../src/boostpaths/branch_table.py). In particular, `switch=False` shares one proposal but can give different cuts to different parents. Calling this control a replica of BDT or CatBoost would confound two restrictions. “Partially symmetric” or “semi-oblivious” here refers only to the limit on distinct active proposals per level. We found no consistent definition of these labels that fixes both proposal and map sharing.

Two related approaches clarify what is shared. [Shotton et al., Decision Jungles, NeurIPS 2013, §3](https://papers.nips.cc/paper_files/paper/2013/file/69adc1e107f7f7d035d7baf04342e1ca-Paper.pdf) jointly optimize split functions and assignments to a limited set of child nodes. Their DAG can merge paths. Fork limits the number of transformations and gives each parent its own child addresses. [Kohavi and Kunz, ICML 1997](https://ai.stanford.edu/~ronnyk/option.pdf) combine predictions from multiple tests at an option node. Here each prediction follows one route per tree. A level can have many active nodes. With local fitting it can also have more than two distinct branch maps.

## Multivariate splits and a whole-tree budget

[Yıldız and Alpaydın, ECML 2005](https://www.cmpe.boun.edu.tr/~ethem/files/papers/yildiz_ecml05.pdf) already compare univariate, linear and quadratic rules at individual nodes. [Tomita et al., SPORF, JMLR 2020](https://jmlr.org/papers/volume21/18-664/18-664.pdf) search sparse random projections. [Villamizar et al., boosted random ferns, Eqs. 1–2](https://www.idiap.ch/~mvillamizar/files/pr12.pdf) encode several pairwise comparisons as one table address. Even parity weak learners have direct precedent in [Kégl and Busa-Fekete, ICML 2009, §2.3](https://icml.cc/Conferences/2009/papers/231.pdf).

Fork samples a response-independent dictionary once per tree from up to 24 nonconstant columns. All paths allow single columns. Three paths can each add up to eight $4\times4$ grids. The full dictionary adds pairwise sums, differences, products and squared radii on quantized coordinates, and three- or four-column binary cell addresses. Those addresses retain every bit. Grouping cells by a fitted branch map can express parity and other functions. A tree trained on an expanded matrix of exactly these codes is a useful control for the contribution of the transformations alone.

[Blanquero et al., §§1–2](https://arxiv.org/pdf/2002.09191) explicitly distinguish local sparsity of individual splits from global sparsity across the tree, using grouped penalties. [Nan et al., ICML 2015](https://proceedings.mlr.press/v37/nan15.html) target average acquisition cost at prediction. Here a hard bound covers every column used anywhere in one tree, including mutually exclusive branches. Reuse is free. The default is five, the allowed maximum six. This leaves the ensemble free to use many columns. Several indicators from one original variable consume several budget units even if they form one attribution group.

## The exact part of the search

Freeze the sampled rows, current partition, dictionary of $m$ proposals and fitted maps. Write $a_{jp}=\max(0,s_{jp})$ for proposal $j$ at parent $p$. The score is $s=(Q-\alpha\,\mathrm{df})/2$. Here $Q$ is twice the optimal ridge-penalized quadratic improvement subject to zero curvature-weighted mean within the parent, and $\mathrm{df}$ is the trace of the fixed-partition smoother. See [the underlying contrast](../partition155/related.md) and [XGBoost, §2](https://arxiv.org/pdf/1603.02754) for the Newton setting. Map fitting and scoring share labels, so the trace for a fixed partition cannot calibrate the entire search.

With support $U$ already used, candidate supports $C_j$ and column limit $b$, [`select`](../../src/boostpaths/fork_kernel.py) solves

$$
\max_{\substack{|A|\le 2\\ |U\cup\bigcup_{j\in A} C_j|\le b}}
F(A)-c\,\mathbf 1\{|A|=2\},
\qquad F(A)=\sum_p\max_{j\in A}a_{jp},\qquad
c=\tfrac{\alpha}{2}\log(1+m),\quad F(\varnothing)=0.
$$

This is precisely the benefit form of **facility location** in [Lindgren, Wu and Dimakis, NeurIPS 2016, Eq. 1](https://proceedings.neurips.cc/paper_files/paper/2016/file/d43ab110ab2489d6b9b2caa394bf920f-Paper.pdf), with parents as clients. Adding $j$ contributes the positive excess over each parent's current best benefit. Hence $F$ is monotone submodular. New-column cost $|(\bigcup_{j\in A}C_j)\setminus U|$ is itself a coverage function, related to [submodular knapsack constraints](https://proceedings.neurips.cc/paper_files/paper/2013/file/a1d50185e7426cbb0acad1e6ca74b9aa-Paper.pdf). The second-slot charge can destroy monotonicity. Exact enumeration costs $O(m^2 P)$ for $P$ parents after computing scores. This guarantee stops at one fixed score matrix. Earlier levels, map construction, the subsequent full-sample refit and prediction loss remain outside it.

A useful diagnostic follows from the identity for a maximum of two scalars. With $S_i=\sum_p a_{ip}$ and $M$ the best feasible singleton score, a feasible pair strictly beats every singleton exactly when

$$
\|a_i-a_j\|_1>(M-S_i)+(M-S_j)+2c.
$$

This gives a measurable criterion for complementary gains. The best pair can omit the best singleton. For three feasible columns of benefits $(5,5),(9,0),(0,9)$ and $c=1$, greedy addition scores 13 and joint selection scores 17. Whether such differences persist out of sample requires a direct greedy control.

## Explanation and evidence boundaries

For each table the [inherited explainer](../../src/boostpaths/branch_table.py) uses the logit game $v(S)=f(x_S,r_{\bar S})$ for a fixed reference $r$. It moves whole groups together. Groups outside that table's support are null players, so deleting them preserves every other player's relative order in a uniform random permutation. Linearity then gives exact ensemble values from at most $2^5=32$ coalitions **per table and reference** by default. [Wang et al., Shallow ShapNet, Theorem 2](https://arxiv.org/pdf/2104.02297) and [Hu and Wang, Proposition 1](https://arxiv.org/pdf/2309.02417) establish closely related additive computations. See also [Laberge and Pequignot on grouped interventional TreeSHAP](https://arxiv.org/pdf/2209.15123) and [Filom et al. on marginal attribution for oblivious ensembles](https://arxiv.org/pdf/2302.08434). Exactness concerns the specified replacement game. Reference sensitivity, unrealistic hybrids, stability after refitting and human comprehension remain separate issues.

* [165](run.py) fixes the root and one remaining level with single columns and all $k$-subsets of $2k$ independent signs. One shared proposal misses at least one sign in one parent's parity, leaving that parity conditionally fair. That parent's best constant risk is $H(5/8)$, with $H$ binary entropy. The other parent cannot improve on its Bayes risk $R^*$, identical in both parents. The resulting floor $(H(5/8)+R^*)/2$ was [beaten in 128 of 128 trials at $k=2$](../../results/165/means.csv) with two slots and five columns. For $k=3,4$ the diagnostic allows seven and nine columns, beyond the estimator's limit. The floor is dictionary-specific. At $k=2$ a single four-bit proposal, if offered, could encode both parities through different parent maps. The experiment also uses smoothed leaf frequencies and only two parents.
* [167](../routes167/plan.md) directly compares one and two slots on seven previously studied tasks. With the full dictionary the [mean paired log-loss difference](../../results/167/effects.csv) is $-0.0000905$ with interval $[-0.002036,0.001855]$ and four wins. This exploratory result leaves the average benefit unresolved. Changing the dictionary also changes the charge through $m$ on penalized paths.
* A stronger experiment would cross shared versus local maps with one slot, greedy addition, exact pairs and unrestricted parent choice under the same union budget. Match candidate draws, row samples, charge and refit rules. Include at least three active parents and report the gap to greedy, frequency of binding support constraints, held-out loss, scoring time and exact attribution time on new tasks.
