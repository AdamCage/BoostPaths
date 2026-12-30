# When an extra split suffices and when a bivariate gate helps

**Research draft** · [Interactive example](../../results/157/Branches.html) · [Code](../../src/boostpaths/duo_table.py) · [Reproduction](../duo157/reproduce.md)

## Abstract

A single bivariate gate can increase the number of fields accessible to a four-level boosted decision table. We separate this gain in capacity from the difficulty of identifying useful fields. A constructed five-sign law gives an exact population log-loss floor of 0.623067 for any sum of terms with at most four input fields per term. On 48 training replicates, tables offering one bivariate gate achieved 0.533350. Adding an ordinary fifth level gave 0.533352. Four additional independent inputs changed the comparison to 0.553944 versus 0.580296. We give a finite-sample certificate for selecting a particular pair in the first table conditional on its inclusion in the search. An independent experiment isolates the failure of uniform proposals as width increases. On seven new public classification tasks, the bivariate ensemble achieved the lowest mean loss among six tested models. The inferential and attribution requirements of that benchmark failed, and the ordering was sensitive to two wildfire tasks.

## 1. Scope and algorithm

[Gradient-boosted decision tables](https://yinlou.github.io/papers/lou-kdd17.pdf), [node-level model selection](https://www.cmpe.boun.edu.tr/~ethem/files/papers/yildiz_ecml05.pdf), [multiway tests](https://researchcommons.waikato.ac.nz/entities/publication/92a9085f-782e-419a-8947-bf94d7756943) and [interaction search](https://jmlr.org/papers/v19/16-515.html) have extensive precedents. Our question concerns a particular constraint on the total input support of a table, the search needed to exploit it and the exact attribution cost. The [literature notes](../partition155/related.md) describe additional overlaps. Priority for the combination remains open.

DuoTableBoost computes a linear combination of six boosted logit paths. Within each of three matched pairs of paths, one shares the same branch map across parents and one allows distinct maps. A level chooses one column or pair for the entire table. Let $b_j$ index one of $d_j$ empirical intervals of column $j$, starting from zero. A bivariate candidate uses the code $4\lfloor4b_j/d_j\rfloor+\lfloor4b_k/d_k\rfloor$. On the two eligible local paths, occupied codes are ordered by regularized Newton ratios within each parent. Greedy interval subdivision yields a multiway branch map. Candidate values maximize a diagonal quadratic improvement with ridge penalty subject to zero curvature-weighted mean in each parent. The [derivation](../155.md) gives the solution.

The ordinary control, duo, uses four levels with a single column per level. In grid, each eligible table can select one pair at any level. Subsequent ordinary levels use the new cells. At most five input columns occur across a table. Exact fixed-reference Shapley values require at most 32 coalitions per table even when the ensemble uses many more fields. Grouping switches raw inputs simultaneously before forming bivariate codes. The [example](../../results/157/Branches.html) uses the first non-pilot chain replicate and shows all 32 input and reference choices. We checked the resulting 1,024 attribution vectors directly against the corresponding finite games.

## 2. A sharp support restriction

Let $X_1,\ldots,X_d$ be independent uniform signs, $d\ge5$, $u_j=\prod_{i=1}^j X_i$. Define
$$
q=.5+.16u_2+.07u_3+.055u_4,\quad p=q+.19u_5,\quad Y\mid X\sim\operatorname{Bernoulli}(p).
$$
All conditional probabilities are strictly interior. Write $R_p(f)=\mathbb E[\log(1+\exp f)-pf]$ for the risk of a logit function. Let $\mathcal F_4$ consist of finite sums of arbitrary functions of at most four raw columns each.

**Proposition 1.** The minimum risk over $\mathcal F_4$ equals $\mathbb E[H(q)]$, where $H$ is binary entropy in nats. The minimizer is $\operatorname{logit}(q)$. For any finite score,
$$
R_p(f)=\mathbb E H(q)-.19\,\mathbb E[u_5 f]
      +\mathbb E D_{\rm KL}(\operatorname{Bern}(q)\parallel\operatorname{Bern}(\sigma(f))).
$$

**Proof.** Adding and subtracting $qf$ gives the identity by the definition of binary relative entropy. For each permitted summand some sign among the first five is missing. Integrating out that independent sign sets its product with $u_5$ to zero in expectation. Hence the linear term vanishes throughout the class. The logit of $q$ uses four inputs and annihilates the divergence. Strict propriety yields uniqueness almost surely. ∎

The argument extends to any perturbation orthogonal to the permitted summands, provided the reference logit is representable and the perturbed probabilities remain valid. This example certifies a floor of 0.623067 and a Bayes risk of 0.531225 by a finite sum. A generic tree with different variables at separate nodes of a level can use more fields. The proposition imposes no general limit on a boosting library.

## 3. Separating capacity from search

[Study 159](../159.md) used 8,192 training rows per replicate, 6,144 for internal fitting and 2,048 for validation. A technical trial preceded registration and is excluded from all 48 independent replicates. Each method used six paths up to 32 rounds. We evaluated every point of the discrete population using its conditional probability. The control added in [study 160](../160.md), axis5, replaces a four-way level by two binary levels on each path. The number of allocated terminal values and maximum input support now match grid. The reachable leaf counts and search opportunities can still differ.

| Chain | grid | duo | axis5 | CatBoost | LightGBM | XGBoost |
|---|---:|---:|---:|---:|---:|---:|
| Five inputs | .533350 | .625239 | .533352 | .541728 | .565551 | .537220 |
| Nine inputs | .553944 | .630338 | .580296 | .565464 | .608905 | .572656 |

The prespecified mean gap from the floor for grid at width five was −0.089717, with a paired-to-constant 95% interval [−0.089868, −0.089567]. Every replicate cleared the floor at both widths. Relative to axis5, the two differences were −0.000002 [−0.000016, +0.000012] and −0.026353 [−0.034518, −0.018188]. The latter contrasts are exploratory. On additive logits, duo slightly outperformed grid at both widths. On pure two-input XOR, axis5 also slightly outperformed grid. [All 42 cells](../../results/160/means.csv) include these negative controls.

## 4. Which part of the root search fails?

At the first eligible root all curvatures equal $h=p_0(1-p_0)$, where $p_0$ is the smoothed training frequency. Consider the grid path with at least four child slots and ridge $\lambda=4$. For each of the four sign patterns of each possible pair, require mass at least $a=.21$ and empirical positive frequency within $\epsilon=.078$ of its true conditional mean. Call this event $E$. Use $n=6144$.

**Proposition 2.** On $E$, the informative pair $(1,2)$ wins the root competition whenever offered. With $K=\binom d2$,
$$
\Pr(E^c)\le B=4K\left[e^{-2n(.25-a)^2}+2e^{-2na\epsilon^2}\right].
$$

**Proof.** Every other pair has conditional mean .5, since every nonconstant term in $p$ includes at least one sign outside that pair. Each one-variable mean is a mixture of these null pair means. On $E$ the overall positive frequency lies in $[.422,.578]$, implying $h>.24$. For a partition with occupied counts $n_c$ and empirical cell means $z_c$, write $V=\sum_c (n_c/n)(z_c-\bar z)^2$. Maximizing the centered Newton quadratic without ridge gives score $nV/(2h)$. With ridge, evaluating the unpenalized optimum multiplied by $r=(1+\lambda/(han))^{-1}$ gives score at least $rnV/(2h)$ whenever $n_c\ge an$. Indeed the penalized quadratic cost is bounded by $1/r$ times its unpenalized value. The unpenalized score is also an upper bound.

At the root, every occupied joint cell has curvature mass well above the minimum .5. An ordered interval containing two different cell frequencies has a positive-gain cut, since otherwise each nonempty prefix has the common interval mean. Empty codes do not prevent cuts after occupied cells. With four occupied cells and at least four slots, greedy subdivision continues until each remaining interval has a constant empirical mean. Coalescing equal frequencies preserves $V$.

For a null candidate $V\le\epsilon^2$, even after grouping. For the true pair, conditional means are $.5\pm.16$. The two empirical sign-product classes each have mass at least $2a$, so $V\ge2a(1-2a)(.32-2\epsilon)^2$. Multiplying this last bound by $r$ still exceeds $\epsilon^2$. The positive separation forces the choice. Finally, apply the one-sided Hoeffding bound to the four cell counts and the two-sided bound to each frequency conditional on its count. A union bound over all pairs yields $B$. ∎

The uniform sampler nominates eight distinct pairs from a random prefix of columns. On the nonconstant design, ideal uniform sampling implies inclusion probability $8/K$ by symmetry. A separate diagnostic replaces at most one slot with the maximizer of the absolute empirical mean of $(2Y-1)X_iX_j$ on $m=1536$ rows. The target mean is .32 and the other means are zero. A one-sided bound below .18 for the target and two-sided bounds above .18 in magnitude for the others give total failure probability at most
$$
B+e^{-m(.32-.18)^2/2}+2(K-1)e^{-m(.18)^2/2}.
$$
The events can share rows. For $d=128$ the resulting success bound exceeds .9900. This procedure scores all pairs at cost $O(md^2)$ and uses a $d$ by $d$ cross-moment matrix. Alternative subquadratic searches such as [xyz](https://jmlr.org/papers/v19/16-515.html) merit comparison.

[Study 162](../162.md) tested the actual candidate and branch routines on 256 new samples per width, randomly permuting the five informative positions. At widths 5, 9, 32 and 128 the uniform sampler offered the target 205, 48, 1 and 0 times. It always won when offered. The extra search recovered it in every replicate, and every sample satisfied $E$. Only the first root is covered. The auxiliary search was absent from the external benchmark.

## 5. External validity

[Study 161](../161.md) fixed grid in advance on seven additional public sources with 1,314,401 rows. The mean log loss of 0.223354 compared with 0.236437 for CatBoost, 0.228505 for LightGBM and 0.227069 for XGBoost. None of the three adjusted intervals established a mean advantage. Excluding two wildfire registries reversed the mean differences against LightGBM and XGBoost. All nine noninferiority requirements on explanation concentration, stability and masking remained unverified. In particular, repeat agreement of the leading three fields was .839 for grid and .939 for LightGBM. Numerical exactness of an explanation does not guarantee its stability after retraining.

The strongest supported result is conditional. Access to an additional field explains nearly all the gain on the narrow construction. In the presence of distractors, a bivariate gate improves the observed result relative to the tested five-level alternative. A separate proposal experiment identifies a concrete obstacle to wider deployment. Generalization beyond this family requires different dependence structures, larger independent panels and compute-matched controls.
