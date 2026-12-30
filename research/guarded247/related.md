# 247. GuardBoost in relation to earlier work

The [protocol](plan.md) separates the primary test of a single Flat trajectory from the secondary study of three-way pooling. GuardBoost changes how weights are chosen after early stopping. Its strongest methodological case concerns two linked computations on the same triangle of predictors. One chooses a pool against uncertain validation labels. The other prices a change to its local explanation, allowing both the pool and the reference distribution to vary.

## The comparator matters

A convex average of binary logits is a **logarithmic opinion pool**. The resulting probabilities are proportional to weighted geometric means of the component probabilities for each outcome. [Heskes, equations (1)–(3) and §§3–4](https://papers.nips.cc/paper_files/paper/1997/file/59f51fd6937412b7e56ded1ea2470c25-Paper.pdf#page=3) gives the binary identity and studies weight selection. [Neyman and Roughgarden, Theorem 4.1](https://arxiv.org/pdf/2102.07081#page=15) already give a maximin interpretation. For fixed expert weights the appropriate pool maximizes the worst score advantage over the weighted expert scores across outcomes. GuardBoost chooses the weights themselves and compares against one designated predictor on a batch.

Let $F$ contain the three validation logit columns and $\Delta_3$ be the set of nonnegative weight triples summing to one. Write $L_y(f)$ for mean logistic loss, $f_0=Fe_0$ for the first stopped path and $\mathcal Y_k$ for the allowed relabelings. The criterion is

$$
R_k(w)=\max_{\tilde y\in\mathcal Y_k}
\big[L_{\tilde y}(Fw)-L_{\tilde y}(f_0)\big],\qquad w\in\Delta_3.
$$

Both losses use the same labels. Subtracting separately maximized losses would generally understate this worst difference. The comparator stays fixed even if another trajectory would win after relabeling.

There is close precedent for the whole contrast. [Loog, equations (10)–(12) and Lemma 1](https://arxiv.org/pdf/1503.00269#page=10) uses pessimistic improvement over a feasible supervised solution. [Kouw and Loog, §2.5, equations (5)–(6)](https://arxiv.org/pdf/1706.08082#page=8) explicitly minimize the worst empirical loss difference on a common target sample with unknown labels. [Guo and Li, equation (1) and Theorem 1](https://cdn.aaai.org/ojs/11641/11641-13-15169-1-2-20201228.pdf#page=3) maximize worst improvement over a baseline with candidate learner combinations representing possible targets. Here combinations specify the predictions, while an exchange budget specifies the possible targets.

Since $R_k(e_0)=0$, minimization guarantees a nonpositive contrast for every allowed labeling, including the observed one. This argument is established. The guarantee conditions on all three logit columns, including stopping times chosen with these very validation labels. It covers neither reselection after corruption nor external risk. [Krijthe and Loog, Theorem 1](https://proceedings.neurips.cc/paper_files/paper/2018/file/b6a1085a27ab7bff7550f8a3bd017df8-Paper.pdf#page=3) show the limits of uniform safe improvement under unrestricted unknown labels in their margin-loss setting. Here too, unrestricted binary labels would defeat any changed prediction vector by choosing the worse outcome for it separately on each changed row.

## Exchanges as a constrained label adversary

For $s=2y-1$ and $z=2\tilde y-1$, up to $k$ disjoint opposite-class exchanges amount exactly to

$$
z\in\{-1,1\}^n,\qquad \mathbf1^\top z=\mathbf1^\top s,\qquad s^\top z\ge n-4k.
$$

The relaxation to $[-1,1]^n$ fits the linear label constraints in [Balsubramani and Freund, equations (3)–(5) and Theorem 4](https://proceedings.neurips.cc/paper/2016/file/eaa52f3366768bca401dca9ea5b181dd-Paper.pdf#page=3). Their minimax game allows free predictions and controls absolute loss. [Shafieezadeh-Abadeh et al., Theorem 1 and equation (9)](https://proceedings.neurips.cc/paper_files/paper/2015/file/cc1aa436277138f61cda703991069eaf-Paper.pdf#page=4) already identify a label-dependent surcharge for Wasserstein-robust logistic regression. [Frogner et al., §§3.2–3.3, equations (4)–(5)](https://jmlr.org/papers/volume22/19-1023/19-1023.pdf#page=5) constrain both marginals in a transport ball. An exact finite analogue here fixes each row's mass at $1/n$, forbids transport between rows, charges one for changing a label, fixes the class marginal and sets radius $2k/n$.

To see why fractional changes give the same answer, put $d=Fw-f_0$. An exchange from positive row $i$ to negative row $j$ adds $(d_i-d_j)/n$ to the contrast. Write $P_r$ for the $r$-th largest $d_i$ among positives and $N_r$ for the $r$-th smallest among negatives. At any common exchanged mass in row units, fill both lists in order. The best surcharge is piecewise linear in that mass with integer knots and nonincreasing slopes. An integer optimum therefore exists, giving

$$
R_k(w)=L_y(Fw)-L_y(f_0)+\frac1n\sum_{r=1}^k (P_r-N_r)_+ .
$$

This is a coupled version of budgeted protection [Bertsimas and Sim, Proposition 1](https://web.mit.edu/dbertsim/www/papers/melvyn/The-Price-Of-Robustness-OR52.pdf#page=4). The unrestricted control takes the largest positive individual penalties $s_i d_i$ up to $2k$. Pairing makes the surcharge invariant to a constant shift of $d$. It protects against displacement of positives across rows and leaves a pure intercept change unpenalized. The square-root budget is a sensitivity choice without a coverage probability.

## A two-dimensional solver

[Pasechnyuk and Stonyakin, Theorem 1 and Example 2](https://www.mathnet.ru/php/archive.phtml?jrnid=crm&option_lang=eng&paperid=718&wshow=paper) study successive one-dimensional minimizations on dividing segments of a square and the difficulty of choosing a subgradient at nonsmooth points. In [pool.py](../../src/boostpaths/guarded_paths/pool.py) the surcharge is positively homogeneous in $d$. On $w=(1-t,tu,t(1-u))$ for $t,u\in[0,1]$, one exchange witness for the direction $u$ remains optimal for every $t>0$. At zero the implementation selects that same directional witness. The radial objective is smooth even at angular ties.

For a supporting plane $A+g_1w_1+g_2w_2$ in the two free coordinates, the side where $u'(g_1-g_2)\ge u(g_1-g_2)$ has lower bound $A+\min(0,u g_1+(1-u)g_2)$. Keeping this bound for discarded sectors allows an approximate radial solve. No convexity assumption on the profiled function of $u$ is needed. The reported objective gap uses floating-point arithmetic. The iteration caps are implementation limits.

## A signed top-three set under joint variation

[Laberge et al., equation (14) and Definition 5](https://www.jmlr.org/papers/volume24/23-0149/23-0149.pdf#page=11) already optimize sign and magnitude comparisons across a Rashomon set. [Cifuentes et al., §3 and Theorem 7](https://arxiv.org/pdf/2401.12731#page=4) study ambiguity and dominance under uncertain product distributions. [Merrick and Taly, Proposition 1](https://arxiv.org/pdf/1909.08128#page=8) give linearity in a distribution over whole reference rows. With logit pooling, grouped substitution attributions are bilinear in reference masses and path weights. [Study 246](../capped246/checks.md) already varies both a calibration vector and reference weights. The new objective is the least guarded validation contrast at failure over a continuous simplex.

For fixed path weights, each signed comparison is linear in reference masses, so a violating transfer can always be chosen at a vertex. For each such [extreme design](../../src/boostpaths/capped_paths/joint.py), let $v_i$ contain field $i$'s three path contributions. For each selected $i$ with nominal sign $\sigma_i$, outsider $j$ and $\eta=\pm1$, require

$$
m^\top w>0,\qquad m=\sigma_i v_i-\eta v_j-\epsilon\mathbf1 .
$$

The two signs enforce separation by more than $\epsilon=10^{-10}$ and preservation of the selected sign, allowing permutations within the three. The safe region is an open cone intersected with the simplex. Failure is a union of closed halfspaces restricted to that simplex. [Asudeh et al., §§2.2.5 and 4.1](https://www.vldb.org/pvldb/vol12/p237-asudeh.pdf#page=4) study weight regions bounded by ranking exchanges. If all margins at the deployed center $w^*$ are positive, translating and normalizing gives planar points $p_m=(m_1-m_0,m_2-m_0)/(m^\top w^*)$. At displacement $h$ in the two free coordinates, the smallest normalized margin $\min_m(1+p_m^\top h)$ occurs at a hull vertex. This is classical halfspace duality [Muller and Preparata, pp. 220–221](https://www.ibr.cs.tu-bs.de/courses/ws2324/ag/papers/Ch4/MullerPreparata_DCEL.pdf#page=5).

[rank.py](../../src/boostpaths/guarded_paths/rank.py) computes hull orientations exactly for stored margins and minimizes along surviving equality segments numerically. Convexity permits moving a violating mixture toward an optimal safe center until equality. The bound accounts for the center's solve gap. A raw boundary value can be negative. Excess cost requires subtracting $\min_{w\in\Delta_3}R_k(w)$. The [two thresholds](checks.md) distinguish retaining the guarantee $R_k\le0$ from tolerating one unit of total validation loss above the optimum. The optional moment freezes reference scores at deployment. It does not fix the mean reference logit of each alternative mixture.

The [audit](audit.py) distinguishes fixed-model reference sensitivity on 32 queries from the joint diagnostic on eight Flat queries. For a paper, the clearest contribution to test is the combination of the coupled exchange solver and this inverse consensus calculation. The registered controls isolate unrestricted flips, a larger budget, vertex selection and ordinary stacking. An additional matched absolute-risk control would isolate the comparator itself. The current design cannot attribute an external gain uniquely to that choice.
