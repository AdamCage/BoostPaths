# WeaveBoost and earlier work on shared splits and varying effects

## Which branches use the test?

[CatBoost, §4](https://proceedings.neurips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf#page=6) uses a common test at each depth. In the [WeaveBoost kernel](../../src/boostpaths/weave_paths/kernel.py) a round specifies one test. A parent unable to use it can keep its rows intact and participate in a later round. The round index can therefore differ from the depth in the stored tree.

There is a direct representational precedent. [Kohavi and Li, §§2–3](https://ijcai.org/proceedings/1995/0139.pdf#page=2) define a constant node in an oblivious decision graph whose outgoing edges all reach the same successor. They grow complete levels, prune and merge. A deferred round can likewise be represented by a constant node. Equivalently, one can expand a fitted tree into a full decision table over the scheduled tests by copying the continuation to both outcomes of each skipped test. Deferral changes which examples stay together **during training**. It does not enlarge the function class of unrestricted tables on the same tests.

[JointBoost, §II](https://people.csail.mit.edu/billf/papers/sharingPAMI07.pdf#page=4) fits a shared stump to a subset of classes and constants elsewhere. Here the groups are disjoint parents created by earlier cuts. Eligibility follows from the candidate partition and the growth rules. At zero contrast penalty the implementation also skips exactly zero local jumps. With positive penalty such parents can borrow a nonzero jump from others.

## Which coefficients vary?

[Agarwal et al., §3](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=4) relate hierarchical shrinkage of fitted trees to ridge regression on orthogonal stumps. WeaveBoost centers the right indicator separately in each eligible parent using its curvature share $q_i=H_{iR}/H_i$. Write $v_i=H_iq_i(1-q_i)$, $d_i=v_i+\lambda$, $D=\sum_i d_i$ and $z_i=G_{iR}-q_iG_i$ for negative gradient sums $G$. The unconstrained jump is $u_i=z_i/d_i$. Its projection onto equal jumps in the diagonal metric $d$ is $\mu=\sum_i z_i/D$.

Two particularly close precedents concern the penalty itself. [Lian, Eq. (2)](https://arxiv.org/pdf/1008.2271#page=4) penalizes both the norm of spline coefficients and their distance from the constant subspace. [Lou et al., SPLAM, Eq. (2)](https://arxiv.org/pdf/1407.4729#page=3) penalize a whole block and its nonlinear coordinates. Rescale jumps by $\sqrt{d_i}$ and rotate the common direction to the first axis. At zero field history the two WeaveBoost penalties have exactly this nested geometry. Applying the inner norm's proximal operator first follows [Jenatton et al., Corollary 6](https://www.jmlr.org/papers/volume12/jenatton11a/jenatton11a.pdf#page=12). With positive history $E$ the outer cost depends on the new radius $r$ through $\sqrt{E+r^2}-\sqrt E$. The old coordinates stay fixed. For any fixed radius, optimizing the direction still gives the same contrast threshold.

## What sets the threshold?

Let $R=\sum_i d_i(u_i-\mu)^2$. If the $u_i$ have common mean, zero cross-covariances and variances $v_i/d_i^2$ for a fixed design, the weighted dispersion identity in [DerSimonian and Kacker, Eqs. (4)–(5)](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=51313#page=4) gives

$$
\mathbb E R=\nu=\sum_i v_i/d_i-\frac{\sum_i v_i}{D}.
$$

The contrast threshold is $\kappa\sqrt{\nu}$. This is a working noise scale. Ridge can make the means of $u_i$ differ even for a common underlying slope. Dependent rows, stabilized curvature, fitted logits and adaptive cut selection further limit the interpretation. The identity yields no significance test for a selected split. The [fixed-candidate bounds in Eqs. (6)–(7)](theory.md) require $\kappa\ge1$. The [benchmark protocol](plan.md) uses $0.45$ on the two depth-eight paths and zero on the other four.

## Scope of the contribution

[PooledBoost 248](../pooled248/related.md) already coupled centered jumps across parents through squared deviations and optimized participation against outside options. WeaveBoost instead allows exact equality of all eligible jumps at a finite penalty. Before the field cost the score is

$$
D\mu^2+\big(\sqrt R-\kappa\sqrt\nu\big)_+^2 .
$$

Five additive histogram sums suffice to rank cuts within a field. [EnergyBoost 255](../energy255/theory.md) supplies the outer scalar optimization and [study 256](../offset256/theory.md) the positive initial field energy. The [estimator](../../src/boostpaths/weave_paths/model.py) retains the group-aware encoding, optional match tables and validation calibration of [StrandBoost 261](../strand261/plan.md).

The specific research question is whether profiling the noise-scaled contrast **during threshold selection**, alongside a history-dependent field cost and branch deferral, improves the resulting ensemble. Exact optimization concerns one round with frozen statistics. Equal jumps still allow different parent centers and different paths. They alone guarantee neither additive predictions nor stable feature rankings.
