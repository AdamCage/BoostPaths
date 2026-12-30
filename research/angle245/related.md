# AngleBoost and the cost of replacing a split

[Study 245](plan.md) asks whether the price of replacing a winning axis split should depend on how much the alternative can improve its regularized quadratic score. The angle is between **two assignments of the same observations to children**, measured with the current Hessian weights. It is invariant to swapping either pair of children. It need not track the correlation between the two raw fields.

## Split shapes, contrasts and shrinkage

[Hornung and Boulesteix, Interaction Forests, §3.2.4 and Figure 1](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=10) already consider the four corners and the diagonal partition of a two-threshold grid. [CanopyBoost, study 243](../canopy243/related.md) anchors these alternatives at the best axis and charges a constant for using a pair. The [245 kernel](../../src/boostpaths/angle_paths/kernel.py) changes both the coefficient penalty and the price of replacing that axis.

[Cattaneo, Chandak and Klusowski, Lemma 2.1](https://mdcattaneo.github.io/papers/Cattaneo-Chandak-Klusowski_2024_AOS.pdf) express a regression tree and its gains through orthonormal stumps. [Agarwal et al., §3](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=4) connect hierarchical shrinkage to ridge regression on supervised tree features. [Sigrist, equation (9)](https://arxiv.org/pdf/1808.03064#page=8) gives the Hessian-weighted least-squares interpretation of Newton boosting. Together these explain why centering each bit within its parent gives orthogonality across nested or disjoint nodes for one fixed working step. Competing splits at the same node can be highly correlated.

[Gabidolla and Carreira-Perpiñán, equation (5) and the individual-stump update](https://faculty.ucmerced.edu/mcarreira-perpinan/papers/icml25.pdf#page=5) incorporate a jump penalty during stump selection in additive forests. They use absolute differences and discuss a squared alternative. [XGBoost, equations (6)–(7)](https://arxiv.org/pdf/1603.02754#page=3) regularizes terminal scores separately. AngleBoost penalizes the root constant and each right-minus-left jump $\delta$ with precision $\lambda$.

Two earlier project calculations clarify the scaling. Write $p=H_R/H$ for the right child's Hessian share. In [177](../subtree177/related.md), the centered child vector $(-p,1-p)\delta$ under an isotropic slab of precision $\lambda$ gives jump precision $\lambda[p^2+(1-p)^2]$. In [214](../context210/pooling.md), two independent raw branch effects with precision $2\lambda$ give their difference precision $\lambda$. Centering preserves this difference. With one parent, unit likelihood power and an active common effect, the resulting jump estimate coincides with 245. The earlier studies also average over gates and structures.

## The replacement comparison

For negative gradients $g_i$ and positive Hessians $h_i$, let $z_i=g_i/\sqrt{h_i}$. For a split $S$ write $u_{Si}=\sqrt{h_i}(S_i-p_S)/\sqrt{V_S}$ with $V_S=H p_S(1-p_S)$ and $c_S=V_S/(V_S+\lambda)$. Its gain on the unhalved scale is $c_S(u_S^\top z)^2$. Replacing axis $A$ by rule $B$ gives the quadratic form with matrix $D=c_B u_Bu_B^\top-c_A u_Au_A^\top$. With $\rho=u_A^\top u_B$, its sharp upper bound per unit squared norm is

$$
\lambda_+=\frac{c_B-c_A+\sqrt{(c_B-c_A)^2+4c_Ac_B(1-\rho^2)}}{2}.
$$

This follows from trace and determinant on the two-direction span, with collinear splits handled by continuity. Equal shrinkage gives the classical projector distance times $c_A$ [Knyazev and Argentati, Theorem 2.9](https://arxiv.org/pdf/math/0508591#page=7). [Huang et al., §IV](https://arxiv.org/pdf/1507.04230#page=4) analyze competing projection energies under Gaussian noise. [Neufeld et al., Propositions 14–15](https://www.jmlr.org/papers/volume23/21-0722/21-0722.pdf) express CART selection by quadratic comparisons between candidate gains.

Under an isotropic standard Gaussian null for $z$ with **both directions fixed**, $z^\top Dz$ has law $\lambda_+ Z_1^2+\lambda_- Z_2^2$ with independent standard normals and $\lambda_-\le0$ [Imhof, equation (1.1)](https://doi.org/10.1093/biomet/48.3-4.419). Thus the probability of strictly beating the fee $\tau\lambda_+$ is at most $\Pr(\chi_1^2>\tau)$. Conditional on $x=u_A^\top z$, the rival projection is $\rho x+\sqrt{1-\rho^2}Z$ with $Z$ standard normal. For $c_A>c_B\rho^2$, maximizing the gain difference over $x$ at fixed $Z$ gives $c_A c_B(1-\rho^2)Z^2/(c_A-c_B\rho^2)$ by completing the square. This explains the separate residual control. Adding the event that the axis won a search generally changes the conditional distribution.

[Lunde, Kleppe and Skaug](https://arxiv.org/pdf/2008.05926#page=11) explicitly model optimism from maximizing over split points in boosting. Here $\tau=2\log(5(d-1))$ for $d>1$ counts shapes and second fields only. Threshold search, earlier fitted nodes and non-Gaussian logistic scores preclude a nominal error guarantee from this calculation.

The focused hypothesis concerns using this spectral bound **as the fee multiplier**. The most informative comparisons keep the jump fit and candidate grid fixed across zero, flat, angular and residual charges. Comparing to [243](../canopy243/plan.md) alone would confound the fee with the jump prior. The sources checked establish substantial overlap without settling priority for this particular rule.
