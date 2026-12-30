# Why a pure interaction can change a main effect

Technical note accompanying the external evaluation of SubspacePathBoost. The candidate in study 233 uses the `pure` transition from [231](../231.md). In [232](../232.md), switching off its local coefficient while retaining the four descendants (`bridge`) retained much of the mean improvement over binary splits. A difference between `pure` and `bridge` has two sources even within **one round on fixed threshold bits**. This note separates them. It introduces no new fitted model.

## Conditional identity

Fix a finite set of addresses, their negative gradients $G$, nonnegative curvatures $h$, and all threshold proposals. Use the same binary and four-child branches, stop rules, and tree prior in both models. Write $H=\operatorname{diag}(h)$. At every permitted branch each child has positive aggregate curvature. All results below are before clipping, learning-rate scaling, or ensemble corrections.

For a tree $T$ let $U(T)$ be the sum of its posterior mean increments on binary branches, extended to the full addresses. Let $V(T)$ be the corresponding sum on four-child branches under `pure`. The common intercept is excluded. On every particular tree the centered directions are orthogonal under $H$. A descendant has zero weighted mean on its support, where the ancestor is constant. Disjoint branches have disjoint support. The independent coefficient priors therefore remain independent in the quadratic update, conditional on $T$. In particular, changing the four-child law leaves $U(T)$ unchanged on the same tree.

Let $B_e$ denote the scalar integrated likelihood ratio of the pure update at a four-child branch $e$ relative to the zero update. Its closed form is given in [the local derivation](../contrast232/theory.md). Let $Q$ be the distribution over trees in `bridge` after weighting by the binary updates. Define

$$
W(T)=\prod_{e\in T,\ e\text{ four-child}}B_e,\qquad
R=\mathbb E_Q W,\qquad
P(T)=Q(T)W(T)/R.
$$

**Proposition.** The law $P$ is exactly the conditional tree law in `pure`. For the ratio of the two partition functions and the change in mean logits we have

$$
\frac{Z_{\rm pure}}{Z_{\rm bridge}}=R,\qquad
m_{\rm pure}-m_{\rm bridge}
=\underbrace{\mathbb E_P V}_{\text{new local values}}
+\underbrace{\mathbb E_Q[(W/R-1)(U-\mathbb E_Q U)]}_{\text{different weights on existing values}}.
$$

**Proof.** From conditional orthogonality the unnormalized weight of each tree acquires exactly the factors in $W(T)$. The factor for the intercept cancels. Summing gives the partition ratio. Subtract $\mathbb E_Q U$ from $\mathbb E_P(U+V)$ and center $U$ in the second term using $\mathbb E_Q(W/R-1)=0$. This also covers a graph with no available four-child transition, where $W=1$ and $V=0$. Empty cells are allowed only subject to the branch admissibility rule.

By Cauchy–Schwarz the squared $H$-seminorm of the second term is bounded by

$$
\mathbb E_Q[(W/R-1)^2] \ \mathbb E_Q \|U-\mathbb E_Q U\|_H^2 .
$$

Indeed, apply scalar Cauchy–Schwarz at each address, multiply by that address's curvature, then sum. Thus variation of the local evidence alone cannot change pre-existing mean values if every tree makes the same binary prediction. Conversely, the direct term can vanish while the second term remains nonzero.

## A two-bit counterexample

Take four equally weighted cells with $h_c=6$ and let $G=a(1,1,-1,-1)^\top$ in order $00,01,10,11$, for $a>0$. This signal is entirely a row effect. The only possible four-child transition is at the root, and there are no remaining bits after it. Its interaction score is exactly zero. The integrated factor at power $1/2$ and scalar precision $3$ is

$$
B=(1+\tfrac12\cdot 6/3)^{-1/2}=1/\sqrt 2.
$$

There is zero interaction increment on every tree, hence $\mathbb E_P V=0$. The root's four-child branch has prior probability $p/2$ with $p=0.65$. It has no binary increment either. All trees carrying a nonzero increment therefore have unchanged unnormalized weights. Only the denominator of the mean changes,

$$
Z_{\rm pure}=Z_{\rm bridge}-\tfrac p2(1-B),
\qquad
m_{\rm pure}=
\frac{Z_{\rm bridge}}{Z_{\rm bridge}-\tfrac p2(1-B)}m_{\rm bridge}.
$$

The prefactor exceeds one. A binary root splitting on the row has positive prior probability and positive score. The projection of every tree's binary mean on $G$ is nonnegative by the normal equations. The bridge mean is consequently nonzero. Column exchange symmetry and centering imply that it is a pure row effect. Both its values increase in absolute magnitude, although the added coefficient is zero.

## What this permits us to conclude

The local contrast is orthogonal to the two main effects in its own node. The change to the full predictor need not be orthogonal. Even a gain on a purely additive task is compatible with a pure interaction prior through reweighting alone. In particular, the ratio reported in 232 cannot identify a causal share due to interaction values. For multi-round training the gradients and actual threshold proposals can diverge as well. Study 233 evaluates the resulting ensemble as a whole.

[Unit checks](../../tests/test_transition_identity233.py) verify the two-bit identities and use the [independent enumerator](../../tests/test_contrast_integral232.py) to compare the decomposition and bound to the dynamic program at depth three, with full support and with an empty address. The equations are a specialization of elementary change of measure and Cauchy–Schwarz. The example concerns the specific four-child update used here.

## Computing both terms without enumerating trees

The [diagnostic implementation](../../src/boostpaths/transition_audit/__init__.py) stores the two conditional distributions on a common graph. A backward pass computes both log partition functions at every partial address. A forward pass multiplies conditional branch probabilities by the probability of reaching that address. Let the resulting marginal edge probabilities be $p_e$ and $q_e$. Each four-child branch contributes its increment times $p_e$ to the first term. Each binary branch contributes its increment times $p_e-q_e$ to the second. Linearity gives the two expectations above, with no sampling. Different branches sharing a bit or pair are added across contexts.

~~~python
import numpy as np
from boostpaths.transition_audit import audit

step = audit([3., 3., -3., -3.], [6.]*4, depth=2)
np.testing.assert_allclose(step.direct, 0., atol=1e-14)
np.testing.assert_allclose(step.bridge + step.direct + step.reweighted, step.pure)
print(step.bridge[0], step.pure[0], step.reweighted[0])
# Approximately 0.076316, 0.084919, 0.008604
~~~

`by_pair[i,j]` for $i<j$ contains the direct term for one pair. `by_bit[i]` contains the change in binary contributions for one bit. The most significant bit has index zero. These arrays describe conditional updates given sufficient statistics. To diagnose a real training step, retain its per-address gradient and curvature sums at fit time. A compiled prediction table alone does not determine the two counterfactual updates. The API does not change the fitted estimator or the feature attribution game. It was added as a mathematical diagnostic after the empirical protocol was frozen.
