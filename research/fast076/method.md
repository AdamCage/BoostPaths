# Two coefficients for an intermittent boosting step

*Methods note for PulseBoost, experiments 076–080. Binary logistic loss. The results here concern the proposed finite family of updates.*

## Training rule

The [path ensemble](../sparse072/plan.md) retains one conventional depth-six oblivious tree trajectory. The second trajectory proposes a depth-four tree at each iteration and occasionally searches for another function. Both paths are tuned on the same inner partition and refitted at their validation-weighted median lengths. Their final prediction is a weighted mean of logits followed by a sigmoid. Only the second trajectory changes in 076.

On a search iteration, fit the tree and up to eight challengers on the same 70% of a sample of at most 16,384 training indices. The [071 dictionary](../hybrid071/model.md) contains a ridge projection, its tanh transforms with and without the previous margin, a spectral quadratic and sign products of orders two through four. On the remaining rows write $F$ for the current logits, $u=0.07T$ for the scaled tree and $v_j=0.35H_j$ for a scaled challenger. The tree-only reference is $b=F+u$. The step searches

$$
b+d_j(s,t),\qquad d_j(s,t)=-su+tv_j,\qquad 0\le s,t\le1 .
$$

This includes replacement along the diagonal, augmentation on the edge $s=0$, attenuation of the tree alone, and partial combinations. Each proposal competes with the unmodified tree. A gain of zero retains that tree. The best two coefficients can vary independently even when the reference and the proposal are strongly correlated. The coefficients are shared by all rows.

## Empirical bound and solver

Let $A(b)=\log(1+\exp b)$, $r=y-\sigma(b)$ and $q_i=\tanh(b_i/2)/(2b_i)$ with $q_i=1/4$ at zero. Concavity of $\log\cosh(\sqrt z/2)$ for $z\ge0$ gives the [quadratic tangent bound](../step075/manuscript.md) for $A$. For $D_j=[-u,v_j]$, $a=(s,t)^\top$, $Q=D_j^\top\operatorname{diag}(q)D_j$, $g=D_j^\top r$, the decrease in summed empirical logistic loss satisfies

$$
\widehat G_j(a)\ \ge\ g^\top a-\tfrac12a^\top Qa
\ \ge\ B_j(a)=g^\top a-\tfrac12a^\top Qa-\gamma\sqrt{a^\top Qa}.
$$

With positive definite $Q$ the unconstrained maximum is at $(1-\gamma/\sqrt{g^\top Q^{-1}g})_+Q^{-1}g$ when $g\ne0$, and zero otherwise. To see this, set $w=Q^{1/2}a$. At any fixed length, Cauchy–Schwarz makes $w$ parallel to $Q^{-1/2}g$. Optimizing the remaining scalar length gives the formula. When the solution falls outside the box, concavity puts a maximizer on one of its four edges. If $Q$ is singular, moving along its null space leaves the norm unchanged and the remaining term is linear, so a boundary maximizer still exists. Edges through the origin admit the same scalar formula. For the other edges the one-sided derivative is monotone. The [solver](../../src/boostpaths/pulse_kernel.py) uses 45 bisections, allowing an interior kink at zero displacement. An accepted solution is evaluated by its actual bound, even with floating-point error in the optimizer.

The diagonal with equal scales 0.07 and probing at every step recovers the 071 decision. Restricting the rectangle to any edge or the diagonal cannot increase the maximum of this empirical criterion at a fixed state. This statement does not compare the future paths, the true risks or the two-path refits.

## Work and schedule

Probe on the first step. A positive challenger coefficient resets the interval to one. Each miss doubles it up to $G=16$. The tree RNG and proposal RNG are independent. If a trajectory of length $L$ accepts $A$ challenger updates and $P$ probes, then

$$
P\le \min\{L,\; A+(A+1)\lceil\log_2 G\rceil+\lfloor L/G\rfloor\}.
$$

Indeed each run of misses starts either at the beginning or after an acceptance. Charge at most $\lceil\log_2 G\rceil$ early misses to each such run. Every subsequent miss ends a distinct gap of length $G$. For $G=1$ the result follows from $P=L$. The bound concerns how often expensive geometry is recomputed. It provides no absolute training time guarantee. On a trajectory that accepts at every step, $P=L$.

Let $n,p$ be data dimensions, $m=\min(n,16384)$, $k\le48$ the projection dimension, $R\le288$ the number of screened subsets and $h=\min(768,\lfloor0.7m\rfloor)$. The extra work per probe includes $O(mp)$ for row copies, $O(mk^2+k^3)$ for the linear algebra, $O(hR)$ for sign screening, and $O(mK)$ for the comparison after forming the $K$ proposal vectors. Applying the selected correction to the whole training set costs up to $O(nk)$ in addition to the tree. Input, scaled input and feature bins use $O(np)$ memory. No matrix indexed by two training examples is constructed. Existing tree growth, input binning, prediction and validation costs remain.

## An independent-label version

For fixed inputs, logits, tree and proposals, suppose $Y_i$ are independent Bernoulli labels with means $p_i$. Let $G_j$ denote the gain averaged over fresh labels at these inputs. The error in the empirical gain is $d^\top(Y-p)$ for **every** $d$ in the column space of $D_j$. A scalar bound on each fixed ray would require handling a continuum of rays. All directions in this space can be controlled together.

**Proposition.** Choose $w>2$ from $w-2-2\log(w/2)=2\log(K/\alpha)$ and put $\lambda=\sqrt w$. With probability at least $1-\alpha$, for all $j$ and all $a$ simultaneously,

$$
|\widehat G_j(a)-G_j(a)|\le \tfrac{\lambda}{2}\|D_ja\|_2.
$$

In particular the rule above with $q_i=1/4$ everywhere and $\gamma=\lambda$ gives a nonnegative lower bound on the expected gain of its selected step over the tree.

**Proof.** Let $U$ be an orthonormal basis for a fixed proposal space of rank $r\le2$. By Hoeffding's lemma $Z=2U^\top(Y-p)$ satisfies $\mathbb E e^{v^\top Z}\le e^{\|v\|^2/2}$. For an independent standard normal $N$ in dimension $r$ and $0<h<1$, applying the Gaussian identity in the two orders gives

$$
\mathbb E\exp(h\|Z\|^2/2)
=\mathbb E\exp(\sqrt h\,N^\top Z)
\le (1-h)^{-r/2}\le(1-h)^{-1}.
$$

With $h=1-2/w$ the Chernoff tail is at most $(w/2)e^{1-w/2}=\alpha/K$. A union bound and Cauchy–Schwarz prove the simultaneous assertion. Finally $q_i\le1/4$, so substituting the constant curvature still majorizes the loss. This is a rank-two application of the subgaussian quadratic-form method of [Hsu, Kakade and Zhang (2012)](https://arxiv.org/abs/1110.2842). The projection inequality itself is not a novelty claim.

For sequential reuse of this assertion one would have to provide conditionally fresh labels at each decision and allocate error probabilities with total at most $\alpha$. Ordinary PulseBoost uses the training labels repeatedly, including in its initial intercept. It uses $\gamma=0.9$ and the local tangent bound. Only the empirical inequality applies to that procedure. The [separate implementation](certificate.py) and [simulation](trial.py) quantify how conservative the independent-label rule is.
