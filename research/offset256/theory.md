# A positive initial norm for field reuse

The [zero-start rule](../energy255/theory.md) can reject many small offers from one field even when their joint gain is large. We show what changes with a positive initial norm. The main result gives the sharp range of sequential gains at fixed total unpenalized gain, over all finite lengths. A separate result concerns explanations of the deployed predictor.

## 1. One shared threshold

Freeze the gradients, curvatures, eligible parents and sampled fields at a level. For a common threshold, write $q_i$ for the right child's share of curvature in parent $i$, $z_i=G_{iR}-q_iG_i$ for its centered negative gradient sum and $d_i=\lambda+H_iq_i(1-q_i)>0$. The jump $b_i$ multiplies the centered right indicator before the learning rate. Put

$$
a^2=Q=\sum_i z_i^2/d_i,\qquad r^2=\sum_i d_i b_i^2.
$$

Let $h>0$ denote the initial root of the field energy. With $p$ original fields, study 256 takes $\tau=0.2\sqrt{2\log(\max(2,p))}$ and $h=2\tau$. Each field has its own current root $u$, initially $h$. By Cauchy–Schwarz the best jumps at fixed $r$ are $b_i=(r/a)z_i/d_i$ for $a>0$. The profiled score and update are

$$
V_u(a)=\max_{r\geq0}\{2ar-r^2-2\tau(\sqrt{u^2+r^2}-u)\},\qquad
v=\sqrt{u^2+r^2},\qquad a=r(1+\tau/v).
$$

The last equality characterizes the unique optimum, including $r=0$ at $a=0$. Only the chosen field advances from $u$ to $v$. The penalty telescopes to $2\tau(v_{\rm final}-h)$ per field.

**Sharp retention.** With $\alpha=h/(h+\tau)$,

$$
\alpha a\leq r\leq a,\qquad \alpha Q\leq V_u(a)\leq Q.
$$

The jump bound follows from $v\geq h$. The score bound follows by replacing $\sqrt{u^2+r^2}-u$ with its upper bound $r^2/(2u)$ and optimizing. Both lower factors are approached at $u=h$ as $a$ tends to zero. A winning cut therefore retains at least $\alpha$ of the largest available raw gain. This factor is also sharp across fields. Let a new field have gain $Q$ tending to zero and a competitor have gain $(\alpha+\epsilon)Q$ with arbitrarily large prior root. For $0<\epsilon<1-\alpha$ and sufficiently small $Q$, the competitor wins.

Here $\alpha=2/3$. Every positive offer earns positive score, including on an unseen field, whereas a zero start gives $(a-\tau)_+^2$. This guarantee concerns the score, with no promise of winning the level. It holds in exact arithmetic before any numerical stopping tolerance.

## 2. Sharp accumulated gain at fixed input

Freeze any finite list of offers from one field with total mass $M=\sum_j a_j^2$. Start at $h$ and let $S$ sum their sequential scores. A retrospective optimizer can choose all jumps together on the same list. Its gain is $J=V_h(\sqrt M)$ by telescoping and Cauchy–Schwarz. For $x\geq h$ define

$$
B(x)=x^2-h^2+4\tau(x-h)+2\tau^2\log(x/h),\qquad
C(x)=x^2-h^2+2\tau(x-h).
$$

**Theorem.** The function $B$ increases from zero to infinity. For $x=B^{-1}(M)$,

$$
\boxed{ C(x)\leq S\leq J. }
$$

One offer attains the upper endpoint. The lower endpoint is the infimum over list lengths and is approached by splitting $M$ into equal gains. Thus $J-C(x)$ is the sharp worst loss from sequential commitment at that mass.

**Proof.** In a step from $u$ to $v$, the input and score are

$$
m(u,v)=(v^2-u^2)(1+\tau/v)^2,\qquad
s(u,v)=v^2-u^2+2\tau u(1-u/v).
$$

Set $\theta=x/(x+\tau)$ for the desired final mass. Holding $u$ fixed, differentiate in the upper endpoint $w$ to obtain

$$
\partial_w(s-\theta m)(u,w)
=2(1-\theta)(w-x)(1+\tau u^2/w^3).
$$

For $u\leq w\leq x$ this is at least $2(1-\theta)(w-x)(1+\tau/w)$ because the first factor is nonpositive. For $w>x$ it is nonnegative. Integrate each step from $u$ to $v$ and sum over adjacent intervals. Extending the negative part to the entire interval $[h,x]$ gives

$$
S-\theta M\ \geq\int_h^x 2(1-\theta)(w-x)(1+\tau/w)\,dw
=C(x)-\theta B(x).
$$

For $k$ equal offers $a_j^2=M/k$, the final root $R$ satisfies $R^2\leq h^2+M$, and each step has $v-u\leq M/(2hk)$. The sums of $m$ and $s$ therefore approach the integrals of their upper-endpoint derivatives evaluated at $u=w$, uniformly on this compact interval. Those derivatives are $2(w+\tau)(1+\tau/w)=B'(w)$ and $2(w+\tau)=C'(w)$. Hence $B(R)\to M$, $R\to x$ and $S\to C(x)$.

### A closed bound that needs no inversion

For the realized final root $R$ the following simpler guarantee holds.

$$
0\leq J-S\leq\tau^2\left[2\log(R/h)-3+4h/R-(h/R)^2\right]
\leq\frac{\tau^2}{16h^2}S .
$$

Indeed the joint objective in the vector of magnitudes is a linear form minus its squared norm minus a convex penalty. At the sequential point, half its gradient has entries $\tau r_j(1/v_j-1/R)$ by step optimality. The tangent bound on the penalty and completion of the square bound the gap by the squared norm of this half-gradient. It is a right-endpoint sum for the decreasing integrand in

$$
\tau^2\int_{h^2}^{R^2}(1/\sqrt t-1/R)^2\,dt .
$$

This integral gives the bracket above. For $y=R/h\geq1$ the bracket vanishes at one and has derivative $2y[(y-1)/y^2]^2\leq 2y/16$. Finally $R^2-h^2\leq S$ by the formula for $s$. Thus at $h=2\tau$, sequential gain retains at least $64/65$ of the joint optimum. With $h=0$ and $\tau>0$, any mass $M>\tau^2$ can instead be divided into enough equal offers that $S=0<J$.

For $h=2\tau$ a [supplementary proof](constant.md) sharpens the universal factor from $64/65$ to approximately $0.9903472644261834$. The sharp factor is the minimum over positive masses of the envelope divided by the joint optimum.

These are guarantees for frozen quadratic problems. Changing previous decisions in training can change all later gradients, candidate sets and thresholds. The bounds say nothing about the sign of a test-loss difference.

## 3. Explanations after encoding

Fix a fitted predictor $F$ on encoded columns and a deployment map $T$. Group all columns derived from each original field into one player. Assume that block $T_i(x)$ depends only on field $x_i$ once training is complete. For any query $x$, reference $z$ and coalition $A$, write $x_Az_{-A}$ for the row taking precisely the fields in $A$ from $x$. Then

$$
T(x_Az_{-A})=T(x)_A T(z)_{-A}.
$$

Applying $F$ gives identical coalition games for the original predictor $F\circ T$ and the grouped encoded predictor. Hence every Shapley contribution and the reference prediction agree exactly, also after averaging over common references. Injectivity is unnecessary.

The [field encoder](../../src/boostpaths/offset_paths/encoding.py) uses cross-fitted statistics in training. In deployment the log-odds and log-count columns use fixed full-training tables, including the fallback for unseen keys. Both queries and references must use that deployment map to explain $F\circ T$. Mixing fold-specific training encodings into the reference set need not reproduce the same game. A multivariate column can also break the identity. For $F\circ T=x_1x_2$, a query $(1,1)$ and reference $(0,0)$ give contributions $(1/2,1/2)$, whereas assigning the product column solely to field one gives $(1,0)$.

[Numerical checks](proof.py) cover the inequalities, the limiting construction and the coalition identity.
