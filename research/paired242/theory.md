# Entropy-constrained logit ensembles from finite tuples

## When individual scores miss a useful predictor

What can a collection of four-model averages tell us about the weights of a much larger ensemble?

### Abstract

We study a deterministic weighting rule for fixed logit predictions. A distribution on ordered tuples maximizes entropy under a bound on expected validation loss. Its one-position marginal gives the weights used for prediction. Repeated indices matter. For six paths, all 1,296 four-tuples reduce to 126 loss evaluations and no additional trees.

We bound the distance to the continuous maximum-entropy solution. For an active loss constraint, we derive the first-order shifts of both the inverse temperature and the marginal weights as tuple length increases. The correction separates the effect of retuning the constraint from a change along the loss surface. We also identify how much entropy is lost to dependence between positions. Over 108 development tasks, four-tuples raised the mean overlap of the three leading features from 89.03 to 90.19 percent. A control matching marginal entropy reached 90.16 percent. We found no clear gain in test log loss.

### Two positive validation cases

Paths A and B have logits 0 and 4 on the two cases. Path C has logits 4 and -0.55. A and B each incur mean log loss 0.35565. C incurs 0.51182. Averaging the logits of A and C gives a loss of only 0.14545. Set the ceiling to the exact loss of A plus 0.001, approximately 0.35665.

| Tuple length | Weight on C | Expected tuple loss | Loss after averaging |
|---|---:|---:|---:|
| 1 | 0.00640 | 0.35665 | 0.34955 |
| 2 | 0.33333 | 0.27958 | 0.15706 |
| 4 | 0.33333 | 0.21674 | 0.15706 |

For pairs, even a uniform distribution meets the budget. The weak individual path gets a third of the weight. The resulting average of the three individual losses is 0.40771, above the ceiling. The loss of the average logit is well below it. Here the two identical paths are intentionally kept distinct. Duplicating a path changes the prior.

## From ordered tuples to a single logit blend

Let $Z$ be an $n\times p$ matrix of fixed validation logits, with $p\geq2$, and let $y$ be the vector of binary labels. For a probability vector $w$ define the signed design $A_{ij}=(1-2y_i)Z_{ij}$ and the convex loss

$$
L(w)=\frac{1}{n}\sum_{i=1}^n \log(1+\exp((Aw)_i)).
$$

Fix a positive allowance $s$. Write $e_j$ for vertex $j$ and define the common ceiling

$$
c=\min_j L(e_j)+s.
$$

We take natural logarithms and write $H$ for Shannon entropy in nats. For a string of $k$ indices, let $F$ be its vector of relative frequencies. Choose a distribution $Q_k$ on these strings to maximize $H(Q)/k$ subject to $E_Q L(F)\leq c$. Denote the optimum by $h_k$ and the marginal by $w_k=E_{Q_k}F$.

### Computation

A constant string is strictly feasible. By strict concavity and symmetry there is a unique exchangeable solution. The multiplier $t_k$ of the loss constraint is zero if independent uniform draws satisfy it. Otherwise a scalar search matches the expected loss to the ceiling. For counts $m$ summing to $k$, the probability of their entire class is

$$
Q_k(F=m/k)\ \propto\ \frac{k!}{\prod_j m_j!}\exp(-kt_k L(m/k)).
$$

The derivative of the expected loss with respect to the multiplier is minus $k$ times its variance. Within a class all strings have equal probability. Scoring one representative per class requires $\binom{p+k-1}{k}$ evaluations. For six paths the counts for lengths 1, 2 and 4 are 6, 21 and 126. We process rows in blocks. Only $p$ weights enter the final logit blend.

### Two inequalities and a control

Convexity applies twice, before and after averaging over tuples.

$$
L(w_k)\leq E L(F)\leq\sum_i w_{k,i} L(e_i).
$$

Only the first two quantities are guaranteed to meet the ceiling. Replacing the tuple score by its linear interpolation from the vertices makes the exponential law factor across positions. This factorization gives exactly the singleton weights for every length. With the true score the gap from that interpolation quantifies the benefit of averaging within a tuple.

## What finite ensembles certify

Let $w_*$ maximize $H(w)$ over the simplex under $L(w)\leq c$, and put $h_*=H(w_*)$. A strictly feasible interior point exists by perturbing a best vertex. Strict concavity gives uniqueness. Mixing with that interior point excludes a zero coordinate at the optimum, since the entropy gain from a new coordinate has infinite initial slope.

### Proposition 1. Entropy and distance

For positive integers $a$ and $k$ we have

$$
h_1\leq h_k\leq h_{ak}\leq h_*,\qquad D(w_k\Vert w_*)\leq h_*-H(w_k)\leq h_*-h_k.
$$

Here $D$ denotes relative entropy. Concatenate $a$ independent optimal strings of length $k$. Their empirical frequencies average, so convexity preserves feasibility and entropy per position is unchanged. For the upper bound, subadditivity gives $h_k\leq H(w_k)$ and Jensen gives feasibility of $w_k$. For any feasible $w$, optimality of $w_*$ gives $\nabla H(w_*)^\top(w-w_*)\leq0$. Expanding entropy around $w_*$ proves the distance bound.

The singleton Gibbs law traces a continuous range of entropies up to $\log p$ as its multiplier falls to zero. Since $H(w_k)\geq h_1$, it is always possible to match the marginal entropy of a tuple rule by softening the singleton weights. It gives no general ordering of the largest marginal weight, the marginal entropies for lengths two and four, or their test losses.

### A bound from one recorded gradient

For any point $a$ with $g=\nabla L(a)$, feasibility implies $g^\top w\leq b=c-L(a)+g^\top a$. The entropy optimum in that halfspace yields the computable bound

$$
h_*\leq U=\inf_{t\geq0}\left\{tb+\log\sum_i\exp(-t g_i)\right\}.
$$

This follows by comparing $w$ with the normalized exponential weights. Pinsker's inequality bounds total variation between $w_k$ and $w_*$ by $\sqrt{(U-H(w_k))/2}$. Multiplying by the diameter of any fixed set of path explanations bounds the norm of the change in their weighted average. This follows by separating the positive and negative parts of the weight change. Shapley values have the required linearity for fixed paths and the same reference game. For probabilities, apply the sigmoid to the logit prediction and multiply its bound by one quarter, the maximum slope.

$$
\left\|\sum_i(w_{k,i}-w_{*,i})\phi_i\right\|\leq
\max_{i,j}\|\phi_i-\phi_j\|\,\sqrt{(U-H(w_k))/2}.
$$

Here $\phi_i$ is any fixed path summary. A weight-dependent refit needs its own analysis.

## Duality and a finite-length bound

The remaining results apply to any convex loss smooth on a neighborhood of the simplex. We require three continuous derivatives for the marginal expansion. All limits keep the validation data and number of paths fixed.

For $t\geq0$ let $w(t)$ be the unique optimizer in the continuous dual below. In the discrete dual, sum over all ordered strings of length $k$.

$$
\psi(t)=\max_w\{H(w)-t(L(w)-c)\},\qquad
\psi_k(t)=\frac{1}{k}\log\sum_{\rm strings}\exp[-kt(L(F)-c)].
$$

The minima are $h_*$ and $h_k$ by strict feasibility and the entropy variational formula. The same best vertex or constant string gives a lower bound $ts$ for each objective. Their common value at zero is $\log p$. Thus all minimizing multipliers are in $[0,\log(p)/s]$.

### A change of measure

Write $w=w(t)$ and define the Taylor remainder $B_L(v,w)=L(v)-L(w)-\nabla L(w)^\top(v-w)$. The stationary equations give $\log w_i$ equal to a common constant minus $t\partial_i L(w)$. Factoring the associated product law out of the sum gives the exact identity

$$
k(\psi_k(t)-\psi(t))=\log E_{w^{\otimes k}}\exp[-kt B_L(F,w)]=r_k(t).
$$

If the operator norm of the Hessian is bounded by $M$, then $0\leq B_L(F,w)\leq M\|F-w\|^2/2$. The product law has $kE\|F-w\|^2=1-\|w\|^2\leq1$. Jensen's inequality now yields $-tM/2\leq r_k(t)\leq0$.

### Corollary 2. A global bound

Comparing the minima on the compact interval gives

$$
0\leq h_*-h_k\leq\frac{M\log p}{2ks}.
$$

For logistic loss one can take $M=\|A\|_{\rm op}^2/(4n)$. This bound can be loose. The same comparison gives uniform convergence of the dual functions on the relevant interval even if the ceiling is inactive.

### When uniform weights are strictly feasible

Let $u$ be the uniform probability vector and suppose $L(u)<c$. By the same Taylor bound, independent uniform strings meet the finite constraint as soon as $M(1-1/p)/(2k)\leq c-L(u)$. For all such lengths $w_k=u$ exactly. Proposition 6 treats the boundary $L(u)=c$ and nearby ceilings separately.

## The leading entropy deficit

Assume through Theorem 5 and its dependence calculation that $L(\mathbf{1}/p)>c$. The continuous constraint is active. Its multiplier $\lambda$ is positive and unique. Indeed $w_*=w(\lambda)$ and $\nabla L(w_*)$ cannot be constant across coordinates. A constant gradient would imply minimal loss on the simplex, contradicting strict feasibility. The stationary equations therefore identify the multiplier. Uniform convergence on the compact interval implies $t_k\to\lambda$.

### Theorem 3. Entropy per position

At $w=w_*$ define $C=\mathrm{diag}(w)-ww^\top$ and $R=\nabla^2 L(w)$. Then

$$
k(h_*-h_k)\ \longrightarrow\ \frac{1}{2}\log\det(I+\lambda C^{1/2}R C^{1/2}).
$$

### Proof

Consider any sequence $t\to\lambda$ indexed by $k$. Under independent draws with law $w(t)$, the vector $\sqrt{k}(F-w(t))$ tends in distribution to a centered Gaussian $G$ with covariance $C$. This follows from the triangular-array central limit theorem applied to bounded indicators. Continuity of $w(t)$ follows from uniqueness and compactness.

Taylor expansion gives $kB_L(F,w(t))\Rightarrow G^\top R G/2$. The exponential of the negative remainder times $t$ is bounded by one. Its mean converges to the Gaussian integral. Writing $G=C^{1/2}N$ for a standard normal vector $N$ and diagonalizing the resulting quadratic form gives

$$
r_k(t)\ \longrightarrow\ -\frac{1}{2}\log\det(I+\lambda C^{1/2}R C^{1/2}).
$$

By minimality, $r_k(t_k)\leq k(h_k-h_*)\leq r_k(\lambda)$. Both ends have the same limit. This argument allows the temperature to depend on tuple length without differentiating an asymptotic expansion.

### Tilted fluctuations

The same change of measure at any such $t$ gives limiting covariance

$$
S=C^{1/2}(I+\lambda C^{1/2}R C^{1/2})^{-1}C^{1/2}=(I+\lambda C R)^{-1}C.
$$

Indeed the limiting Gaussian density is multiplied by the quadratic exponential and normalized on the simplex tangent space. The density ratios to the product laws are uniformly bounded by the previous page's estimate. Under the product laws the scaled centered frequencies have bounded fourth moments by independence. Thus second moments converge, and absolute third moments remain bounded under the tilted laws too.

## A correction for the marginal weights

Write $g=\nabla L(w_*)$ and let $T$ be the third derivative at $w_*$. For a matrix, $\mathrm{diag}$ extracts its diagonal. We use the contraction and the following two quantities

$$
(T:S)_i=\sum_{jl}T_{ijl}S_{jl}.
$$

$$
B=R-\lambda R S R,\qquad b=-\frac{\lambda}{2}\{\mathrm{diag}(B)-2Bw_*+T:S\}.
$$

### Lemma 4. Conditional expansion at a given multiplier

At any sequence $t\to\lambda$, use the ordered string law proportional to $\exp(-kt L(F))$. Its mean satisfies

$$
E_t F=w(t)+k^{-1} S b+o(k^{-1}).
$$

### Proof by conditioning on the last positions

Write $w=w(t)$ for this proof. Let $U$ be the frequencies of the last $k-1$ letters. Exchangeability gives $E_t(U-w)=E_t(F-w)=\Delta$. Also $\|U-F\|\leq2/k$. Consequently $E_t[(U-w)(U-w)^\top]=S/k+o(k^{-1})$ and $E_t\|U-w\|^3=O(k^{-3/2})$.

Conditional on $U=u$, the first letter has probabilities proportional to $\exp[-kt L(u+(e_i-u)/k)]$. Subtract the common term in the exponent and expand about $u$. Put $P(u)=\mathrm{softmax}(-t\nabla L(u))$ and $d_i(u)=(e_i-u)^\top \nabla^2 L(u)(e_i-u)$. The exponent is $-t\partial_i L(u)-td_i(u)/(2k)+O(k^{-2})$ up to a common offset. The softmax Jacobian at the limiting logits is $C$. Hence

$$
E_t F=E_t P(U)-\frac{\lambda}{2k} C d(w_*)+o(k^{-1}).
$$

We have $P(w)=w$ and $P'(w)=-t C(w)\nabla^2 L(w)$, with $C(v)=\mathrm{diag}(v)-vv^\top$. At the limit point the second derivative contraction is

$$
P''(w_*):S=C\{\lambda^2[\mathrm{diag}(RSR)-2RSRw_*]-\lambda(T:S)\}.
$$

This follows by differentiating each softmax probability twice. In a logit direction $v$ the second derivative is $C[(v-\mathbf{1}w_*^\top v)^{\circ 2}]$, with coordinatewise squaring. Contracting the first derivatives of the logits gives the term in $RSR$. Their second derivatives supply the remaining term.

### A check on the derivative

The vector $b$ is also the gradient at $w_*$ of the function $-\log\det(I+\lambda C(w)R(w))/2$, where $R(w)$ is the Hessian at $w$. Indeed the differential of the log determinant is $\lambda\,\mathrm{tr}(B\,dC+S\,dR)$. In direction $v$, $dC=\mathrm{diag}(v)-vw_*^\top-w_*v^\top$. The first trace gives the diagonal and linear terms in $b$, and the second gives the third derivative contraction.

## Retuning to the validation ceiling

Taylor expansion of $E_t P(U)$ about $w(t)$ now gives

$$
[I+t C(w)\nabla^2 L(w)]\Delta=k^{-1} C b+o(k^{-1}).
$$

The remainder is integrable at that order by uniform continuity of the second derivatives and the moment bounds. The common entry of $d(w_*)$ vanishes after multiplication by $C$. Inverting the matrix gives Lemma 4, since its limiting determinant is positive.

### Theorem 5. Movement of temperature and weights

Define $A_0=g^\top Sg>0$. For the multipliers chosen by the expected loss ceiling and their associated marginals,

$$
k(t_k-\lambda)\to\eta=\frac{g^\top Sb+\mathrm{tr}(RS)/2}{A_0},\qquad
k(w_k-w_*)\to v=Sb-\eta Sg.
$$

In particular, $g^\top v=-\mathrm{tr}(RS)/2$. The component along $Sg$ adjusts the average loss. A component tangent to the loss surface may remain.

### Proof

By differentiating the stationary equations $w(t)=\mathrm{softmax}(-t\nabla L(w(t)))$ we obtain $w'(\lambda)=-Sg$. The positive definite entropy curvature in simplex coordinates ensures local differentiability. The matrix $S$ is positive definite on the tangent space and kills constants. Thus $A_0>0$.

For $t=t_k$, Taylor expansion of the constraint using Lemma 4 and the tilted second moments gives

$$
c=E_t L(F)= L(w(t))+k^{-1}[g^\top Sb+\mathrm{tr}(RS)/2]+o(k^{-1}).
$$

The constraint binds since independent uniform draws have expected loss at least the loss at uniform weights. The derivative of $L(w(t))$ at $\lambda$ is $-A_0$. This gives the first limit, and substitution into Lemma 4 gives the second.

### Implication for fixed explanations

If $\phi_i$ is the Shapley vector for path $i$ at a fixed object and reference, the difference between the two weighted explanations is

$$
\sum_i(w_{k,i}-w_{*,i})\phi_i=k^{-1}\sum_i v_i\phi_i+o(k^{-1}).
$$

With these fixed scores the same expansion holds for any linear summary. The limit concerns growing tuple length with fixed path predictions. It places no requirement on how the paths were trained.

## Dependence and numerical checks

### Where the entropy goes

Write $D_k=D(Q_k\Vert w_k^{\otimes k})=k(H(w_k)-h_k)$. Theorem 5 and the stationary equations imply $k(h_*-H(w_k))\to\lambda\,\mathrm{tr}(RS)/2$. Subtracting this from Theorem 3 yields, for eigenvalues $r_j$ of $C^{1/2} R C^{1/2}$,

$$
D_k\ \longrightarrow\ \frac{1}{2}\sum_j\left[\log(1+\lambda r_j)-\frac{\lambda r_j}{1+\lambda r_j}\right].
$$

The full string therefore retains strictly positive total correlation whenever the Hessian is nonzero on the simplex tangent space. This is compatible with a negative covariance between individual positions. By exchangeability the covariance of two distinct one-hot letters equals the difference between $k\,\mathrm{Cov}(F)$ and $C(w_k)$ divided by $k-1$. After multiplication by $k$ it tends to the negative semidefinite matrix $S-C$.

### Two checks with known continuous optimizers

For $p=2,3$ set $w_*=(2,1)/3$ or $(4,2,1)/7$, respectively. Put $c=\log(4/3)$ and $\lambda=2$. Define

$$
a_i=2\left(\sum_j w_{*,j}\log w_{*,j}-\log w_{*,i}\right)-\log 3.
$$

The four signed design rows are $a-u,a+u,a,a$, with $u=(1/2,-1)$ or $(0,1,-2)$. Every signed score at $w_*$ equals $-\log 3$. The mean gradient is $a/4$, which verifies stationarity. Both designs have positive allowance over the best vertex.

Direct summation over count vectors gives the following values. Columns report $k(h_*-h_k)$, $k(t_k-\lambda)$ and the first coordinate of $k(w_k-w_*)$. Limits use analytic derivatives.

| Paths | Length | Entropy gap | Multiplier shift | Weight shift |
|---|---:|---:|---:|---:|
| 2 | 4 | 0.121735 | 1.473272 | 0.140971 |
| 2 | 64 | 0.113676 | 1.579979 | 0.145650 |
| 2 | 512 | 0.113198 | 1.586869 | 0.146012 |
| 2 | Limit | 0.113130 | 1.587861 | 0.146065 |
| 3 | 4 | 0.241663 | 0.909060 | 0.151928 |
| 3 | 64 | 0.233529 | 0.996576 | 0.156690 |
| 3 | 512 | 0.233049 | 1.002227 | 0.157076 |
| 3 | Limit | 0.232980 | 1.003039 | 0.157132 |

In the three-path case, project the scaled weight change onto the tangent plane along $Sg$. Its inner product with $(1,-2,1)/\sqrt{6}$ is -0.065674 at length 512 and tends to -0.065714. Retuning alone cannot account for this displacement.

## At the boundary of uniform weighting

Uniform weights can satisfy the continuous constraint even when a uniform draw of tuples fails it. We quantify the transition in a shrinking neighborhood of the uniform loss. In this section evaluate $C,g,R$ at $u=\mathbf{1}/p$. Assume $L(u)>\min_i L(e_i)$, so $A_0=g^\top Cg>0$. Put $V=\mathrm{tr}(RC)/2$.

### Proposition 6. A moving ceiling

Take $c_k=L(u)+\alpha/k$ for a fixed real number $\alpha$, which is strictly feasible for sufficiently large $k$. With $b_0=\max(0,V-\alpha)/A_0$,

$$
kt_k\to b_0,\qquad k(w_k-u)\to-b_0Cg,\qquad
k^2(\log p-h_k)\to A_0 b_0^2/2.
$$

### Proof

Here only two continuous derivatives are needed. Draw $k$ letters independently from $u$ and set $D=L(F)-L(u)$. By Taylor expansion, $k E D\to V$ and $k E D^2\to A_0$, since the exact second moment of $F-u$ is $C/k$. Also $E|D|^3=O(k^{-3/2})$ by bounded derivatives and the fourth moment of the empirical frequencies.

Uniformly for $b$ in any fixed compact interval of nonnegative values, expand the bounded exponential and then its logarithm.

$$
k^2[\psi_k(b/k)-\log p]=\alpha b+k\log E\exp(-bD)
\ \to\ (\alpha-V)b+A_0 b^2/2.
$$

Choose a positive endpoint where the limiting quadratic is strictly positive. The functions on the left vanish at zero and are convex. For large $k$ all minimizers are inside this compact interval, so their locations and values converge to the minimizer and minimum of the quadratic. This gives the multiplier and the entropy deficit. At $\alpha=V$ it does not determine whether the constraint binds for finite $k$.

For the weights, expand the tilted first moment using $E[(F-u)D]=Cg/k+o(k^{-1})$. Again the remainder is uniform on the same interval.

$$
\frac{E[(F-u)\exp(-bD)]}{E\exp(-bD)}=-bCg/k+o(k^{-1}).
$$

Substitution of $b=kt_k$ completes the proof.

### A one-row check

With signed logits -2 and 2, $V=1/2$ and $A_0=1$. At $\alpha=1/4$ the continuous solution is uniform, yet the finite rule favors the first path. Summing the binomial probabilities at length 1,024 gives scaled multiplier 0.249726, first weight shift 0.124833 and entropy deficit 0.031182. Their limits are 0.25, 0.125 and 0.03125. The decay of the deficit here is quadratic in inverse length, versus the linear term in Theorem 3 for a fixed active ceiling.

## A controlled comparison in binary boosting

### Two sets of six trajectories

We use six boosting paths with at most 768 updates each. They share an internal split and a binning grid but differ in their search rules. One grows separate dictionaries on either side of an axis split. Another integrates many orderings of six selected tests. A further path begins with smooth main effects. The remaining paths vary the construction of routing tables. A second set, Hinge, replaces one path with a wider search allowing different cutpoints in the two branches. Both sets were developed in earlier studies.

The selected inner round for each path is a posterior median over its observed validation curve. At each step we store either the validation increments or compact leaf addresses and scores. We then reconstruct the selected inner logits. Each trajectory is fitted to the entire training set for the chosen number of rounds. Its weight is determined from the inner logits. A final weight-dependent adjustment shrinks weak feature contributions. The adjustment is repeated for every method. Tuple scores are computed before this adjustment and on different fits.

### Seven rules for each set

| Name | Rule applied to the six trajectories |
|---|---|
| Single | Best individual loss plus the allowance, tuple length 1 |
| Pair | Same ceiling, tuple length 2 |
| Four | Same ceiling, tuple length 4. Primary candidate |
| Tight | Best four-tuple loss plus the allowance, length 4 |
| Matched | Individual scores with marginal entropy matched to Four |
| Stack | Joint logit loss with a penalty toward smoothed Single weights |
| Uniform | Equal weights |

The allowance is $s=\max(0.0005,1.5/n)$ for $n$ inner validation rows. Stack minimizes the summed log loss plus four times relative entropy to a prior with 95 percent Single and 5 percent Uniform. Matched controls for the entropy of the six weights. It need not match individual weights or effective ensemble size. Single and Hinge Single reproduce both controls from Study 241.

### Evaluation protocol

We average two runs per task on a shared test set and give equal weight to all 108 tasks. The seed changes along with the inner split for 34 tasks or the training subset for 74. The primary metric is test log loss. The plan fixes 15 paired comparisons with two-sided t intervals and Bonferroni correction at family level 0.05. Three additional sources use ten, four and three held-out blocks. We report them separately. All 111 sources have been used in development. Library trials are archived and CPU costs are not equalized here.

## Prediction on the development panel

The first seven rows share one set of pre-projection paths. The next seven share another. Single is the axis-based control from Study 241. Lower log loss is better. The first three metrics use 108 tasks. The final columns average ten folds of Jannis and three regions of the aztrees3 survey.

| Method | Loss | AUC | Brier | Jannis loss | Trees loss |
|---|---:|---:|---:|---:|---:|
| Single | 0.434665 | 0.762519 | 0.143035 | 0.447936 | 0.509609 |
| Pair | 0.434736 | 0.762777 | 0.143042 | 0.448262 | 0.491061 |
| Four | 0.434813 | 0.762739 | 0.143072 | 0.448955 | 0.483908 |
| Tight | 0.434697 | 0.762764 | 0.143040 | 0.447695 | 0.495517 |
| Matched | 0.434837 | 0.762749 | 0.143082 | 0.448958 | 0.488485 |
| Stack | 0.434641 | 0.762693 | 0.143024 | 0.447705 | 0.512414 |
| Uniform | 0.435474 | 0.762447 | 0.143445 | 0.454567 | 0.421302 |
| Hinge Single | 0.435052 | 0.762532 | 0.143147 | 0.441758 | 0.511011 |
| Hinge Pair | 0.434945 | 0.762748 | 0.143098 | 0.441895 | 0.491624 |
| Hinge Four | 0.434935 | 0.762759 | 0.143098 | 0.442134 | 0.484475 |
| Hinge Tight | 0.434892 | 0.762769 | 0.143095 | 0.442087 | 0.496387 |
| Hinge Matched | 0.434973 | 0.762750 | 0.143116 | 0.442131 | 0.489571 |
| Hinge Stack | 0.435155 | 0.762598 | 0.143177 | 0.441796 | 0.512895 |
| Hinge Uniform | 0.435180 | 0.762442 | 0.143344 | 0.452497 | 0.419380 |
| CatBoost | 0.436876 | 0.762788 | 0.143441 | 0.434742 | 0.519439 |
| LightGBM | 0.439647 | 0.757648 | 0.144212 | 0.435107 | 0.498938 |
| XGBoost | 0.439830 | 0.755201 | 0.144397 | 0.435941 | 0.473592 |

### Changing the weighting rule

Four won 38 tasks and lost 54 against Single, with 16 ties. The mean difference was +0.000148 with adjusted interval [-0.000386, +0.000682]. Against Matched the mean difference was -0.000024 with interval [-0.000125, +0.000078]. Hinge Four versus Hinge Single gave -0.000118 with interval [-0.000672, +0.000437]. All 15 adjusted intervals included zero.

Four beat CatBoost, LightGBM and XGBoost on 49, 69 and 66 tasks, respectively. On the 23 tasks with at least 10,000 training rows the lowest mean loss was LightGBM's 0.282910. Four scored 0.285768. On Jannis every weighting rule trailed all three libraries in mean loss.

### Why the choice of source matters

On four held-out CanadaFiresD images, Four scored 0.284680 versus 0.284977 for Single. The largest gain among the three sources was on the tree survey, where simply using uniform weights improved more. Uniform weighting also produced the highest mean loss of the seven axis variants on the 108-task panel.

## Weight concentration and explanations

### Did the weights change?

Over 216 fits on the main panel, the mean largest weight fell from 0.427 to 0.305 from Single to Four. The effective number of paths, the reciprocal sum of squared weights, rose from 3.86 to 4.84. The mean total variation distance was 0.154 between these two rules and only 0.017 between Four and Matched. Four gave uniform weights in 79 fits. Median time to choose weights from stored validation logits was 4.1 ms for Four and 1.0 ms for Single in a concurrent run. This excludes generating the logits and adjusting the trees.

Using the recorded gradient at Stack in Proposition 1, median upper bounds on total variation distance from the continuous optimum were 0.357, 0.209 and 0.122 for lengths 1, 2 and 4. For the 124 fits where uniform weights violated the continuous ceiling the medians were 0.474, 0.309 and 0.232. The bounds can overestimate the distances.

### Stability under repeated training

We estimate grouped Shapley values by permutations on 32 test rows per task with four training references. Overlap is the mean fraction of the three leading group IDs shared by two runs on the same task. Size measures the fraction of groups covering 90 percent of the absolute contributions. Mask compares the absolute logit change from replacing the top three groups against random triples, with half credit for ties.

| Method | Size | Overlap | Mask |
|---|---:|---:|---:|
| Single | 0.5632 | 0.8903 | 0.6715 |
| Four | 0.5650 | 0.9019 | 0.6732 |
| Matched | 0.5641 | 0.9016 | 0.6729 |
| Uniform | 0.5705 | 0.9094 | 0.6727 |
| CatBoost | 0.6003 | 0.8677 | 0.6478 |
| LightGBM | 0.5658 | 0.8811 | 0.6610 |
| XGBoost | 0.5774 | 0.8769 | 0.6589 |

In a further check with exact grouped contributions, overlap was 0.8918 for Single, 0.9017 for Four and 0.9010 for Matched. Similar improvements were therefore available by softening the weights. Human comprehension was not tested.

In an exploratory correction over all 90 comparisons on this panel, the overlap difference for Four relative to CatBoost and XGBoost remained positive throughout the intervals. The intervals against LightGBM and Single included zero. Prior reuse of the tasks limits the interpretation of these comparisons.

## Scope and related work

### What is being combined?

Caruana et al. [1] select ensembles with replacement. Monteith et al. [2] average over a finite grid of model combinations. Lecué [3] uses finite averages with repetition to approximate a convex hull. Wadsworth and Niemi [4] put a Gibbs posterior on pooling weights and average those weights. Our base measure is multinomial on a fixed denominator. We average logits, which for binary forecasts amounts to logarithmic pooling [5]. We choose the multiplier by an empirical loss ceiling referenced to the best single path.

### Asymptotic context

Mattei and Garreau [6] study expected loss as the number of exchangeable ensemble members changes. Here the law itself is reoptimized as a function of length. The fixed-temperature partition function belongs to the setting of Laplace approximations for sums [7] and Gibbs measures on finite alphabets [8]. In particular the determinant correction at fixed temperature is classical. Our focus is the recalibration needed to keep the loss constraint active, its effect on the marginal weights and the separation between marginal entropy and dependence.

### Limits of the evidence

Finite tuple length is a computational choice. The number of count vectors grows rapidly with the number of paths. The validation constraints use a fixed matrix and do not account for selection of the path lengths on the same labels. Relative entropy here is a property of the weighting rule. It gives no generalization guarantee. New datasets, matched tuning costs and independent evaluation of explanation quality are needed for broader claims.

### References

[1. Caruana et al. Ensemble selection from libraries of models. Sections 2.1 to 2.3.](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf#page=2)

[2. Monteith et al. Turning Bayesian model averaging into Bayesian model combination.](https://axon.cs.byu.edu/~martinez/classes/678/Papers/BMC%20IJCNN.pdf#page=3)

[3. Lecué. Empirical risk minimization is optimal for the convex aggregation problem. Eq. 3.1.](https://arxiv.org/pdf/1312.4349#page=8)

[4. Wadsworth and Niemi. Bayesian stacking via proper scoring rule optimization. Sections 3 and 4.](https://arxiv.org/pdf/2509.04203#page=4)

[5. Neyman and Roughgarden. No-regret learning with unbounded losses. Section 1.1.](https://proceedings.neurips.cc/paper_files/paper/2023/file/44ecfb60950e868a13172b935b7964a9-Paper-Conference.pdf#page=1)

[6. Mattei and Garreau. Are ensembles getting better all the time? Section 3.](https://www.jmlr.org/papers/volume26/24-0408/24-0408.pdf)

[7. Albeverio and Liang. Asymptotic expansions for Laplace approximations of sums. Theorem 1.3.](https://arxiv.org/pdf/math/0503601#page=6)

[8. Jalowy, Kabluchko and Löwe. Residual dependence in Gibbs measures on finite sets. Lemma 1.1.](https://arxiv.org/pdf/2410.08004#page=4)
