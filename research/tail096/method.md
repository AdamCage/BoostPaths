# Learning a distribution over boosting paths and stopping rounds

[Estimator](../../src/boostpaths/tail.py) · [Training](../../src/boostpaths/tail_tree.py) · [Tables](../../src/boostpaths/retention.py) · [Joint fields](../../src/boostpaths/group_tail.py) · [Precedents](related.md)

## Dictionary and data flow

Split the outer training sample into construction and validation rows. For each of six configurations, train a nested sequence of up to 768 raw binary classifiers. Stop after 50 rounds without improvement of mean validation log loss. Include the observed prefix at every round, including after the best round. The configurations start from [CompactBoostSix](../../src/boostpaths/compact_six.py). Three paths use symmetric trees, three also search over sparse linear terms, activated projections and threshold products of order up to four. The [earlier derivation](../compact085/method.md) gives the search and exact baseline Shapley game. The six paths use the same seed. No path consumes a previous logit as an input to a deployed correction.

Write $j=(k,t)$ for prefix $t$ of path $k$, $T_k$ for its last observed round, $f_{ji}$ for its logit on validation row $i$, and $\ell(y,z)=\log(1+\exp z)-yz$. Each path receives prior mass $1/6$ with

$$
\rho_{kt}=\frac{(20+t)^{-1}}{6\sum_{u=1}^{T_k}(20+u)^{-1}}.
$$

Let $V$ be the validation set of size $n$, $S$ a fixed selection of $m$ validation rows, $L_j=\sum_{i\in V}\ell(y_i,f_{ji})$, and $F_i(w)=\sum_j w_j f_{ji}$. Use the full validation set up to 4096 rows, then take 4096 without replacement using seed 98041. The first loss always uses the full set. Over the probability simplex, minimize

$$
J(w)=G(w)+\tau D(w\Vert\rho),\quad
G(w)=(1-b)L^\top w+b\frac nm\sum_{i\in S}\ell(y_i,F_i(w)).
$$

Here $D$ is relative entropy. The settings $b=\tau=0.5$ use **summed** losses. The prior has full support. For finite logits and positive temperature the objective is strictly convex, with a unique minimizer in the relative interior. At $b=0$ the solution is normalized $\rho \exp(-L/\tau)$. This is our initialization. At $b=1$ the loss depends only on the logit mixture. With full validation, the interpolation is closely related to [Rigollet's equation 3.4](https://arxiv.org/pdf/0911.2919) and the penalized objective to [Q-aggregation](https://arxiv.org/pdf/1203.2507). The prior and dictionary themselves depend on the observed validation data through $T_k$.

## Proposition 1. Optimization certificate and convergence

All statements in this section concern exact arithmetic for a fixed empirical dictionary before folding or refitting. Let $g=\nabla G(w)$ and $s=\mathrm{softmax}(\log\rho-g/\tau)$. Linearizing only $G$ gives the certificate

$$
0\le J(w)-\min_v J(v)\le
\langle g,w-s\rangle+\tau[D(w\Vert\rho)-D(s\Vert\rho)]
=\tau D(w\Vert s)=d.
$$

Indeed $s$ minimizes $\langle g,v\rangle+\tau D(v\Vert\rho)$, whose excess at $w$ is exactly $\tau D(w\Vert s)$ by substitution. Convexity of $G$ bounds the true excess by this linearized excess.

Let $u_i=F_i(s)-F_i(w)$ and $q(z)=\tanh(z/2)/(2z)$ with $q(0)=1/4$. The even part of the logistic loss is $\log(2\cosh(z/2))$. As a function of $z^2$ it is concave, since its derivative $q(z)/2$ is nonincreasing in $|z|$. This follows by differentiating $\tanh(v)/v$ for $v>0$. Taking the tangent in $z^2$ and using convexity of entropy along the segment gives

$$
J((1-\gamma)w+\gamma s)-J(w)\le
-\gamma d+\tfrac12\gamma^2 Q,\qquad
Q=b\frac nm\sum_{i\in S} q(F_i(w))u_i^2 .
$$

Choose $\gamma=\min(1,d/Q)$ for $Q>0$, otherwise 1. The bound is nonpositive. Write $C=(bn/4)\max_{i\in S}(\max_j f_{ji}-\min_j f_{ji})^2$. Then $Q\le C$. Compare the chosen step with $2/(r+2)$ at iteration $r$ starting from zero. The excess $e_r$ satisfies $e_{r+1}\le r e_r/(r+2)+2C/(r+2)^2$. Thus $e_1\le C/2$, and induction gives $e_r\le 2C/(r+2)$ for $r\ge1$. The computed gap is often much tighter. The implementation stops at $10^{-8}$ or after 48 updates. Reaching the iteration limit does not certify tolerance. At very small temperatures direct floating-point division in the frozen 100 estimator can overflow. Use the evaluated setting. The field-aware estimator rejects temperatures below $10^{-10}$.

## Proposition 2. Truncation and deployment

Let $a_k=\sum_t w_{kt}$ and $p_{kt}=w_{kt}/a_k$ for paths with positive mass. With zero numerical mass take a single step and multiply the path by zero. Define $c_k$ as the first round with cumulative conditional mass at least $h=0.99$. Move all mass later than $c_k$ onto that round to obtain $\tilde p_k$. On any **fixed** dictionary the pointwise logit change is bounded by

$$
(1-h)\sum_k a_k\max_{t\ge c_k}|f_{kt}(x)-f_{k c_k}(x)|.
$$

Subtract the original and folded mixtures, then bound each tail by its mass times the maximum difference. The same bound holds for absolute log-loss change since $|\partial_z\ell|\le1$. This gives no guarantee for a subsequent change of training data.

Refit each path on the full outer training set through round $c_k$. For its fixed intercept $A_k$ and stateless increments $u_{kj}$, exchange the two sums to obtain

$$
\sum_{t\le c_k}\tilde p_{kt}\left(A_k+\sum_{j\le t}u_{kj}(x)\right)
=A_k+\sum_{j\le c_k}\left(\sum_{t\ge j}\tilde p_{kt}\right)u_{kj}(x).
$$

Scale each tree table and both coefficients of its optional correction by the corresponding survival probability. Store a single copy of each step. The estimator exposes the folded **probability masses** in `tail_weights_`, the path masses in `weights_` and caps in `rounds_`. The deployed model gives the exact fixed-refit mixture up to rounding before the next operation. If an update consumed a changing earlier score, evaluating the scaled sequence would generally invalidate the identity.

## Proposition 3. Marginal smoothing and field structure

Select up to 256 training inputs without labels using seed 97041. Compute exact logit contributions for each refitted path on this design, relative to its training center. Center each column across rows. Divide every nonconstant path's entire matrix by the square root of the average squared row norm. Let $z_{kij}$ denote these standardized values. Use equal votes among nondegenerate paths, even when their validation mass is negligible. Define

$$
S_j=\mathrm{mean}_i(\mathrm{mean}_k z_{kij})^2,\quad
B_j=\mathrm{mean}_{k,i}z_{kij}^2,\quad r_j=S_j/B_j.
$$

By Jensen's inequality $0\le S_j\le B_j$. Set $r_j=1$ for effectively zero denominators. Let $A=\sqrt{\mathrm{mean}_j S_j}$. Retain column $j$ with probability

$$
q_j=\left(1+\lambda\frac{1-r_j}{\max(0.05,r_j)}
+\mu\frac{A}{\max(\sqrt{S_j},0.05A,10^{-12})}\right)^{-1}.
$$

The selected rule has $\lambda=0$ and $\mu=0.05$ on small and medium training sets. Only the amplitude of the cross-path mean drives the fitted probabilities there. With the large-path replacement active both coefficients are zero.

For a tree function, let $P_j$ average over replacement of column $j$ by its empirical marginal on the design. This averages the joint state of all threshold bits involving that column. The tree transform before intercept centering is

$$
T_q=\prod_j [q_j I+(1-q_j)P_j].
$$

The $P_j$ commute and are idempotent by independent integration. Consequently $T_qT_p=T_{q\odot p}$. Under the **product** of empirical marginals, decompose the tree into Hoeffding components $u_S$ centered in every active variable. For $j\in S$, $P_j u_S=0$, otherwise $P_j u_S=u_S$. Thus $T_q u_S=(\prod_{j\in S}q_j)u_S$. Each component contracts, and by orthogonality the variance of the transformed tree sum cannot increase under this product law. Correlated observations need not have this property. The intercept of each path is shifted by the mean change needed to restore its original design mean. Smooth corrections stay unmodified. Therefore no corresponding contraction of the entire mixed predictor on observed rows follows.

[Experiment 104](../group104/theory.md) replaces each full field jointly and computes the energy from field-level games. This prevents creation of invalid combinations **within** a one-hot field. Dependence **between** different fields remains an issue. Both transformations leave the original tree addresses unchanged. By linearity and the dummy property, enumerating each summand's distinct changed fields suffices for exact fixed-reference grouped Shapley values. These values explain raw scores under an intervention game with a specified baseline.

## Larger samples and cost

If inner training exceeds 16,384 rows, change only the sixth pure tree path on both construction and full refit. Use depth 8, penalty 0.3 and learning rate 0.10. On $N$ rows define $M=16384$, $a=\lfloor0.7 M\rfloor$, residual $g_i=y_i-p_i$, logistic curvature $h_i=p_i(1-p_i)$ and $v_i=\sqrt{g_i^2+h_i^2}$. Sampling masses are $p_i^*=0.2/N+0.8v_i/\sum_j v_j$. With uniform $U$ on $[0,1)$, invert the cumulative distribution at $(r+U)/a$ for $0\le r<a$. The expected multiplicity of row $i$ is $ap_i^*$ by interval length. Thus for **any fixed cell** and fixed per-row values $b_i$, summing $b_i/(Np_i^*)$ over sampled occurrences in that cell has expectation $a/N$ times the full cell total. This assumes $\sum v_i\ge10^{-15}$ because the frozen code floors that denominator. The identity concerns linear totals. It does not extend to an adaptively selected split or a ratio of totals. The ordered systematic draw can repeat rows. Grow with penalty $0.3M/N$, floor curvature at $10^{-6}$ before weighting and estimate leaves on all rows with penalty $0.3M/a$.

For $P=\sum_k T_k\le 4608$ and $m\le4096$, the trace matrix takes at most 144 MiB in float64. Concatenation can transiently duplicate it. Each solver step costs $O(Pm)$ and extra working vectors cost $O(P+m)$. Aside from training, the regularization pass for a depth-$d$ tree with $g$ active fields and $R$ design rows costs $O(g(2^d+Rd))$ using bit tables. Computing agreement additionally requires exact path explanations. No sample-by-sample kernel matrix is formed. A small storage cost relative to explicit copies of all prefixes does not imply a faster model than one selected stopping time.
