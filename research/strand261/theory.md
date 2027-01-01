# StrandBoost · evidence for shared categorical effects across groups

This note studies a **fixed dictionary** of categorical keys and the binary responses on one training sample. It gives an exact way to remove row effects from intergroup matches, characterizes the informative directions, and bounds the noise of their scores. It concerns a moment calculation. It does not assert a gain in test loss, identify a causal effect, or require the final predictor to be a linear probability model.

## 1. Removing the background from the admissible pairs

Condition throughout on the inputs, the grouping, the dictionary and any independent information used to construct them. Index rows by $i$ and groups by $g$. Write $g(i)$ for the group of row $i$, and assume $G\ge3$ nonempty groups. Give a row weight $W_i=1/n_{g(i)}$ so that every group has mass one. The arguments in Sections 1–5 also hold with any fixed positive weights summing to one in each group. Section 6 allows unequal group masses.

Only pairs in $\Omega=\{(i,j):g(i)\ne g(j)\}$ are observed. On symmetric real arrays restricted to $\Omega$ use the inner product

$$
\langle H,K\rangle=\sum_{(i,j)\in\Omega} W_iW_j H_{ij}K_{ij}.
$$

Both orientations are counted and there is no normalization. The constant array has squared norm $D=G(G-1)$. Fitting zeros on the omitted pairs would change the projection.

For $s\in\mathbb R^n$ put $(Ls)_{ij}=s_i+s_j$. Let $P$ denote orthogonal projection **onto the orthogonal complement** of the range of $L$. This removes a free additive effect for each endpoint, including a constant. For any symmetric array $M$, define

$$
m_i=\sum_{j:g(j)\ne g(i)} W_j M_{ij},
\qquad \bar m_g=\sum_{i\in g}W_i m_i.
$$

**Proposition 1.** The following formulas give $F=PM=M-Ls$.

$$
S=\frac{\sum_g\bar m_g}{2(G-1)},\qquad
\bar s_g=\frac{\bar m_g-S}{G-2},\qquad
s_i=\bar s_{g(i)}+\frac{m_i-\bar m_{g(i)}}{G-1}.                \tag{1}
$$

**Proof.** By symmetry,

$$
\langle F,Lt\rangle=2\sum_i W_i t_i
                  \sum_{j:g(j)\ne g(i)}W_jF_{ij}.
$$

Orthogonality is equivalent to zero weighted row sums. With $\bar s_g=\sum_{i\in g}W_is_i$ and $S=\sum_g\bar s_g$, the normal equations become $m_i=(G-1)s_i+S-\bar s_g$ on group $g$. Their group averages are $\bar m_g=(G-2)\bar s_g+S$. Summing these equations determines $S$. Subtracting the group equation from its row equation gives (1). Uniqueness also follows because $Ls=0$ forces $s_i=0$ on any triangle of three different groups, and each row belongs to such a triangle. $\square$

With two groups, opposite constants on the two sides are a null direction of $L$. Formula (1) requires at least three groups. With singleton groups, (1) reduces to subtracting each endpoint's off-diagonal row sum divided by $n-2$, then adding the grand off-diagonal sum divided by $(n-1)(n-2)$.

## 2. Moment equations without a matrix of row pairs

A key $K_A$ can be a single field, a tuple of fields, or a discretization such as a fitted quantile or frequency bucket. A tuple matches precisely when **all** its components match. Define

$$
M^A_{ij}=\mathbf 1\{K_A(x_i)=K_A(x_j)\},\qquad
F^A=PM^A,\qquad Y_{ij}=y_iy_j,
$$

$$
C_{AB}=\langle F^A,F^B\rangle,\qquad b_A=\langle F^A,Y\rangle.
$$

The matrix $C$ is positive semidefinite. For every vector $u$, $u^\top C u=\|\sum_Au_AF^A\|^2$. Consequently $b$ belongs to the range of $C$, including when $C$ is singular. Profiling out the additive effects in a least-squares fit to the products gives

$$
\min_s \tfrac12\left\|Y-Ls-\sum_A\theta_A M^A\right\|^2
  = \tfrac12\|PY\|^2-b^\top\theta+\tfrac12\theta^\top C\theta.    \tag{2}
$$

This identity holds for any coefficients, including nonnegative variance components. Regularization or additional constraints can be applied separately.

For a key $K$ and numbers $t_i$ let

$$
Q_K(t)=\sum_v\left(\sum_{i:K(x_i)=v} W_i t_i\right)^2
    -\sum_{g,v}\left(\sum_{i\in g:K(x_i)=v} W_i t_i\right)^2.
$$

The second term subtracts **every** pair inside a group. For key $A$, $m_i^A$ is the total mass in its cell minus that cell's mass from its own group. Write $T=\sum_i W_i y_i$ and $T_g=\sum_{i\in g}W_i y_i$. Then

$$
\begin{aligned}
C_{AB}
 &=Q_{(K_A,K_B)}(\mathbf 1)-2\sum_i W_i s_i^A m_i^B,\\
b_A
 &=Q_{K_A}(y)-2\sum_i W_i s_i^A y_i(T-T_{g(i)}).
\end{aligned}                                                    \tag{3}
$$

Indeed $P$ is self-adjoint and idempotent, $M^AM^B$ entrywise is equality of the joint key, and the two terms in $Ls^A$ contribute equally. For plain tuples the joint key reduces to the union of fields. Buckets with distinct definitions must be kept distinct even when derived from the same raw field. Calculation (3) uses grouped sums and inner products of row vectors. It never needs an $n\times n$ array.

**Two invariances.** For $y_i'=a y_i+c$,

$$
Y'_{ij}=a^2Y_{ij}+ac(y_i+y_j)+c^2,\qquad b(y')=a^2 b(y).
$$

Thus any common centering, including subtraction of the sample mean, gives precisely the same scores. Swapping the two class labels also leaves the scores unchanged. Second, splitting a row into identical copies **within its group**, dividing its weight among them, leaves $C$ and $b$ unchanged. Each sum in (1) and (3) is preserved and each copy has the original row's $s_i$. With uniform within-group weights this covers repeating the entire contents of any group any positive integer number of times. Repeating only some rows and then reweighting uniformly can change the moments. Assigning a fresh group ID to a copy also changes the measured pairs. The invariance requires the keys themselves to stay fixed, including any learned bucket boundaries.

## 3. Degeneracy, aliases and nearly redundant fields

**Proposition 2.** For an equality key and positive weights, $C_{AA}=0$ if and only if at least one of the following holds.

1. Every key value is confined to a single group.
2. There is a value $v$ such that every row outside at most one group has value $v$.

**Proof.** The first case gives $M^A=0$ on $\Omega$. In the second, set $s_i=1/2$ at value $v$ and $s_i=-1/2$ elsewhere. Two rows different from $v$ cannot be compared, so $M^A=Ls$ on $\Omega$.

Conversely, zero norm implies $M^A=Ls$ on every admissible pair. Unless the first condition holds, pick matching rows $i,j$ from distinct groups with value $v$. A row from a third group matches both or neither. Subtracting its two equations gives $s_i=s_j$, so both equal $1/2$. Every row can be compared to at least one of $i,j$, forcing $s=1/2$ on $v$ and $s=-1/2$ otherwise. Two non-$v$ rows in different groups would then have match indicator $-1$, a contradiction. $\square$

For example, if there are exactly three groups and every group is constant in the key, all its signal is removed. With three groups and varying keys within a group, nonzero signal is possible. A single level seen in only one group cannot directly supply a positive match, though the rest of the partition can still carry information.

For $n=G$ singleton groups consider the indicator $H_{ij}=d_i d_j$ of a common cell occupied by $k$ rows, $d_i\in\{0,1\}$. In (1), $m_i=(k-1)d_i$ and $S=k(k-1)/(2(n-1))$. Hence

$$
\|PH\|^2=k(k-1)-2\sum_i s_i m_i
 =\frac{k(k-1)(n-k)(n-k-1)}{(n-1)(n-2)}.
$$

A binary partition's equality matrix is $1-d_i-d_j+2d_id_j$, so its squared projected norm is four times this value. More generally, for binary responses $PY$ is half the projected equality matrix of the response itself. Proposition 2 shows that $PY=0$ precisely when one class occurs in at most one group, including an absent class. In that case **every** score $b_A$ vanishes. Zero scores for a limited dictionary need not imply $PY=0$.

**Exact aliases.** Two keys have identical projected columns exactly when $M^A-M^B$ is an additive endpoint array, equivalently $C_{AA}+C_{BB}-2C_{AB}=0$. This includes identical partitions, relabelings, and any change confined to pairs from the same group. In (2) only the sum of coefficients on duplicate columns matters. A common linear penalty on nonnegative coefficients preserves this property. A separate squared penalty on each copy can make duplication advantageous. For a common objective on the moments, one can collapse aliases before fitting. Choosing between tied keys can still affect unseen inputs and field attributions. The moment equality alone does not choose that extension.

**Approximate aliases.** Let $d$ be the mass of pairs on which the two match indicators differ, and $q_A=Q_{K_A}(\mathbf 1)$. Projecting away just the constant already yields

$$
\|F^A-F^B\|^2\le d-\frac{(q_A-q_B)^2}{D}.
$$

This follows by subtracting the mean of $M^A-M^B$ and using contraction of $P$. If $B$ refines $A$, as when a field is appended to a tuple, the bound is $(q_A-q_B)(1-(q_A-q_B)/D)$. A field determined by the previous fields changes no matches. A field that almost never splits a matched pair changes the projected direction little. In particular $|b_A-b_B|\le\|PY\|\,\|F^A-F^B\|$. These are statements about the geometry of the score, with no bound on a poorly identified coefficient by itself.

## 4. What the moments identify

Write $\mathbb E_X$ for expectation conditional on the fixed information of Section 1. Suppose the off-group second moments satisfy

$$
\mathbb E_X[y_iy_j]=a_i+a_j+\sum_A\theta_A M^A_{ij},
\qquad (i,j)\in\Omega.                                             \tag{4}
$$

The nuisance term can vary by row. Orthogonality immediately gives

$$
\mathbb E_X[b]=C\theta.                                             \tag{5}
$$

**A variance-component interpretation.** Let $U_0$ and all $U_{A,v}$ be mutually independent, centered latent effects, independent of the inputs, with variances $\tau_0^2$ and $\theta_A$ respectively. Effects for different values of a key have the same variance. Let the conditional success probability be

$$
p+U_0+\sum_A U_{A,K_A(x_i)}.
$$

Assume bounded effects keeping every probability in $[0,1]$ almost surely, and independence across groups **conditional on the latent effects**. Dependence inside groups is unrestricted subject to the given marginals. Conditional on the effects, a product on $\Omega$ has expectation equal to the product of those two probabilities. Integrating out the effects, only the constant $p^2+\tau_0^2$ and the variances of the shared cells remain. This gives (4) with $a_i=(p^2+\tau_0^2)/2$. The latent effects can be independent even when the observed fields are strongly correlated. In that case the off-diagonal entries of $C$ are essential to (5).

This calculation is exact for the bounded linear probability model. It does not identify logit-scale variances in a logistic random-effects model. A common shift of the responses is harmless, but arbitrary row-specific means need care. For example, replacing $p$ by $p+d_i$ adds $d_id_j$ as well as additive terms to the second moment. Only the additive terms are removed. A remaining pattern in $d_id_j$ can look like a shared effect.

**Identification.** Equation (5) determines the projected signal $\sum_A\theta_AF^A$ uniquely. Two coefficient vectors have the same right side if and only if their difference belongs to $\ker C$, equivalently the projected signals coincide. This follows by the Gram identity. With free nuisance effects in (4), a difference in the kernel can be absorbed in those effects. Unrestricted coefficients are unique exactly at full column rank of the projected dictionary. Under just nonnegativity, a specified $\theta\ge0$ is uniquely determined by the moment equations if and only if

$$
\ker C\ \cap\ \{u:u_A\ge0\ \text{whenever }\theta_A=0\}=\{0\}.
$$

Indeed any second solution gives a nonzero feasible direction. Conversely a sufficiently small positive step along any such direction preserves nonnegativity. This is identification from the conditional moments, not recovery of a parameter from one observed score vector. If there are $E=\sum_{g<h}n_g n_h$ unordered admissible pairs, rank is at most $E-n$ because the additive space has dimension $n$.

## 5. A sharp bound under a constant-mean null

Assume for this section that, conditional on the fixed information, the groups are independent and every row has the same unknown Bernoulli mean $p$. Set $v=p(1-p)$. Within each group the joint distribution can be arbitrary.

**Theorem 3.** In positive semidefinite order,

$$
\mathbb E_X b=0,\qquad
\operatorname{Cov}_X(b)\preceq 2v^2 C\preceq \tfrac18 C.            \tag{6}
$$

There is equality in the first covariance bound for singleton groups. The constant $1/8$ is therefore sharp, for instance at $p=1/2$ with a nonzero projected match column.

**Proof.** Fix any vector $u$, set $H=\sum_Au_AF^A$, and write $\varepsilon_i=y_i-p$. Shift invariance gives

$$
u^\top b=2\sum_{g<h} B_{gh},\qquad
B_{gh}=\sum_{i\in g,\ j\in h} W_iW_j H_{ij}\varepsilon_i\varepsilon_j .
$$

Each block has mean zero. Two distinct unordered blocks are uncorrelated, even if they share one group. In their product, a group that occurs only once contributes one independent centered factor in every summand. Within one block the weights sum to one, so weighted Cauchy–Schwarz gives

$$
\mathbb E_X B_{gh}^2
 \le \sum_{i\in g,\ j\in h}W_iW_j H_{ij}^2
        \mathbb E_X[\varepsilon_i^2\varepsilon_j^2]
 =v^2\sum_{i\in g,\ j\in h}W_iW_j H_{ij}^2 .
$$

Summing over unordered blocks and multiplying by four yields $2v^2\|H\|^2=2v^2 u^\top C u$. In a singleton block Cauchy–Schwarz is an equality. Finally $v\le1/4$. $\square$

The factor two reflects the two orientations of each pair. The variance bound does not require estimating $p$. A scale of $\sqrt{C_{AA}/8}$ is an upper bound on the conditional null standard deviation of $b_A$. It is not a quantile. The bound also applies to any fixed linear contrast of scores, using its full quadratic form in $C$.

**Simultaneous calibration.** Let $r=\operatorname{rank} C$, and let $C^+$ be the Moore–Penrose inverse. By (6),

$$
\mathbb E_X[b^\top C^+b]\le 2v^2 r.
$$

For $0<\alpha<1$, with probability at least $1-\alpha$ conditional on the fixed information,

$$
|u^\top b|\le \sqrt{\frac{r}{8\alpha}}\sqrt{u^\top C u}
\qquad\text{for all }u.                                           \tag{7}
$$

Use Markov's inequality and Cauchy–Schwarz on the range of $C$, since $b$ belongs to that range. Rank zero is immediate. More generally, for fixed $R\succeq0$ with $B=C+R$ positive definite, replace $r$ by $\operatorname{tr}(B^{-1}C)$ and $u^\top C u$ by $u^\top B u$ in (7). The proof uses $\mathbb E_X[b^\top B^{-1}b]\le\operatorname{tr}(B^{-1}C)/8$. These bounds allow choosing the contrast after observing $b$ **within a fixed dictionary**. The rank version charges an exact copy no extra dimension.

For a one-sided alternative with $m$ nonzero columns, Cantelli's inequality and a union bound give simultaneously

$$
b_A\le\sqrt{\left(m/\alpha-1\right) C_{AA}/8}
$$

with the same probability guarantee. If a nonnegative fit of (2) uses at least these linear penalties per coordinate, the origin is a minimizer on that event. This follows directly by subtracting the objective at zero and using $C\succeq0$. The sufficient penalties may be very conservative. Using a different tuning constant needs its own justification before making a probability claim.

All these noise calculations are for the **global** constant-mean null. They do not control individual false interactions in the presence of unknown main effects, nor do they apply automatically after choosing a dictionary from the same labels. In particular, centering a response by a fitted function of $x$ is different from shifting it by a constant.

## 6. Other weights and missing edges

For positive row weights $W_i$, let $a_g=\sum_{i\in g}W_i$, $T=\sum_g a_g$, and use weighted group **averages** for $\bar m_g,\bar s_g$. The same equations give

$$
\bar m_g=(T-2a_g)\bar s_g+S,\qquad S=\sum_g a_g\bar s_g,
\qquad s_i=\bar s_g+\frac{m_i-\bar m_g}{T-a_g}.                      \tag{8}
$$

If no group has half the total weight, then

$$
S=\frac{\sum_g a_g\bar m_g/(T-2a_g)}
        {1+\sum_g a_g/(T-2a_g)} .
$$

The denominator cannot vanish, since otherwise the homogeneous system would admit a nonzero solution, contradicting injectivity of $L$. If $a_{g_0}=T/2$, there is just one such group. Take $S=\bar m_{g_0}$, solve the remaining equations, and recover $\bar s_{g_0}$ from the definition of $S$. The counting identities (3), the collapse criterion and the moment identity remain valid.

More generally, on the same intergroup pairs allow fixed symmetric weights $\omega_{ij}\ge0$ in place of $W_iW_j$, omitting zero-weight edges. Define $P,C,b$ with the new inner product. The equations for $s$ become

$$
\left(\sum_j\omega_{ij}\right)s_i+\sum_j\omega_{ij}s_j
      =\sum_j\omega_{ij} M_{ij},
$$

where weights outside the observed edges are zero. The potential is unique if and only if every connected component of the positive-weight graph contains an odd cycle. Indeed a null vector must alternate signs along every edge, giving zero on a component with an odd cycle and permitting a free alternating constant otherwise. The projected residual is always unique on the observed edges. The complete intergroup support is essential for Proposition 2.

Put $\beta_{gh}=\sum_{i\in g,j\in h}\omega_{ij}$. The Cauchy–Schwarz step for block $g,h$ now introduces a factor $\beta_{gh}$. Thus the general variance bound is

$$
\operatorname{Cov}_X(b)\preceq 2v^2\left(\max_{g<h}\beta_{gh}\right) C .
$$

For product weights this factor inside the parentheses is $\max_{g<h}a_ga_h$. Rescaling all pair weights rescales the score and the Gram matrix linearly and its covariance quadratically, as required.

## 7. Scope for fitting and explanations

The projection and score calculation in [moments.py](../../src/boostpaths/strand_paths/moments.py) implement (1) and (3). Subtracting the weighted mean of the responses before forming products is permitted by shift invariance. The two orientations of the projection correction in (3) agree algebraically, so symmetrizing that correction is harmless. Identities and rank statements above are in real arithmetic. Cancellation can leave tiny nonzero numerical entries for collapsed columns.

If the resulting scores determine target-based inputs or an initial logit for a learner, exclude each held-out group from **every** label-dependent step producing its training inputs, including moment estimation, weight fitting and cell estimation. Recomputing for deployment is a separate fit. Independence assumptions refer to actual independent groups. A grouping based on identical observable profiles alone cannot establish that distinct profiles belong to distinct subjects.

For a deployed logit that adds separate functions of small field sets, Shapley values in a fixed raw-field hybrid game add by linearity. A lookup depending on $d$ original fields has dummy players outside those fields. Its exact Shapley vector therefore needs only the $2^d$ hybrids restricted to those fields, since a uniformly random ordering induces a uniform relative ordering there. A fitted discretization must have a fixed deployment map and all fields used to evaluate it must be included. A separate tree component can be explained in the same game and added. These observations concern the deployed logit. Passing the sum through a sigmoid or applying a nonlinear function jointly to several lookups generally changes the attribution calculation.
