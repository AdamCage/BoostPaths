# 221. Recovering a selector with no marginal label signal

We study the [silent law of study 219](../conditional219/plan.md), conditional on its chosen fields and thresholds. The first two results concern population objectives. The third gives a finite-sample guarantee for the single oriented rule in the [holdout check](../../src/boostpaths/switch_paths/screen.py).

## 1. Which two fields can be found first?

Let $X=(X_v,X_w,Z)$ have mutually independent blocks. The signs $V=V(X_v)$ and $W=W(X_w)$ are balanced, oriented threshold functions. The selector $U=U(Z)$ takes values in $\{-1,+1\}$ with $p=P(U=1)$ and $\mu=2p-1$. Write

$$
T=\frac{V+W+U(V-W)}2,\qquad
P(Y=1\mid X)=\frac{1}{1+\exp(-bT)},\qquad R=2Y-1 .
$$

Take $b>0$, absorbing a negative sign into both experts if needed. Then $E[R\mid X]=\kappa T$ with $\kappa=\tanh(b/2)$. The case $b=0$ carries no information.

**Proposition 1.** For every $0<p<1$ the two expert fields and their orientations are identified by their one-dimensional conditional means. The label is independent of the entire remaining block $Z$.

**Proof.** By independence and balance,

$$
E[R\mid X_v]=\kappa pV,\qquad
E[R\mid X_w]=\kappa(1-p)W,\qquad E[R\mid Z]=0 .
$$

The first two means change sign at their respective cuts. Their absolute magnitudes sum to $\kappa$, identifying $p$ once an order is chosen. The last identity implies independence since $R$ is binary. Thus even a search over all products formed solely from $Z$ has zero population covariance with the original response. This limitation concerns marginal screening. Interactions involving an expert can carry signal. At $p=0$ or $1$ the unused expert is unidentifiable, and near either endpoint the weaker marginal can be hard to estimate. $\square$

The information loss from discarding $Z$ is explicit. Write $H(x)=-x\log x-(1-x)\log(1-x)$. When $V=W$, $T$ is known. When $V\ne W$, the mean of $R$ given the pair is $\kappa\mu V$. Hence the optimal log loss using the pair alone exceeds the full Bayes risk by

$$
\frac12\left[H\left(\frac{1+\kappa\mu}{2}\right)
              -H\left(\frac{1+\kappa}{2}\right)\right].
$$

For the four independent threshold signs of 219, each cut quantile lies in $[1/4,3/4]$. Thus $|\mu|\le 1/16$, and with $b=1.4$ this gap is about $0.09754$ to $0.09789$ nats per observation. This calculation compares two information sets. It gives no lower bound on the advantage over an algorithm with access to all fields.

## 2. Why a product search on disagreements can work

On $D=\{V\ne W\}$ we have $T=VU$. The event has probability $1/2$ and is independent of $Z$. Consequently

$$
E[VR\mid Z,D]=\kappa U,\qquad
P(VR\ne U\mid Z,D)=\frac{1}{1+\exp b}.
$$

On agreements the response distribution given the experts is insensitive to $U$.

**Proposition 2.** On a new draw, condition on the inner training data. Suppose the estimated signs $A=A(X_v)$ and $B=B(X_w)$ use the right fields, with possibly inaccurate thresholds. Put $\rho_A=E[AV]$, $\rho_B=E[BW]$, $\widetilde D=\{A\ne B\}$ and $\delta=P(\widetilde D)>0$. Then

$$
E[AR\mid Z,\widetilde D]
=\frac{\kappa}{4\delta}\left[\rho_A-\rho_B+(\rho_A+\rho_B)U\right].
$$

If $\rho_A,\rho_B>0$ and $0<p<1$, the centered regularized score of the pseudo-response on disagreements identifies $U$ up to sign whenever the candidate set contains it. Positive alignment with the pseudo-response resolves that sign.

**Proof.** Use $A1_{\widetilde D}=(A-B)/2$. The cross moments $E[AW]$ and $E[BV]$ vanish. Taking expectations given $Z$ and dividing by $\delta$ gives the formula since $\widetilde D$ is independent of $Z$.

In any probability law where $E[L\mid Z]=c_0+c_1U$ and $c_1\ne0$, consider a sign $s=s(Z)$ with variance $v$. Let $v_0=\operatorname{Var}(U)>0$. For $\lambda\ge0$, with score zero for constants,

$$
G_\lambda(s)=\frac{\operatorname{Cov}(L,s)^2}{v+\lambda}
  \le c_1^2\frac{\min(v,v_0)^2}{v+\lambda}.
$$

Indeed $|\operatorname{Cov}(U,s)|\le E|U-EU|=v_0$ for binary signs, and exchanging $U,s$ gives the other bound. The right side strictly increases up to $v_0$ and strictly decreases thereafter. Equality at its maximum requires $s=\pm\operatorname{sign}(U-EU)=\pm U$ almost surely. Apply this to $L=AR$ under the disagreement law. The orientation follows from

$$
E[ARU\mid\widetilde D]=
\frac{\kappa}{2\delta}\{p\rho_A+(1-p)\rho_B\}>0 .
$$

The same score argument applied separately to each expert in Proposition 1 justifies its population threshold search. Centering $Y$ instead of $R$ scales squared scores by $1/4$. For a search using $N$ rows and unit curvature, the summed ridge of $4$ corresponds to $\lambda=4/N$ in mean units, up to a common score factor. $\square$

For the threshold dictionary, take independent continuous coordinates of $Z$ on their uniform quantile scales. Represent $U=\eta\prod_j (2\,1\{Z_j>q_j\}-1)$ and $s$ analogously with orientation $\tau$ and cuts $u_j$. Use zero for omitted coordinates and interior cuts for included ones. Then

$$
E[Us]=\eta\tau\prod_j(1-2|q_j-u_j|).
$$

Each factor comes from the probability of falling between the two cuts. Unit absolute agreement requires identical supports and cut quantiles. Physical thresholds are identified only up to probability-zero gaps. Exchanging $(V,W,U)$ for $(W,V,-U)$ preserves the law. This exchange also preserves the oriented validation prediction on disagreements and simply renames its two groups.

These conclusions assume a population maximum. The implemented screen uses empirical bins, subsampling, shortlists and local optimization. Even after the transformation, a balanced parity can have zero lower-order marginals. A wrong pair, excluded columns, correlated inputs or missed thresholds can defeat recovery. The result gives no guarantee that the search reaches its population target.

## 3. A conditional check for one preselected rule

Build the feature transformations, pair, thresholds and a single oriented candidate $\widehat U$ using only inner training data and independent search randomness. Positive $\widehat U$ chooses $A$. Condition on this information and all validation inputs, denoting the resulting information by $\mathcal F$. The validation labels have yet to be used. For $a\in\{-1,+1\}$ let

$$
I_a=\{i:A_i=a,\ B_i=-a\},\qquad I=I_+\cup I_-,\qquad d_i=A_i\widehat U_i.
$$

On each nonempty $I_a$, set $w_i=d_i-\bar d_a$, where $\bar d_a$ is the within-group mean. Set $w_i=0$ off $I$. Define

$$
Q=\sum_i w_i^2,\qquad S=\sum_i w_i R_i,\qquad
c_\alpha=\sqrt{2\log(1/\alpha)} .
$$

The rule passes for $Q>0$ and $S>c_\alpha\sqrt Q$, with $\alpha=0.01$. Centering removes any constant mean specific to one disagreement group. For binary signs $w_i d_i=|w_i|$ and $\sum_{i\in I_a}w_i=0$. Consequently

$$
Q=\sum_i w_i d_i=\sum_i|w_i|
 =4\sum_{a}\frac{N_{a,+}N_{a,-}}{N_{a,+}+N_{a,-}},
$$

where $N_{a,\pm}$ count the two predicted regimes in $I_a$ and empty groups are omitted. Both signs of $\widehat U$ must occur within at least one group to provide evidence.

**Proposition 3.** Suppose the validation labels are conditionally independent Bernoulli variables given $\mathcal F$. Under the null that $P(Y_i=1\mid\mathcal F)=\pi_a$ on $I_a$, for arbitrary group-specific constants $\pi_a$, the conditional probability of passing is at most $\alpha$. The agreement rows are unrestricted.

**Proof.** Under the null $E[S\mid\mathcal F]=0$ by group centering. Each $w_iR_i$ has conditional range of length at most $2|w_i|$. The log moment generating function of its centered version has value and derivative zero at the origin. Its second derivative is the variance under exponential tilting, at most $w_i^2$ since the tilted variable lies in the same interval. Integration and conditional independence bound the centered log moment generating function of $S$ by $t^2Q/2$. For $Q>0$, exponential Markov with $t=x/Q$ yields

$$
P(S-E[S\mid\mathcal F]\ge x\mid\mathcal F)\le e^{-x^2/(2Q)},\qquad x>0 .
$$

The same argument works for the lower tail. The stated threshold gives the one-sided Hoeffding bound. If $Q=0$ the rule cannot pass. $\square$

The training dictionary can be arbitrarily large because the candidate and orientation are fixed before the validation outcomes are seen. The null requires constant conditional probabilities within the two groups. Other predictors can violate this condition even in the absence of a switching mechanism. Passing therefore does not identify a causal selector.

The [model](../../src/boostpaths/switch_paths/model.py) additionally compares validation losses with six paths. Requiring this extra event can only shrink the original pass event. Choosing the orientation or the best of several tested rules using the same validation labels would require a separate argument, multiplicity control or fresh labels. The bound gives no family-wise guarantee across fits or ensembles. It does not certify the validation loss estimate after selection, the transferred bins and refitted leaf logits, or any test-set improvement. The fixed validation indices in 219 are independent of the labels. The default [stratified split](../../src/boostpaths/compact_six.py) uses labels, so the conditional independence assumption needs separate justification for that split.

## 4. Power with errors in the preliminary signs

Under the silent law and independent validation rows, let $T_i$ denote the true expert output. Put $L_*=\sum_{i\in I,\ d_i\ne T_i}|w_i|$. The exact conditional mean is

$$
M=E[S\mid\mathcal F]=\kappa\sum_i w_iT_i
 =\kappa(Q-2L_*).
$$

For $Q>0$ the lower-tail inequality gives, with $[x]_+=\max(x,0)$,

$$
P(\text{fail}\mid\mathcal F)
\le \exp\left(-\tfrac12\left[\frac{\kappa(Q-2L_*)}{\sqrt Q}-c_\alpha\right]_+^2\right).
$$

With all three signs correct, $L_*=0$ and $Q/n\to 2p(1-p)$ almost surely on i.i.d. validation data of size $n$. This follows from cell probabilities $p/4$ and $(1-p)/4$ for each expert sign. Imbalance reduces power. At $b=1.4$ and $\alpha=0.01$, $Q\ge83$ suffices for conditional power at least $0.95$ when $L_*=0$.

For an explicit bound before observing validation inputs, fix the training result and assume the probability of **any** error among $(A,B,\widehat U)$ relative to $(V,W,U)$ on a fresh row is at most $\epsilon$, after matching the two expert names. With correctly oriented cuts on the right fields, the sum of absolute quantile errors across all thresholds is one possible upper bound by a union bound.

Let $e$ count rows with any such error and $Q_*$ be the norm using true signs. We have $L_*\le2e$ and $Q\ge Q_*-4e$. Indeed $Q$ minimizes $\sum_{i\in I}(d_i-c_{A_i})^2$ over two constants $c_+,c_-\in[-1,1]$. Changing one row, including its group or membership in $I$, changes the objective by at most four uniformly in the constants.

If each of the four true disagreement cells has at least $k$ rows, the count formula gives $Q_*\ge4k$. If also $e\le t<k$, put $q=4(k-t)$. Then $Q\ge q$ and $M/\sqrt Q\ge\kappa(q-4t)/\sqrt q$, since $(x-4t)/\sqrt x$ increases for $x>0$. With $p_0=\min(p,1-p)/4$ and $B(n,u)$ a binomial variable, the union bound gives

$$
\begin{aligned}
P(\text{fail}\mid\text{training})
&\le 4P(B(n,p_0)<k)+P(B(n,\epsilon)>t)\\
&\quad+\exp\left(-\tfrac12\left[\kappa\frac{q-4t}{\sqrt q}-c_\alpha\right]_+^2\right).
\end{aligned}
$$

This step uses i.i.d. validation draws conditional on the trained rule and fixed data-generating law. It needs no independence between the cell counts and the error count.

For the 219 parameter range, $p_0\ge15/128$. Taking $n=1024$, $\epsilon=0.01$, $k=84$ and $t=20$ gives $q=256$. The three terms are at most $0.000409$, $0.001980$ and $0.001463$, respectively, so the miss probability is below $0.004$. The assumed one-percent error is a condition for this illustration. The bound covers only the contrast check, conditional on obtaining such a candidate. It leaves the probability of finding it and the subsequent loss comparison open.
