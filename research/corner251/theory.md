# CornerVote. Integrating validation winners under class-preserving transfers

## Selecting a predictor after early stopping

A small change in validation weights can switch the winning model. We integrate that decision along one direction per row. Matching the entire covariance of a stratified bootstrap still allows the winner probabilities to differ by almost one in total variation. Three candidates are necessary and sufficient for this phenomenon.

### Findings on 31 held-out sources

CornerVote combines Newton trees with internal two-threshold splits. Its mean test log loss is 0.429227. It beats hard selection on the same list on 25 of 31 sources. Its mean advantage of 0.000323 survives deletion of any two sources. Uniform logit averaging and a stratified bootstrap both have lower mean loss on this list. The individual weighting method therefore matters.

The primary criterion of superiority over CatBoost, LightGBM and XGBoost fails. At a shared CPU ceiling CornerVote beats hard selection for CatBoost in mean loss but trails LightGBM and XGBoost. With all six trials it trails every rival under the same integration rule.

### What can be certified

We give a sharp bound on excess validation loss and compute the worst signed attribution margin under a change of the transfer law. On fixed references 87.90 percent of CornerVote queries keep their signed top three throughout the specified class of changes. This conditional result does not establish human interpretability or general predictive superiority.

## One direction per validation row

Consider $k$ binary classifiers stopped on the same validation set of $N$ rows. Hold all fits, stopping times and raw predictions $f_{ij}$ fixed. Use natural logarithms. Write $\ell_{ij}=\log(1+\exp((1-2y_i)f_{ij}))$, with mean $L_j$ over rows and mean $\mu_{cj}$ within class $c$ of size $n_c$.

Choose row $i$ uniformly. For $c=y_i$, add $uT_c$ to its weight and remove $uT_c/n_c$ from every weight of that class, including its own. Each starting weight is one. Draw $u$ uniformly on the unit interval. The perturbed loss is affine in $u$.

$$
T_c=\min\left(n_c,\sqrt{\frac{3Nn_c}{n_c+1}}\right),\qquad L_j(u,i)=L_j+u d_{ij},\quad d_{ij}=\frac{T_c}{N}(\ell_{ij}-\mu_{cj}).
$$

### Integrating the winning model

To find the winning interval $I_{ij}$, start with the unit interval and intersect the half intervals defined by $L_j(u,i)\leq L_h(u,i)$ for every other candidate $h$. Discard the later of two identical lines. Other ties have measure zero. Return

$$
w_j=\frac{1}{N}\sum_i |I_{ij}|,\qquad f(x)=\sum_j w_j f_j(x).
$$

The weights sum to one. Pairwise intersection takes $O(Nk^2)$ time and $O(Nk)$ space with the endpoints retained. This is exact integration for the stated distribution up to floating point error. On a growing list, recomputing all prefixes costs $O(Nk^3)$ in total.

We call the integrated rule vote and its application to CornerBoost, CornerVote. The same computation applies to each rival library. Winner probabilities from resampled holdout sets have precedents in agnostic Bayesian learning of ensembles. Our question is how much the result depends on the distribution used to perturb those sets.

## Two laws with identical moments

All weights are nonnegative and total class mass stays fixed. Within the selected class, the change in the vector of weights is $uT_c P_c e_i$, using a class-local unit vector and the centering projector

$$
P_c=I-\frac{\mathbf{1}\mathbf{1}^{\mathsf{T}}}{n_c}.
$$

### Proposition 1. Matching the covariance

Each row weight has mean one. Averaging over the selected row gives zero mean change since the projector kills constants. The cross-class covariance is zero since only one class changes. This does not imply independence. Within a class, $\mathbb{E}[u^2]=1/3$ and idempotence give

$$
\operatorname{Cov}(W_c)=\frac{T_c^2}{3N}\sum_{i:y_i=c}P_c e_i e_i^{\mathsf{T}}P_c=\frac{T_c^2}{3N}P_c.
$$

For comparison, draw independently in each class from the symmetric Dirichlet law with concentration $\alpha_c$ per row, scaling the vector to sum to $n_c$. Its mean is the same. The standard Dirichlet covariance gives

$$
\operatorname{Cov}(W_c^{D})=\frac{n_c}{n_c\alpha_c+1}P_c,\qquad
\alpha_c=\max\left(1,\frac{3N}{n_c^2}-\frac{1}{n_c}\right).
$$

The coefficients agree by substitution, including where the amplitude is capped. For a singleton the projector is zero. In sufficiently large classes the comparator is a stratified Bayesian bootstrap with unit concentration.

Every weighted mean loss is linear in the row weights. Hence even the entire vector of losses has the same mean and covariance under the two laws. Selecting its smallest entry is nonlinear. The next two constructions show why moment matching alone gives no uniform approximation to winner probabilities.

## Separation with three candidates

Theorem 1. For every even $N=2n\geq10$, three fixed predictors with row losses strictly between one and three can give winner distributions at total variation distance at least $1-3/N$ under the matched laws. Here $n$ rows belong to each class.

### Proof

Give predictor zero constant loss two. Select two rows of the first class, with respective indicator vectors $e_1,e_2$. Give the other two predictors loss vectors

$$
\ell_{\pm}=2\cdot\mathbf{1}+\frac{\mathbf{1}}{2N^2}\ \pm\ \frac{e_1-e_2}{2}.
$$

Any specified positive loss $a$ is realized by the finite logit $(1-2y)\log(\exp(a)-1)$. For example, take distinct inputs, fix deterministic binary labels on them and use three lookup functions. The construction imposes no claim about how a learner would fit the functions.

Predictor zero wins if $|W_1-W_2|<1/N$. Equality has probability zero. For all but the two selected directions, the difference vanishes. For the other two its magnitude is $uT$ with $T=\sqrt{3Nn/(n+1)}$. The probability of choosing zero is therefore

$$
p_0=1-\frac{2}{N}\left(1-\frac{1}{NT}\right).
$$

The matched Dirichlet is uniform on the simplex of mass $n$. On the event $W_1-W_2>1/N$, subtract $1/N$ from the first weight. This gives the half of the smaller simplex where the first weight exceeds the second. Its dimension is $n-1$. Reflecting gives the other tail. Thus the probability of choosing zero is

$$
q_0=1-\left(1-\frac{1}{nN}\right)^{n-1}\leq\frac{1}{N} .
$$

Symmetry divides the remaining mass equally among the alternatives for each law. Total variation equals $p_0-q_0$, proving the claim. The gap in mean loss shrinks with $N$. The example is conditional on the loss array and concerns probabilities of selection, with no assertion about risk on new observations.

## Why two candidates do not suffice

Theorem 1 also has a minimality property. For two candidates the total variation between the transfer and matched Dirichlet winner laws is at most $79/80$. This loose constant is enough to rule out convergence to one. The argument works with any competing weight law sharing the first two moments of these Dirichlet weights.

### Fourth moment of a contrast

In one class of size $n$ write $W=n\,\operatorname{Dir}(\alpha,\ldots,\alpha)$, $A=n\alpha$, and let $P_j$ sum the $j$th powers of the coefficients $a_i$, with $P_1=0$. For $U=a^{\mathsf{T}}W$ and $P_2>0$,

$$
\frac{\mathbb{E}U^4}{(\mathbb{E}U^2)^2}
=\frac{A(A+1)}{(A+2)(A+3)}
\left(3+\frac{6P_4}{\alpha P_2^2}\right)\leq9 .
$$

Indeed, write the normalized vector as independent unit-rate gamma variables divided by their sum. The sum has gamma shape $A$ and is independent of the proportions. For the unnormalized contrast the log moment generating function is the sum of $-\alpha\log(1-sa_i)$ over the coefficients. Its second and fourth cumulants are $\alpha P_2$ and $6\alpha P_4$. Divide its second and fourth moments by those of the gamma sum and rescale by the respective powers of $n$. Use $\alpha\geq1$. Independent centered class terms preserve the bound by expansion of the fourth power.

### From moments to decisions

Let $Z$ be the signed loss difference, scaled to common second moment one. Zero second moment gives identical ties under a common tie rule. With mean $\mu$ and standard deviation $\sigma$, under the Dirichlet law D the fourth norm is at most $|\mu|+\sqrt{3}\sigma\leq2$. Interpolation $\Vert Z\Vert_2\leq\Vert Z\Vert_1^{1/3}\Vert Z\Vert_4^{2/3}$ gives $\mathbb{E}_D|Z|\geq1/4$.

Orient the difference so event $C$ of choosing the favored candidate has transfer probability $1-u$ at least its Dirichlet probability $v$ and contains all positive differences but no negative ones. Under transfers, Cauchy-Schwarz gives $\mu\geq-\sqrt{u}$. Under D,

$$
1/4\leq 2\mathbb{E}_D Z_+-\mu\leq 2\sqrt{v}+\sqrt{u}\leq\sqrt{5(u+v)}.
$$

Thus $\operatorname{TV}=1-u-v\leq79/80$, proving minimality.

## The role of the validation margin

The following probabilities are analytical. Transfer and Dirichlet are the respective probabilities of selecting predictor zero in Theorem 1. TV is half the sum of absolute differences in winner probabilities.

| Rows | Transfer | Dirichlet | TV | Lower |
| --- | ---: | ---: | ---: | ---: |
| 10 | 0.80400000 | 0.07763184 | 0.72636816 | 0.70000000 |
| 20 | 0.90067700 | 0.04411042 | 0.85656658 | 0.85000000 |
| 100 | 0.98001166 | 0.00975311 | 0.97025855 | 0.97000000 |
| 1000 | 0.99800004 | 0.00099750 | 0.99700253 | 0.99700000 |
| 10000 | 0.99980000 | 0.00009998 | 0.99970003 | 0.99970000 |

### When moment matching is informative

Suppose there is a unique empirical winner $b$. For each rival $j$ define the positive gap $\Delta_j=L_j-L_b$ and let $v_j$ be the common variance of its perturbed loss difference from $b$. With $a_{cj}$ the vector of within-class row losses of $j$ minus those of $b$, Proposition 1 gives

$$
v_j=\frac{1}{3N^3}\sum_c T_c^2\Vert P_c a_{cj}\Vert^2.
$$

By the one-sided Chebyshev inequality the probability that $j$ catches $b$ is at most $v_j/(v_j+\Delta_j^2)$. A union bound controls each distribution's mass away from $b$. Their overlap includes at least the smaller of the two masses at $b$. For the two winner laws $P,Q$ this yields

$$
\operatorname{TV}(P,Q)\leq\min\left(1,\sum_{j\neq b}\frac{v_j}{v_j+\Delta_j^2}\right).
$$

For a fixed number of predictors, uniformly bounded row losses and gaps bounded away from zero, the right side is $O(1/N)$ since $T_c^2\leq3N$. Theorem 1 violates the gap condition. The bound also applies to a finite shortlist with deterministic ties resolved in any way on the perturbed sets, provided the unperturbed winner is unique.

## A reversal with many alternatives

Proposition 2. Nearly complete separation is also possible when the Dirichlet law keeps the base winner and the transfer law spreads mass across many alternatives.

Take $m\geq64$, $n=m^2$ per class and $N=2n$. Partition each class into $m$ equal groups. Put $p=1/m$, $z=\sqrt{24\log(m)/m}$ and $t=z/\sqrt{N}\leq p$. Predictor zero has loss two. Predictor $j$ has loss $2+t+p$ minus the indicator of group $j$ in either class. On a transfer toward that group only $j$ can defeat zero, and it does so for $uT(1-p)>Nt$. This gives the probability in the Transfer column.

Under the Dirichlet law a defeat requires some class and group to receive a fraction above $r=p+t$. This fraction has law $\operatorname{Beta}(m,n-m)$, the ratio $X/(X+Y)$ of independent unit-rate gamma variables with shapes $m,n-m$. Apply the exponential Markov bound to $(1-r)X-rY$ with parameter $(r-p)/(r(1-r))$. Substitution of the two gamma moment generating functions gives $\exp(-nD(p\Vert r))$, with binary relative entropy

$$
D(p\Vert p+t)=\int_0^t\frac{s\,ds}{(p+s)(1-p-s)}\geq\frac{t^2}{2(p+t)}.
$$

A union bound over $2m$ events is at most $2m\exp(-mz^2/8)=2/m^2$. Under the transfer law the probability of retaining zero is $Nt/(T(1-p))=z\sqrt{(n+1)/(3n)}/(1-p)$ and tends to zero. Under the Dirichlet law it tends to one. The last two columns give lower bounds rounded to ten decimals. These are formula evaluations, with no large training runs.

| Groups | Rows | Transfer | Dir low | TV low |
| --- | ---: | ---: | ---: | ---: |
| 64 | 8192 | 0.7325475071 | 0.9995117188 | 0.2669642117 |
| 256 | 131072 | 0.4179129540 | 0.9999694824 | 0.5820565284 |
| 1024 | 2097152 | 0.2329336734 | 0.9999980927 | 0.7670644192 |
| 4096 | 33554432 | 0.1274895029 | 0.9999998808 | 0.8725103779 |
| 65536 | 8589934592 | 0.0367946246 | 0.9999999995 | 0.9632053749 |

## A sharp validation bound

Theorem 2. Define the excess $R=w^{\mathsf{T}}L-\min_j L_j$. This is the excess on the original validation set of drawing a single winner. For direction $i$ let $d_{i,s}$ and $d_{i,e}$ be the slopes on the first and last positive-length winning intervals. Write $t$ for each interior switch and $\delta_{it}$ for the drop in slope at that switch. Then

$$
R=\frac{1}{N}\sum_i\sum_t t(1-t)\delta_{it}\leq B=\frac{1}{4N}\sum_i(d_{i,s}-d_{i,e}).
$$

### Proof and extension

The minimum of affine functions is concave. Successive slopes decrease. At a switch the lines agree, so the new intercept exceeds the old one by $t\delta_{it}$. The first intercept is a minimum of the unperturbed losses. Each increase remains in the intercept for the rest of the path. Integrating gives the identity, and $t(1-t)\leq1/4$ gives the bound.

Under an absolutely continuous law for each direction with conditional mean one half, the factor $1-t$ becomes the probability of exceeding $t$. Markov's inequality bounds $t$ times that probability by one half. Hence $R\leq2B$ with the same directions. The row weights retain their means, though their covariance can change.

### Sharpness with four validation rows

Take labels $(0,0,1,1)$, constant loss two for A and losses $(1,3,2.5,2.5)$ for B. Each amplitude is two. On the first direction the two lines are $2$ and $2.25-0.5u$. No other direction switches. The weights are $(7/8,1/8)$, so $R=B=1/32$. Concentrating almost all mass just above one half and balancing with a shrinking fraction near zero approaches $2B=1/16$ while preserving the mean. Both factors are sharp.

## The cost and benefit of logit averaging

Let $f_j$ be the logit of candidate $j$ at a row and $f$ the weighted mean logit. Write $p_j=\sigma(f_j)$ and $p=\sigma(f)$. With $A(s)=\log(1+\exp(s))$ the binary loss is $A(s)-ys$. For a fixed row the advantage of pooling is

$$
J=\sum_j w_j A(f_j)-A(f)=\sum_j w_j D(p\Vert p_j)\geq0 .
$$

Indeed $D(p\Vert p_j)=A(f_j)-A(f)-p(f_j-f)$. The final term cancels under averaging. This logarithmic opinion pool decomposition is label independent for fixed logits and weights. The direction of the divergence is from the pooled probability to a constituent.

### Where a change in test loss comes from

On validation the mixture loss is the best recomputed loss plus $R$ minus the average advantage. Theorem 2 upper-bounds the first cost. It supplies no guarantee for a hidden test set. Even on validation, the model chosen by the native loss curve may differ from the model with the lowest loss recomputed from logits.

Let $E_j$ be test loss for the stopped candidates, and $h$ the hard selection on the exact same prefix of trials. Then

$$
E_{\mathrm{vote}}-E_h=\left(\sum_j w_j E_j-E_h\right)-\overline{J}_{\mathrm{test}}.
$$

We report both terms for each booster. The first can have either sign. A low validation excess can coincide with a large test shift. Conversely, test improvement can come from robustness to a bad choice or from disagreement among predictions. No test loss enters the weighting procedure.

The first component of this analysis compares candidates at identical stopping times and equal lengths of the search list. A comparison under a CPU constraint can have an additional effect because computing the integrated weights takes time.

## A split with two thresholds

In CornerBoost the winning multivariate condition partitions rows before either child grows. At the current logit $f_i$ let $p_i=\sigma(f_i)$ and $f_0$ be the training log odds. For $n$ training rows use the negative derivative and curvature

$$
\gamma=0.05/\sqrt{n},\qquad g_i=y_i-p_i-\gamma(f_i-f_0),\qquad h_i=p_i(1-p_i)+\gamma .
$$

For parent sums $G,H$ and right-child sums $G_R,H_R$ form the centered contrast $u=1_R-H_R/H$ within that parent and zero outside. With coefficient ridge $\lambda$, define

$$
z=G_R-GH_R/H,\quad v=H_R(1-H_R/H),\quad Q=\frac{z^2}{v+\lambda}.
$$

Nested contrasts are orthogonal with curvature weights since each ancestor is constant on a descendant and each contrast has weighted sum zero. A coefficient $z/(v+\lambda)$ maximizes $2zb-(v+\lambda)b^2$ over $b$. Add the constant $G/(H+\lambda)$ at the root and scale the tree by the learning rate.

### Which condition enters the tree?

The best threshold A maximizes the sum of $Q$ across active parents. For any cut B on another column, a corner isolates one of the four cells of the two tests. Use the best shared corner only if its summed gain less $2\log(5\max(1,p-1))$ beats the best axis score, with $p$ input columns. A parent can stop for zero and both children need eight rows. The factor five retains the charge from the previous dictionary including XOR.

This search can overlook pairs without a useful marginal anchor. It tests a restricted form of internal interaction. The next level sees only the rows actually routed into each parent.

### Scoring cost

For $m$ active parents, $b$ bins and $p$ columns, scanning axis thresholds and then partners of the anchor costs $O(mpb)$ per level after histogram construction. Both passes through the active rows cost $O(np)$ together. Reusing the histograms across parents takes $O(pb+m)$ working space in addition to row buffers and tree storage. The bounds omit prediction and attribution. They rely on using a shared anchor, since a full scan over pairs of thresholds would be quadratic in both columns and bins.

## Training and timing

The unmodified first proposal in study 250 with corners only had the lowest mean loss among its fixed configurations. We carried that exploratory choice to a new panel. Our implementation scores each side of A separately. At consecutive B cuts with no new rows on one side, both corner gains on that side stay unchanged. We reuse them and accumulate in parent order. Scores on the other side can still change. We checked all 75 earlier fits against stored curves, predictions and tree structures.

### Six proposals in order

Depth, learning rate and ridge are $(8,0.05,6)$, $(8,0.09,2)$, $(6,0.12,2)$, $(3,0.07,3)$, $(6,0.07,3)$ and $(3,0.10,1)$. Only the fourth draws 90 percent of rows and columns per tree, rounding up and sampling without replacement. Training bins, with at most 128 intervals, and initial log odds use all training rows. All rows receive the update. Each competing library keeps its own ordered grid from study 250.

Keep the earliest validation minimum, stopping after 50 non-improving steps or 1,536 rounds. Do not retrain on combined data. A configuration is one stopped trajectory. For a sequence of configurations, best takes the lowest native validation minimum. Vote recomputes losses from logits and integrates the winner. Each is charged for all training and validation in its prefix. Vote also pays for recomputing the weights at every prefix.

### Equal ceiling, different expenditures

Measure single-thread process CPU after warm-up twice for each sequence. Take the larger cumulative time at each prefix. Within a split, set the common ceiling to the largest two-trial vote cost across the four methods. Each retains the longest affordable prefix. This is a retrospective rule using completed timings. It excludes data preparation, hashes, assembly of the final mixture and test measurements. Parallel jobs and timer resolution can affect the outcome.

## External panel and decision rule

There are 343,741 rows across 31 sources with 71,748 test rows. Within each source three training and validation assignments share one test set. All methods use the same finite numeric inputs. Full feature profiles are disjoint between roles after conversion to binary32. The source cards document temporal ordering and grouped data. Some prediction targets were designed for the study. An earlier observation may enter the history of a later prediction where the task is sequential.

### Nine required comparisons

First compares a single proposal per method. Vote compares the integrated rule for all four methods at the common CPU ceiling. Direct compares CornerVote to each rival's best selection under that ceiling. We require lower mean test log loss, a strict majority of source wins and a two-sided exact sign test at 0.05 after Holm correction within each trio. We additionally show the adjustment across all nine.

For every contrast the method must also use no greater a fraction of fields to reach 90 percent of attribution mass and retain signed top-three sets at least as often under up to ten percent baseline-preserving reference transfers. These are descriptive requirements.

We average natural log loss over test rows, then over the three splits and then equally over sources. Each source casts one vote. Absolute differences at most $10^{-12}$ are ties, excluded from the sign test. The sign null assumes independent fair signs on the remaining sources. It concerns direction, with no inference about the magnitude of the mean. Source dependence and deliberate selection limit extrapolation.

### Supplementary families

Separate Holm adjustments apply within five additional families covering hard selection under the CPU ceiling, equal trial counts, selection rules within methods, shape and sampling. There is no combined correction across these families. Protocol and decisions were locked locally before the corresponding runs, without independent time stamps.

## Primary comparisons

Differences subtract the rival's test log loss from CornerBoost or CornerVote. Negative values favor the proposed method. W, T and L count source wins, ties and losses. Holm adjusts within each three-rival family.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | +0.001219 | -0.000291 | 16 | 0 | 15 | 1.00000 |
| LightGBM | first | -0.001125 | -0.000707 | 17 | 0 | 14 | 1.00000 |
| XGBoost | first | -0.001911 | -0.002262 | 21 | 0 | 10 | 0.21227 |
| CatBoost | vote | -0.000594 | -0.000417 | 20 | 0 | 11 | 0.44884 |
| LightGBM | vote | +0.002740 | +0.000365 | 12 | 0 | 19 | 0.56208 |
| XGBoost | vote | +0.001848 | +0.000124 | 14 | 0 | 17 | 0.72010 |
| CatBoost | direct | -0.001152 | -0.000825 | 20 | 0 | 11 | 0.44884 |
| LightGBM | direct | +0.002065 | -0.000092 | 16 | 0 | 15 | 1.00000 |
| XGBoost | direct | +0.001663 | +0.000317 | 14 | 0 | 17 | 1.00000 |

### What transfers to a new collection?

At one proposal the mean loss favors CornerBoost against LightGBM and XGBoost. Its largest win count is 21 against XGBoost. The smallest adjusted probability is 0.21227. Against CatBoost the median is slightly favorable and the mean is unfavorable. No contrast passes the registered sign criterion.

When both sides integrate the validation decision at the common CPU ceiling, CornerVote gains a majority against CatBoost alone. In the direct comparison it also wins on 16 sources against LightGBM, but larger losses on a few sources outweigh the small wins.

### Single winners under the ceiling

The following secondary family uses hard validation selection on both sides. The same two rivals retain the lower mean test loss.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | standard | -0.000828 | -0.000549 | 19 | 0 | 12 | 0.84312 |
| LightGBM | standard | +0.002388 | +0.000632 | 14 | 0 | 17 | 0.94626 |
| XGBoost | standard | +0.001986 | +0.000841 | 13 | 0 | 18 | 0.94626 |

## Predictive quality and model size

Here Corner denotes the CornerBoost family, with CornerVote in the vote rows. First uses the opening configuration. Vote and best use the same CPU ceiling. Values are means. Trees counts all retained trees in positive-weight constituents. CPU is fitting and selection time in seconds per split.

| Model | Rule | Log loss | AUC | Brier | Trees | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corner | first | 0.430905 | 0.780133 | 0.144516 | 185.5 | 1.055 |
| CatBoost | first | 0.429686 | 0.781704 | 0.143831 | 186.8 | 5.035 |
| LightGBM | first | 0.432030 | 0.772377 | 0.144905 | 135.7 | 0.257 |
| XGBoost | first | 0.432815 | 0.769761 | 0.145090 | 136.0 | 0.407 |
| Corner | vote | 0.429227 | 0.783053 | 0.143868 | 745.2 | 3.257 |
| CatBoost | vote | 0.429821 | 0.781268 | 0.143947 | 276.4 | 8.100 |
| LightGBM | vote | 0.426487 | 0.782808 | 0.142678 | 704.8 | 1.067 |
| XGBoost | vote | 0.427379 | 0.782782 | 0.143161 | 613.1 | 1.444 |
| Corner | best | 0.429551 | 0.780456 | 0.143943 | 180.9 | 3.255 |
| CatBoost | best | 0.430379 | 0.780627 | 0.144160 | 174.7 | 8.100 |
| LightGBM | best | 0.427163 | 0.782205 | 0.142928 | 213.1 | 1.064 |
| XGBoost | best | 0.427564 | 0.783219 | 0.143200 | 169.2 | 1.441 |

### The price of mixing

The integrated Corner model has about 4.12 times as many trees as its hard selection. Mean AUC rises by 0.00260 and Brier loss falls by 0.000075. Among the integrated models the highest mean AUC belongs to CornerVote by a narrow margin. LightGBM has the lowest log loss and Brier loss. AUC is a secondary ranking metric here.

A count of trees alone cannot account for different depths, leaf counts, gate costs or libraries. Training costs are measured after warm-up. Prediction and attribution times for active constituents are in the split records, excluding final summation and robustness calculations. A short operation can register zero on the process clock.

## Source-level differences

First and Vote are absolute log losses for our family. The last three columns subtract each rival's hard selection under the CPU ceiling from CornerVote. The three internal splits use the same external rows. Each source contributes once.

| Source | First | Vote | v Cat | v Light | v XGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| bothscore | 0.69442 | 0.69438 | -0.00082 | +0.00084 | -0.00016 |
| breadcup | 0.61989 | 0.61958 | -0.00136 | -0.00107 | -0.00610 |
| brewfall | 0.54627 | 0.54581 | +0.01018 | +0.00397 | +0.00399 |
| calevent | 0.15973 | 0.15888 | +0.02201 | +0.01376 | +0.01679 |
| calls5 | 0.60553 | 0.60459 | -0.00236 | -0.00203 | +0.00032 |
| casual | 0.22671 | 0.22708 | -0.00539 | +0.00938 | -0.00055 |
| clemfrost | 0.22940 | 0.22934 | -0.00054 | +0.00403 | +0.00314 |
| coursefee | 0.32387 | 0.32290 | -0.00938 | +0.00026 | +0.00070 |
| craftipa | 0.27040 | 0.27312 | -0.00075 | +0.00152 | +0.00222 |
| cycling | 0.04871 | 0.03904 | -0.00229 | -0.02608 | -0.01283 |
| escwin | 0.16698 | 0.16701 | +0.00287 | -0.00011 | +0.00084 |
| indair | 0.23673 | 0.23654 | -0.00173 | +0.00119 | +0.00106 |
| kart30 | 0.65411 | 0.66054 | +0.00242 | +0.01043 | +0.00231 |
| kcellar | 0.41648 | 0.41558 | -0.00294 | -0.00324 | -0.00269 |
| kitchen | 0.21632 | 0.21651 | -0.00040 | -0.00036 | -0.00064 |
| macprice | 0.69916 | 0.69693 | -0.00293 | -0.00994 | +0.01005 |
| manualuk | 0.50331 | 0.49680 | +0.00151 | +0.00204 | +0.00125 |
| milkfall | 0.72898 | 0.71583 | -0.01111 | -0.00213 | +0.01389 |
| moving | 0.62624 | 0.61974 | -0.02280 | -0.00257 | +0.00237 |
| novasea | 0.35245 | 0.34656 | -0.00994 | +0.00529 | +0.00420 |
| nyctoll | 0.07421 | 0.07368 | -0.00012 | +0.00085 | -0.00033 |
| oiltemp | 0.74109 | 0.75464 | +0.04014 | +0.07818 | +0.03890 |
| pjpeak | 0.59225 | 0.59186 | +0.00410 | +0.00309 | +0.00016 |
| ramen5 | 0.63011 | 0.61936 | -0.01751 | -0.00451 | -0.01388 |
| seatac | 0.55464 | 0.55392 | -0.00358 | -0.00009 | -0.00080 |
| stockfall | 0.60284 | 0.60426 | -0.01865 | -0.00220 | -0.00437 |
| tagmotion | 0.05906 | 0.05732 | +0.00697 | -0.00609 | -0.00530 |
| tvtype | 0.64110 | 0.63841 | +0.00585 | -0.01199 | -0.00055 |
| vicload | 0.29458 | 0.28986 | -0.01904 | +0.00771 | +0.00437 |
| we90 | 0.46068 | 0.46066 | +0.00034 | -0.00176 | -0.00169 |
| zonedemand | 0.38179 | 0.37536 | +0.00156 | -0.00436 | -0.00513 |

The largest unfavorable difference against each rival occurs on oiltemp, a chronological task about transformer oil temperature six hours ahead. On cycling, activity recognition across people, the vote model beats all three hard selections.

## Deletions and alternative timings

The columns give extrema of the mean difference after removing one or two sources. Holm 9 adjusts all primary sign tests together on the full panel.

| Rival | Rule | Low 1 | High 1 | Low 2 | High 2 | Holm 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | +0.000322 | +0.001802 | -0.000392 | +0.002387 | 1.00000 |
| LightGBM | first | -0.001676 | -0.000386 | -0.002107 | +0.000051 | 1.00000 |
| XGBoost | first | -0.003213 | -0.000571 | -0.003946 | +0.000001 | 0.63680 |
| CatBoost | vote | -0.001970 | +0.000082 | -0.002830 | +0.000715 | 1.00000 |
| LightGBM | vote | +0.000251 | +0.003697 | -0.000244 | +0.004060 | 1.00000 |
| XGBoost | vote | +0.000633 | +0.002336 | +0.000123 | +0.002855 | 1.00000 |
| CatBoost | direct | -0.002528 | -0.000430 | -0.003374 | +0.000212 | 1.00000 |
| LightGBM | direct | -0.000473 | +0.003003 | -0.000963 | +0.003520 | 1.00000 |
| XGBoost | direct | +0.000422 | +0.002181 | -0.000143 | +0.002699 | 1.00000 |

The direct lead over CatBoost survives any single deletion. Against LightGBM removing oiltemp alone reverses the direct mean. Against XGBoost the deficit under vote survives every deletion of two sources. We keep all sources in the comparison.

### Recomputing choices with one clock at a time

Each pair of columns gives a mean loss difference and win count after recomputing budgets and choices using the respective timing pass alone.

| Rival | Rule | First CPU | W | Second CPU | W |
| --- | ---: | ---: | ---: | ---: | ---: |
| CatBoost | vote | -0.000544 | 20 | -0.000517 | 20 |
| LightGBM | vote | +0.002790 | 12 | +0.002816 | 12 |
| XGBoost | vote | +0.001901 | 15 | +0.001925 | 14 |
| CatBoost | direct | -0.001102 | 20 | -0.001075 | 20 |
| LightGBM | direct | +0.002114 | 16 | +0.002141 | 16 |
| XGBoost | direct | +0.001713 | 14 | +0.001740 | 14 |
| CatBoost | standard | -0.000741 | 19 | -0.000751 | 19 |
| LightGBM | standard | +0.002475 | 14 | +0.002465 | 14 |
| XGBoost | standard | +0.002073 | 13 | +0.002063 | 13 |

Both clocks preserve the directions of all nine displayed means. Other machines or other search orders could change the decisions.

## Equal numbers of proposals

Three and full use hard selection over the first three or all six proposals. The corresponding vote rows integrate the validation winner on both sides. The adjustment covers the twelve rows together.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | three | +0.002043 | -0.000233 | 17 | 0 | 14 | 1.00000 |
| LightGBM | three | -0.000992 | -0.000717 | 20 | 0 | 11 | 1.00000 |
| XGBoost | three | -0.001670 | -0.001813 | 21 | 0 | 10 | 0.84907 |
| CatBoost | full | +0.001672 | -0.000185 | 18 | 0 | 13 | 1.00000 |
| LightGBM | full | +0.002093 | +0.000632 | 14 | 0 | 17 | 1.00000 |
| XGBoost | full | +0.001691 | +0.000708 | 13 | 0 | 18 | 1.00000 |
| CatBoost | threevote | +0.001586 | -0.000158 | 16 | 0 | 15 | 1.00000 |
| LightGBM | threevote | -0.001074 | -0.001174 | 21 | 0 | 10 | 0.84907 |
| XGBoost | threevote | -0.001752 | -0.002037 | 21 | 0 | 10 | 0.84907 |
| CatBoost | fullvote | +0.002462 | -0.000116 | 18 | 0 | 13 | 1.00000 |
| LightGBM | fullvote | +0.002495 | +0.000216 | 13 | 0 | 18 | 1.00000 |
| XGBoost | fullvote | +0.001603 | -0.000025 | 16 | 0 | 15 | 1.00000 |

### A change between three and six

At three trials our method has lower mean loss than LightGBM and XGBoost with either rule. At six it trails every library on average with either rule. The sign of the comparison against CatBoost at six differs from the direct CPU comparison. The common ceiling strongly limits how many trials CatBoost completes.

The CPU-limited advantage against CatBoost does not support a claim about unrestricted search. Even at equal trial counts the grids, stopping histories and effective regularization differ. This comparison evaluates specific procedures.

## What the internal splits contributed

Geometry compares the first CornerBoost configuration with a shared axis alone and with the common dictionary that also includes XOR. Sampling compares proposal four to the same parameters without subsampling (dry) and to the former depth-four proposal (legacy). Each pair has a separate Holm adjustment.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | geometry | +0.003061 | +0.000138 | 13 | 1 | 17 | 0.68986 |
| common | geometry | +0.000818 | +0.000050 | 11 | 3 | 17 | 0.68986 |
| dry | sampling | +0.000013 | -0.000057 | 17 | 0 | 14 | 1.00000 |
| legacy | sampling | +0.000553 | -0.000353 | 17 | 0 | 14 | 1.00000 |

### What actually grew

Counts are totals over 93 fits per row. Grow counts pair nodes with a further split below. Levels counts levels using a pair at least once, Multi those with multiple pair nodes. Old is the earlier implementation of corners.

| Model | Nodes | Pairs | XOR | Grow | Levels | Multi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| corner | 807945 | 195030 | 0 | 110902 | 23330 | 19688 |
| common | 807647 | 252112 | 117480 | 134598 | 25759 | 22194 |
| shared | 801572 | 0 | 0 | 0 | 0 | 0 |
| old | 807945 | 195030 | 0 | 110902 | 23330 | 19688 |
| dry | 143146 | 35339 | 0 | 14050 | 16385 | 10783 |
| legacy | 220894 | 46473 | 0 | 21538 | 15696 | 11486 |

Pair conditions occur at 24.14 percent of internal nodes for CornerBoost. A further split follows 56.86 percent of those conditions. This establishes that pair tests change the tree paths. On this panel their mean test loss is higher than with axes alone.

The shared-axis control has mean loss 0.427843, the lowest observed among first configurations. The improvement over corners on oiltemp alone is 0.063435. Removing the two largest improvements still leaves 0.000643 in favor of axes. This observation is exploratory. The sampling control shows little mean change. Neither comparison establishes a universal preference.

## CPU limits and weight concentration

Trials is the mean number of completed proposals. Six counts complete grids. Cap counts splits in which the first two integrated trials set the common ceiling. Flip counts different vectors, including length changes, when timing passes are used separately. The last columns show mean seconds spent and left unused.

| Model | Rule | Trials | Six | Cap | Flip | CPU | Left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corner | vote | 5.00 | 58 | 4 | 8 | 3.257 | 4.847 |
| Corner | best | 5.00 | 58 | 4 | 9 | 3.255 | 4.849 |
| CatBoost | vote | 2.01 | 0 | 89 | 0 | 8.100 | 0.003 |
| CatBoost | best | 2.01 | 0 | 89 | 0 | 8.100 | 0.003 |
| LightGBM | vote | 6.00 | 93 | 0 | 0 | 1.067 | 7.036 |
| LightGBM | best | 6.00 | 93 | 0 | 0 | 1.064 | 7.040 |
| XGBoost | vote | 6.00 | 93 | 0 | 1 | 1.444 | 6.659 |
| XGBoost | best | 6.00 | 93 | 0 | 1 | 1.441 | 6.662 |

All 372 matched hard choices have the same prefixes as best in the main schedule. The old corner implementation and the new one agree on all 93 new first fits. Summed first-trial CPU drops from 106.03 to 98.16 seconds, with 64 reductions and 22 ties. The reused histograms save about 7.4 percent on this panel.

The cycling fits account for substantial time. As a sensitivity check, excluding that source gives mean vote CPU of 2.88, 4.20, 0.98 and 1.43 seconds for Corner, CatBoost, LightGBM and XGBoost. All primary results include it.

### A large ensemble with a dominant constituent

Active counts positive weights. Eff is the inverse sum of squared weights. Max is the largest weight. Turns counts switches per validation direction. TV compares winner frequencies under the transfer and bootstrap laws.

| Model | Active | Eff | Max | Turns | TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corner | 4.6452 | 1.4594 | 0.8344 | 0.3231 | 0.1441 |
| CatBoost | 1.9892 | 1.2072 | 0.9107 | 0.1600 | 0.0794 |
| LightGBM | 5.5161 | 1.5303 | 0.8242 | 0.3574 | 0.1541 |
| XGBoost | 5.4946 | 1.4456 | 0.8427 | 0.3231 | 0.1350 |

CornerVote uses 4.65 models on average but has an effective count of 1.46. A small nonzero weight can still bring the prediction cost of a full trajectory.

## Which selection rule helps?

For each method, subtract the indicated comparator's loss from vote on the same prefix. Matched takes the native validation winner, mean averages logits equally and boot uses the 512 matched Dirichlet draws. Holm covers all twelve rows.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corner | matched | -0.000323 | -0.000275 | 25 | 0 | 6 | 0.00878 |
| Corner | mean | +0.000577 | +0.000241 | 13 | 0 | 18 | 1.00000 |
| Corner | boot | +0.000228 | +0.000111 | 9 | 0 | 22 | 0.26504 |
| CatBoost | matched | -0.000558 | -0.000192 | 26 | 0 | 5 | 0.00231 |
| CatBoost | mean | +0.000689 | +0.000084 | 13 | 0 | 18 | 1.00000 |
| CatBoost | boot | +0.000253 | +0.000113 | 12 | 0 | 19 | 1.00000 |
| LightGBM | matched | -0.000675 | -0.000262 | 26 | 0 | 5 | 0.00231 |
| LightGBM | mean | -0.001275 | -0.000574 | 16 | 0 | 15 | 1.00000 |
| LightGBM | boot | +0.000510 | +0.000053 | 11 | 0 | 20 | 1.00000 |
| XGBoost | matched | -0.000185 | -0.000064 | 22 | 0 | 9 | 0.26504 |
| XGBoost | mean | -0.001149 | -0.000801 | 18 | 0 | 13 | 1.00000 |
| XGBoost | boot | +0.000057 | +0.000049 | 12 | 0 | 19 | 1.00000 |

### Mean test log loss

The last column, Avg six, is a diagnostic using the entire grid irrespective of the CPU limit. Bootstrap time is outside the primary budget.

| Model | Matched | Mean | Boot | Vote | Avg six |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corner | 0.429551 | 0.428650 | 0.428999 | 0.429227 | 0.428423 |
| CatBoost | 0.430379 | 0.429132 | 0.429568 | 0.429821 | 0.425403 |
| LightGBM | 0.427163 | 0.427762 | 0.425978 | 0.426487 | 0.427762 |
| XGBoost | 0.427564 | 0.428528 | 0.427322 | 0.427379 | 0.428528 |

Vote improves over matched on all four means. Only the first three pass their adjusted sign tests. Bootstrap has lower mean loss than vote in all four comparisons. None of those four differences passes the adjusted test. Choosing a method from this table and reporting it as a new primary winner would reuse the test data.

## Loss decomposition and bootstrap error

Excess and Bound are $R$ and $B$. Val gain is the mean Jensen advantage on validation. Test shift compares the weighted constituent loss with matched. Subtracting Test gain from Test shift gives Net, up to rounding.

| Model | Excess | Bound | Val gain | Test shift | Test gain | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corner | 0.000272 | 0.000419 | 0.000541 | +0.000235 | 0.000558 | -0.000323 |
| CatBoost | 0.000179 | 0.000272 | 0.000421 | -0.000102 | 0.000456 | -0.000558 |
| LightGBM | 0.000345 | 0.000543 | 0.000774 | +0.000111 | 0.000786 | -0.000675 |
| XGBoost | 0.000418 | 0.000634 | 0.000900 | +0.000747 | 0.000932 | -0.000185 |

For CornerBoost, the reweighted constituents are worse by 0.000235. Averaging logits gains 0.000558. The net benefit survives deleting any two sources, with the least favorable mean change still at -0.000122. The shift is favorable only for CatBoost.

### Can finite resampling explain the observed TV?

The following supplementary bound covers the Monte Carlo error of the bootstrap winner frequencies. For each of 372 searches and every prefix length from two to six, consider every nonempty proper subset of the candidates. There are 42,408 comparisons. With independent draws within a search, a one-sided Hoeffding bound and a union bound give simultaneous probability at least 0.95 that the TV distance from each empirical bootstrap law to its population counterpart is at most

$$
\sqrt{\log(42408/0.05)/(2\cdot512)}=0.11546 \quad\text{(rounded)}.
$$

This uses the maximum over subsets and allows shared seeds between searches. By the triangle inequality subtract and add the radius to each estimated TV and clip to the unit interval. Pos and Over .1 count positive lower bounds and bounds above 0.1. Low, Est and High are means. Max low gives the largest lower bound.

| Model | Pos | Over .1 | Low | Est | High | Max low |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corner | 51 | 21 | 0.06111 | 0.14414 | 0.25960 | 0.40248 |
| CatBoost | 28 | 6 | 0.02366 | 0.07943 | 0.19489 | 0.23762 |
| LightGBM | 53 | 23 | 0.06837 | 0.15412 | 0.26958 | 0.42629 |
| XGBoost | 50 | 22 | 0.05727 | 0.13499 | 0.25045 | 0.37052 |

We obtain positive lower bounds on 182 of 372 selected prefixes. The bound concerns resampling error only.

## Exact field contributions

For query $x$, training reference $r$ and coalition $S$ of the $p$ original fields, define the logit substitution game $v_r(S)=f(x_S,r_{-S})$. Switch all columns of an encoded field together. The Shapley contribution of field $a$ is

$$
\phi_a(r)=\sum_{S\subseteq [p]\setminus\{a\}}\frac{v_r(S\cup\{a\})-v_r(S)}{p\binom{p-1}{|S|}} .
$$

### Repeated fields and internal corners

For each path expand the tests into consistent assignments to membership variables of their inputs. Reuse an existing variable when a field recurs. Prune contradictory assignments. At a leaf the consistent terms require some fields present, some absent and leave the rest unrestricted. Assign to each term the value of the reached leaf. Summing the terms gives the prediction under every coalition.

Consider a term with $a$ required and $b$ excluded fields. A required field completes the term when the other required fields precede it in a random permutation and all excluded fields follow it. An excluded field can break a completed term. Counting permutations gives the following respective multipliers of the leaf value.

$$
\frac{(a-1)!\,b!}{(a+b)!}\quad(a>0),\qquad -\frac{a!\,(b-1)!}{(a+b)!}\quad(b>0).
$$

All other multipliers are zero. Linearity applies over terms, trees, references and the final logit weights. The weights stay fixed during a query. Expanding two-input rules can increase computation. Substitution can generate implausible combinations of dependent fields. The explanation is specific to this game.

In each split use the same 32 test queries and eight training references across methods. Start with the first four references, each with weight one quarter. Check reconstruction against native scores for every query and reference. The other four form a reserve for perturbing the reference distribution.

The largest recorded reconstruction discrepancy across the Corner family was below $1.5\cdot10^{-13}$. Across all families it was below $1.2\cdot10^{-4}$. Exactness refers to the game's real-arithmetic expansion. The stored checks allow for numerical accumulation and differences from native prediction routines.

## How changing the law affects the top three

Keep references fixed. For each validation direction $i$ let a fraction $\rho$ of the uniform amplitude law be replaced by an arbitrary absolutely continuous law on the unit interval with mean one half. Laws may differ by direction. This keeps row means and class totals fixed. Neither test predictions nor explanations are used to choose the nominal law.

For a signed member $a$ of the original top three and outsider $b$, consider both contrasts $h_j=s_a\phi_{aj}\pm\phi_{bj}$ of candidate contributions, where $s_a$ is the nominal sign. All these comparisons must exceed slack $\epsilon=10^{-10}$. They also enforce the selected signs. Order inside the set is immaterial.

### Proposition 3. Exact worst margin in the closure

For a contrast $h$, take both endpoints of every positive-length winning interval in direction $i$, assigning each the height $h_j$ of its winner. Read the lower convex hull of these points at horizontal coordinate one half. The average of those heights over directions is the infimum $H$ of the fully replaced contrast.

Indeed, the pair of expected amplitude and expected contrast belongs to the convex hull. Conversely, endpoint masses can be approached by continuous densities from the corresponding intervals. Correct any small mean error by mixing in vanishing mass near the opposite extreme of the unit interval. The infimum allows limits even when no density attains the endpoint. At most two endpoints are needed per direction. Each contrast admits its own worst laws.

### Radius for the signed set

Let $M$ be the nominal contrast. Its worst value at fraction $\rho$ is $(1-\rho)M+\rho H$. If any nominal margin fails, the radius is zero. Otherwise the first possible failure in the closure is

$$
\rho_*=\min_{h:H\leq\epsilon}\quad\frac{M-\epsilon}{M-H}.
$$

An empty minimum gives infinity. Enumerating all endpoint pairs requires $O(Nk^2)$ time per contrast. The guarantee covers this family of mixtures with fixed references. We do not vary references simultaneously.

## Concentration and stability

Mass is the fraction of fields needed for 90 percent of absolute attribution mass, counting all fields when the mass is zero. Share and Signed are top-three overlap fractions after complete reference replacement, ignoring or retaining signs. Fixed and Free report the fraction of queries retaining the signed set against any transfer of up to ten percent of reference mass to the reserve, with individual weights at most one quarter.

| Model | Rule | Mass | Share | Signed | Fixed | Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corner | first | 0.5125 | 0.7214 | 0.6509 | 0.5682 | 0.3706 |
| CatBoost | first | 0.5823 | 0.7106 | 0.6506 | 0.5427 | 0.3525 |
| LightGBM | first | 0.5242 | 0.6994 | 0.6372 | 0.5225 | 0.3495 |
| XGBoost | first | 0.5434 | 0.6821 | 0.6118 | 0.5155 | 0.3491 |
| Corner | vote | 0.5267 | 0.7142 | 0.6517 | 0.5793 | 0.4046 |
| CatBoost | vote | 0.5833 | 0.7014 | 0.6447 | 0.5410 | 0.3438 |
| LightGBM | vote | 0.5045 | 0.7321 | 0.6657 | 0.5901 | 0.4049 |
| XGBoost | vote | 0.5225 | 0.7170 | 0.6473 | 0.5958 | 0.4009 |
| Corner | best | 0.5246 | 0.7121 | 0.6475 | 0.5766 | 0.3982 |
| CatBoost | best | 0.5828 | 0.7013 | 0.6453 | 0.5380 | 0.3481 |
| LightGBM | best | 0.5028 | 0.7320 | 0.6659 | 0.5803 | 0.4066 |
| XGBoost | best | 0.5255 | 0.7083 | 0.6411 | 0.5951 | 0.3985 |

Fixed preserves each model's original mean reference logit. This can rule out every nonzero transfer. Free removes this constraint. The first Corner model passes both descriptive checks against every rival. Under vote, LightGBM and XGBoost concentrate more mass and retain their signed sets more often under Fixed.

### Stability to the validation law

Nominal, Half and Full give fractions with radii strictly above zero, one half and one. Primary references stay fixed here.

| Model | Nominal | Half | Full |
| --- | ---: | ---: | ---: |
| Corner | 0.98958 | 0.93044 | 0.87903 |
| CatBoost | 1.00000 | 0.96270 | 0.92305 |
| LightGBM | 0.99026 | 0.92708 | 0.85652 |
| XGBoost | 0.98387 | 0.89886 | 0.82829 |

CornerVote retains its signed set for 2,616 of 2,976 query and split pairs under full replacement. CatBoost often has only two trials and is more stable on this measure. These results belong to a specific game, with no user study of comprehension.

## Conclusions and limits

### What the data support

The prescribed test of joint superiority fails. The most consistent benefit is narrower. Integrating a validation decision improves mean log loss over hard selection at matched trial counts for four boosters. The adjusted sign result is positive for three. On this panel the Dirichlet comparator has slightly lower mean loss than the integrated rule for all four. Our construction therefore provides a tractable way to study selection, with no empirical case here for replacing every bootstrap.

A control using only single-column splits has the best observed first-configuration mean loss. This was an ablation. The primary method remains CornerBoost. The failure on oiltemp motivates a separate test of how well a splitting condition learned from one time period transfers to the next. Choosing between axes and interactions on these external rows would invalidate a confirmatory comparison.

### What the theory establishes

With three candidates, two perturbation laws that agree in the mean and covariance of every validation loss can induce nearly disjoint winner distributions. Two candidates cannot yield this limiting behavior for the matched Dirichlet family. The construction relies on shrinking gaps. The validation bound and the attribution radius are conditional on fitted candidates and fixed stopping times.

### What remains open

These are binary problems with finite numerical inputs and relatively small training sets. The largest training split contains 22,531 rows. The study does not settle multiclass prediction, regression, native categorical handling, missing data or scaling to millions of training rows. More extensive tuning and independent task selection could alter the ranking. A wider literature review and independent replication would be needed to assess priority and publication readiness.

## Earlier work and replication

### Validation and model averaging

[Lacoste et al. Agnostic Bayesian learning of ensembles.](https://proceedings.mlr.press/v32/lacoste14.html)

[Rubin. The Bayesian bootstrap.](https://people.eecs.berkeley.edu/~jordan/sail/readings/rubin.pdf#page=2)

[Yao et al. Stacking and bootstrap stabilization of model averaging.](https://arxiv.org/abs/1704.02030)

[Heskes. Selecting weighting factors in logarithmic opinion pools.](https://papers.neurips.cc/paper/1413-selecting-weighting-factors-in-logarithmic-opinion-pools.pdf#page=1)

[Bertsimas and Popescu. Probability inequalities under moment constraints.](https://epubs.siam.org/doi/abs/10.1137/S1052623403430610)

### Tree models and explanations

[Hornung and Boulesteix. Interaction Forests.](https://doi.org/10.5282/UBM%2FEPUB.75269)

[Agarwal et al. Hierarchical shrinkage and orthogonal stumps.](https://proceedings.mlr.press/v162/agarwal22b.html)

[Lundberg, Erion and Lee. Individualized attribution for tree ensembles.](https://arxiv.org/abs/1802.03888)

[Covert, Lundberg and Lee. Explaining by removing.](https://jmlr.org/papers/v22/20-1316.html)

[Laberge et al. Consensus on attributions in a Rashomon set.](https://www.jmlr.org/papers/v24/23-0149.html)

### Replication

The standard-library verifier checks protocol and decision hashes, archived records, analytical examples, twelve tables, both interactive pages and the numerical tables of both manuscripts. Refitting requires separate access to the data. The release includes the estimator, tests, validation paths, external records and reproducible reports.

[Study 251. Relationship to previous work.](https://github.com/AdamCage/BoostPaths/blob/v0.82.0/research/corner251/related.md)

[Study 251. Replication instructions.](https://github.com/AdamCage/BoostPaths/blob/v0.82.0/research/corner251/reproduce.md)

[Study 251. Archived release.](https://github.com/AdamCage/BoostPaths/releases/tag/v0.82.0)
