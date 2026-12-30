# 252. CycleBoost and the price of changing a joint label pattern

[Estimator](../../src/boostpaths/cycle_paths/model.py) · [Level search and game](../../src/boostpaths/cycle_paths/kernel.py) · [Controls](search.py)

## What is being protected?

[Hornung and Boulesteix, §3.2.4 and Figure 1](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=9) already use corner and diagonal splits on two thresholded fields. [Study 249](../shared249/plan.md) already searches for a common replacement of a shared axis. CycleBoost takes the nominal winner of that search and asks whether its improvement over the chosen axis survives a specific redistribution of labels across parents at this level. The same candidate and the same jumps must work for every allowed redistribution.

Fix a parent and its two bits $A,B$. The numbers of positives in the four cells can change only by $s(1,-1,-1,1)$ if both sets of one-bit positive counts are fixed. Each unit changes four labels. Cell sizes and available positives give integer lower and upper bounds on $s$. An empty cell blocks all moves. [Rapallo and Yoshida, Theorem 3](https://arxiv.org/pdf/0905.4841#page=15) prove connectivity by such moves for much more general bounded tables with positive cell capacities. [Study 235](../conditional235/theory.md) used the same one-dimensional family for two bits in a conditional test. Here there is no null distribution or significance level.

**A close statistical precedent** is [Razaviyayn, Farnia and Tse, §2, equation (1)](https://papers.nips.cc/paper_files/paper/2015/file/f4a4da9aa7eadfd23c7bdb7cf57b3112-Paper.pdf#page=3). Their minimax classification problem allows joint distributions matching specified pairwise marginals. For $(A,B,Y)$ these are precisely the three tables preserved here, including the fixed feature table. CycleBoost bounds the number of moves from the observed counts, shares that budget across parents, and optimizes the quadratic improvement of a specific split. Related games include [Balsubramani and Freund, §1.3](https://proceedings.neurips.cc/paper/2016/file/eaa52f3366768bca401dca9ea5b181dd-Paper.pdf#page=2) on labels constrained by ensemble predictions and [Mazuelas and Álvarez, equations (4)–(5)](https://proceedings.neurips.cc/paper_files/paper/2025/file/b52b07a239a7afa155ca25cf17a55074-Paper-Conference.pdf#page=4) on worst-case classification error under uncertainty in base-rule moments. [Kouw and Loog, §2.5](https://arxiv.org/pdf/1706.08082#page=8) and [study 247](../guarded247/related.md) already consider pessimistic improvements relative to fixed predictors.

## Which calculations have established precedents?

Condition on the routes, logits, curvatures, and proposed bits and mask. The centered gradient sum $z_i$ of parent $i$ changes by $k_i s_i$, where $k_i$ is the signed sum of the mask against the checkerboard. Its magnitude is one for a corner and two for XOR. The competing axis has coefficient zero. Its score stays fixed even if the preferred axis in a fresh search would change.

* At fixed jumps $b_i$, the adverse reduction in twice the gain is twice the sum of the largest $K$ available costs $|k_i b_i|$, repeated up to the directional cell capacity. This is budgeted protection as in [Bertsimas and Sim, Proposition 1](https://web.mit.edu/~dbertsim/www/papers/melvyn/The-Price-Of-Robustness-OR52.pdf#page=3). With one unit available in either direction per parent it gives an ordered weighted absolute-value penalty on the scaled jumps [Zeng and Figueiredo, equation (1)](https://arxiv.org/pdf/1409.4271#page=2). Asymmetric capacities can make the penalty depend on sign.
* In each orthant the integer box intersected with the budget has integral vertices for integer $K$. With two fractional coordinates one can perturb in opposite magnitude directions, and a single fractional coordinate cannot exhaust an integer budget. Thus the continuous set is the convex hull. Linear minimization at fixed jumps is exact. [Sion's minimax theorem and corollary](https://msp.org/pjm/1958/8-1/pjm-v8-n1-p14-p.pdf#page=5) then allow exchanging the continuous optimizations.
* Write $d_i>0$ for ridge plus split curvature, $w_i=k_i^2/d_i$ and $r_i=|z_i/k_i|$ for nonzero $k_i$. The adversary minimizes $\sum_i w_i(t_i-r_i)^2$ over adverse magnitudes $0\le t_i\le C_i$ with $\sum_i t_i\le K$. Here $C_i$ is the available adverse capacity. The clipped solution $t_i=\min(C_i,\max(0,r_i-\tau/w_i))$ is classical continuous quadratic knapsack [Kiwiel, §2 and Fact 2.1](https://rcin.org.pl/Content/139441/PDF/RB-2002-77.pdf#page=4). The robust jump is $b_i=(z_i+k_i s_i)/d_i$. Its scaled magnitude $|k_i b_i|$ equals the common threshold on interior coordinates. The implementation uses numerical bisection.

## Moving before refitting

Let $\Delta$ be the minimum after restricting the last quadratic problem to integers minus its continuous minimum. This different order of play lets the learner refit after seeing one integer move vector. Moving outside the adverse direction can only increase the cost, so the same one-sided boxes apply. A useful budget-sensitive comparison follows directly from [Gandhi et al., properties P1–P2](https://www.cs.umd.edu/~srin/PDF/2006/depround-jou.pdf#page=1). Apply their rounding on a star to the fractional parts $f_i$ of the continuous allocation. Each coordinate keeps its expectation and the rounded total stays within budget. The expected increase of the quadratic equals the sum of weighted rounding variances. Consequently

$$
0\le\Delta\le\sum_i w_i f_i(1-f_i)
\le \max_{0\le x_i\le1,\ \sum_i x_i\le K}\sum_i w_i x_i(1-x_i).
$$

The final bound is sharp for the quadratic family at every integer budget. Take all $r_i=1/2$ and $C_i\ge1$. Zero minimizes the integer objective, and completing the square gives equality in the last bound. A concrete XOR example uses equal cell sizes within a parent, constant logits and positive counts $(1,0,0,1)$ in address order. Then $z_i=-1$, $k_i=-2$ and a unit move toward zero is available. These are examples for the fixed game, independent of any nomination fee.

For $m$ equal weights $w$ the bound is $w q(1-q/m)$ with $q=\min(K,m/2)$. When the continuous solution spends the entire integer budget, $\sum_i f_i$ is integral. For odd $m$, Cauchy–Schwarz then subtracts at least $1/(4\sum_i 1/w_i)$ from $\sum_i w_i/4$. The corresponding equal-weight constant $\lfloor m^2/4\rfloor/m$ already appears as the squared covering radius of $A_{m-1}$ in [Conway and Sloane, §4](https://link.springer.com/content/pdf/10.1007/BF02293039.pdf#page=9) and in probability quantization after rescaling [Reznik, Proposition 2, equation (17)](https://reznik.org/papers/DCC11_quantization_of_distributions.pdf#page=5). With spare budget the subtraction for an odd number of parents need not hold.

## Empirical scope

For fixed predictions there is also a simple check in the original loss. Let $D_y$ denote the summed logistic loss of the axis update minus that of the pair update, both applied at rate $\nu$ to the same current logits. Keep the jumps fixed. The identity $\ell(f,y)=\log(1+\exp f)-yf$ gives

$$
D_{\tilde y}-D_y=\nu\sum_i k_i b_i s_i .
$$

Thus the same adverse ordering gives the exact worst *change* in this loss difference. Its sign after the change also depends on the nominal logistic difference. The implementation uses the quadratic gate.

The substantive question is whether coupling this particular margin-preserving game to a shared split improves predictions. The nominal rule, a higher fixed fee, a veto alone, protected jumps alone, and a fixed one-move budget help distinguish mechanisms. The guarantee concerns the selected proposal against its fixed anchor in one quadratic step. It covers neither re-running the search after relabeling nor later tree growth. A corner or XOR may also benefit from main effects. Passing the gate cannot establish a pure statistical interaction. The curvature-based budget is a sensitivity setting. These precedents leave no basis for a priority claim about the individual ingredients.
