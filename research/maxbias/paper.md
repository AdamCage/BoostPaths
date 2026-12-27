# Correcting the Maximum of Centered Split Scores in Small-Sample Gradient Boosting

*Research manuscript draft · [Prospective protocol](https://github.com/AdamCage/BoostPaths/commit/f5963bb645d4238a96c609aa1c60f3df52a30830) · [Frozen implementation](https://github.com/AdamCage/BoostPaths/commit/dc0378802ba2ba96e6cd270e6bb0b39e4930a5d8) · [Reproduction](reproduce.md)*

## Abstract

A split score can have zero mean under a permutation null and still be positive on average after maximizing over candidates. We estimate the residual selection bias by jointly permuting gradients within the current parent cells of a symmetric tree. The estimate determines how strongly deeper Newton predictions shrink toward shorter tree prefixes. We derive an exact local centering identity, distinguish two sources of bias along an adaptive path, and test whether the correction improves predictive risk. Across 12 public classification tasks with 128 training labels, the difference in calibrated log loss was +0.00129 against candidate-wise centering and −0.00448 against internally tuned CatBoost. Both multiplicity-adjusted intervals included zero. Under independent noise the corrected root score was near zero at initialization and became negative late in training. In an exploratory simulation with a pure interaction, assigning weights to their original tree positions outperformed randomly reassigning them. These results constrain the use of local permutation corrections as regularizers for small-sample boosting.

## 1. Introduction

Consider a learner that scores a small collection of random splits. Even if every score is calibrated for its individual null distribution, the winning score also reflects the size and dependence structure of the collection. This matters when many thresholds are equivalent on a small training set. A duplicated split creates no new search opportunity. Two distinct splits with identical marginal null distributions can create a substantial one.

[Jensen and Cohen](https://paulrcohen.github.io/papers/MultipleCompariosns-2000.pdf) discuss randomization procedures that repeat the maximization. [Lunde et al.](https://arxiv.org/abs/2008.05926) estimate the optimism of tree search in gradient boosting. [Zhang et al.](https://www.ijcai.org/proceedings/2023/0515.pdf) separate sources of split-gain bias, while [Durst et al.](https://arxiv.org/abs/2612.38959) study selection among correlated competitors in random forests. These works motivate a narrower question. Does subtracting the joint permutation expectation from a maximum of already centered scores yield a useful amount of shrinkage for a boosted tree?

Our experiment separates the contribution of the maximum correction from thresholding a single centered score and from distributing the same planned shrinkage weights across trees at random. We also evaluate a failure of exchangeability over the boosting path.

## 2. Split selection and prediction

For a fixed parent partition let $g_i=\sigma(F_i)-y_i$. Each candidate $j$ applies one feature-threshold pair to all parents. Only candidates that increase the number of occupied cells are eligible. Let $G_c$ and $n_c$ be the gradient sum and size of child c. The fixed-budget baseline FB selects the maximum of

$$
T_j(g)=S_j(g)-\mathbb E_\pi S_j(\pi g),\qquad S_j(g)=\sum_c \frac{G_c^2}{n_c+2},
$$

where $\pi$ permutes observations independently within each parent. For a child of size d in a parent of size n, mean m and population variance v, the permuted gradient sum has second moment $d^2m^2+d(n-d)v/(n-1)$, with zero variance for singleton parents. Thus the individual corrections are analytic.

Write $M=\max_j T_j$ and $b=\mathbb E_\pi M(\pi g)$. For two candidates $b=\tfrac12\mathbb E_\pi|T_1-T_2|$. For any number of candidates k we use the average of eight independent draws of

$$
V(\pi g)=M(\pi g)-k^{-1}\sum_jT_j(\pi g).
$$

Each draw uses a shared permutation across candidates. By linearity and centering, V is nonnegative and its expectation is b. The estimator has conditional variance $\mathrm{Var}_\pi(V)/8$. Duplicate proposals leave b unchanged but can alter that variance. For one parent with two gradients of +0.5 and two of −0.5, two distinct balanced splits give $b=1/6$, whereas two copies give zero. Independent permutations across the two candidates give $1/9$ in both examples. [Exact enumeration](orbit.md) also illustrates why a positive corrected score is not a significance test.

Subtracting a common estimate preserves the selected split. We use the corrected score to set $\alpha_d=(1-\hat b_d/M_d)_+$ if $M_d>10^{-12}$ and zero otherwise. For positive M this is the minimizer over $[0,1]$ of $M(1-\alpha)^2/2+\hat b\alpha$. The loss in this scalar decision problem is a design choice. We do not assume that it estimates out-of-sample risk.

At each depth d compute the vector of Newton predictions $w_d$, with value $-G_c/(1+\sum_{i\in c}p_i(1-p_i))$ in cell c. Set $u_0=w_0$ and $u_d=(1-\alpha_d)u_{d-1}+\alpha_dw_d$. We grow deeper levels even if an earlier weight is zero. This permits interaction effects to enter the tree after a weak marginal split. The final update is a convex combination of prefix predictions. Every nonzero component has a negative directional derivative. For learning rate 0.04 and at most 128 observations, the logistic curvature bound $1/4$ guarantees descent for any mixture containing a nonzero component. Prediction uses one leaf lookup per tree after the shared tests.

### 2.1. Conditional validity

Two expectations must be distinguished. The fresh permutations estimate b without bias conditional on the observed gradients, even on an adaptive path. In contrast, the observed M has conditional expectation b only under a suitable distribution of the actual gradients. If P is their conditional law on the orbit and U its uniform counterpart, the mean corrected score is $\sum_x(P(x)-U(x))M(x)$. Its absolute value is bounded by the range of M on the orbit times the total variation distance. Under the global null at the first root, label exchangeability conditional on class counts suffices. Past splits and updates can break this symmetry.

For any predictable bounded weights $a_t$, the Monte Carlo errors $D_t=\hat b_t-b_t$ obey $\mathbb E(\sum_t a_tD_t)^2=\sum_t\mathbb E[a_t^2\mathrm{Var}_{U_t}(V_t)]/8$. This follows by conditioning cross terms on the history immediately before each fresh permutation batch. It controls noise in estimating b along visited states. It provides no bound on the discrepancy between P and U. Moreover, clipping makes the expected retention weight at least as large as the weight computed with exact b. The [mathematical supplement](theory.md) gives proofs and a one-tree perturbation bound.

## 3. Evaluation

We publicly committed the protocol, task definitions and baseline grids, followed by the training code before fitting the comparison models. This is a timestamped repository protocol without independent registration. We selected 12 UCI sources absent from the project's public development registry. The [source inventory](novel.md) records filtering, duplicates, class definitions, target transformations, feature encoding and provenance. The tasks include binarized multiclass and regression problems. Six random orderings per source used the first 128 observations for training and the rest for testing. A secondary analysis retained the first 64 observations with the same test sets.

FB and Max averaged the logits of three paths of 512 trees. Each level considered three random feature-threshold pairs at depth up to three. On all-binary training matrices this inherited profile used 12 proposals and depth up to seven. We also fixed depth and budget at three across tasks. Gate retained an entire prefix whenever its centered maximum was positive. Shuffle permuted the Max weights across trees within each path and level, including zeros for unselected levels. It preserved the planned weight distribution. The resulting trees could visit different levels.

All tree methods shared three stratified internal folds for regularized affine calibration and were subsequently refitted on the entire training set. We included default [CatBoost](https://arxiv.org/abs/1706.09516), CatBoost selected from four configurations, four configurations of randomized-threshold LightGBM, and Extra Trees. Selection minimized out-of-fold log loss before calibration. [TabPFN-3.5](https://arxiv.org/abs/2609.17895) provided a separate pretrained reference using four ensemble members and its original probability estimates. We matched labels and splits, with unequal computational costs.

We averaged split differences within each source, then weighted sources equally. The two primary comparisons on 128 labels used paired 97.5% t intervals, with a Bonferroni family level of 5%. Our decision rule required an improvement of at least 0.003, an upper interval endpoint below zero and at most one loss increase exceeding 0.01 per comparison. Additional comparisons are descriptive.

## 4. Results

| Method | Raw log loss, 64 | Calibrated, 64 | Raw log loss, 128 | Calibrated, 128 |
|---|---:|---:|---:|---:|
| FB | 0.38260 | 0.36081 | 0.33434 | 0.32218 |
| Max | 0.36607 | 0.36165 | 0.32960 | 0.32347 |
| Gate | 0.37734 | 0.36001 | 0.33086 | 0.32158 |
| Shuffle | 0.37020 | 0.36281 | 0.33522 | 0.32626 |
| CatBoost | 0.37893 | 0.37128 | 0.33516 | 0.32968 |
| Tuned CatBoost | 0.37774 | 0.37455 | 0.33160 | 0.32795 |
| Tuned LightGBM | 0.38831 | 0.37614 | 0.33605 | 0.32973 |
| Extra Trees | 0.40202 | 0.37638 | 0.36709 | 0.34177 |
| TabPFN-3.5 | 0.34001 | — | 0.29096 | — |

![Source-wise effects and paired intervals](paired.png)

Max minus FB was +0.00129 [−0.00844, +0.01103]. Max won on six sources and lost by more than 0.01 on four. Against tuned CatBoost the difference was −0.00448 [−0.01430, +0.00535], with seven wins and one large loss. The sign-flip p-values under symmetry were 0.735 and 0.262. Neither comparison met the decision rule. Max also failed to outperform Gate on average. Its raw loss advantage over FB at 128 labels reversed when the only all-binary source was omitted. The raw comparison favored TabPFN-3.5 over Max by 0.03864 on average.

### 4.1. Mechanism

We generated 64 independent histories per signal law with 12 standard normal features, 128 observed labels and 2,048 independent evaluation points. At the first root under noise, the mean corrected score was −0.0080 [−0.0737, +0.0576]. Over trees 385–512 it fell to −0.1548 [−0.1609, −0.1487]. This discrepancy is inconsistent with treating all later root gradients as exchangeable under the original null.

![Root-score drift and the role of calibration](mechanism.png)

In a post hoc simulation, calibration reduced the raw Max advantage over FB under noise from 0.05551 to approximately zero. Under an interaction-only logistic model, Max improved on Shuffle by 0.02175 [0.01904, 0.02447] after calibration. Shuffle performed better by 0.00206 under a linear logit. These differences motivate a separate test of whether state-specific shrinkage preserves interaction signals. They do not establish an effect on an unseen population of tasks.

## 5. Limitations and conclusion

Only twelve additional sources were studied. Public data may overlap pretraining corpora. Row-wise splits can retain dependence through writers, schools, mirrored designs or related material formulations. Equal task weights do not remove shared provenance. The historical profile for binary features was selected on development data. The median wall time for Max on the 128-label tasks was about 1.14 seconds per calibrated fit and prediction, versus 0.05 for FB in a concurrent run. The comparison was not designed as a speed benchmark.

Joint permutation centering has a precise local target. Its predictive value depends on how that target changes after adaptive fitting and how much calibration already corrects. The present comparison does not support replacing FB. A follow-up should compare state-specific shrinkage with a matched schedule under progressively stronger interaction signals and independently measured changes in the null law.
