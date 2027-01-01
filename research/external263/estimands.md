# 263. What the external comparison measures

The object of transfer is a fixed **learning procedure**. Each source supplies its own
training data and validation data. The question is whether the WeaveBoost procedure
from [262](../weave262/plan.md) transfers to nine newly assembled tasks when compared
with the three calibrated library procedures. The panel was selected for availability,
provenance and feasibility. It has no sampling weights for a wider population of
tabular problems. Its average describes these nine tasks.

## What is held out

For six tasks, three outer folds cover each observation once as a test case.
Splitting keeps connected components of the linkage keys and identical raw predictor
profiles intact. A component can contain several patients with identical demographics,
or several projects linked by species or site. Its purpose is to keep roles disjoint.
The evaluation weight still belongs to each underlying patient or project.
This tests transfer across the observed links. Undiscovered links can remain.
Overlapping training sets make fold results dependent.

The other three tasks each use one later test period. Both Toronto tasks use
quarters 1–2 of 2024 for training, 3 for validation and 4 for testing. Days stay
intact within validation. Gas uses series 1–6, 7–8 and 9–10 respectively.
For Gas, the two complementary halves for stopping and calibration can each
include measurements from both validation series. Only the outer roles enforce
chronology by series. There is one future horizon per task. Repeated stations,
programs or apparatus are part of the task. TTC conditions on registered incidents,
Shelter on recorded program-days, and Gas on measurements from the same sensor system.
These designs cannot establish transfer to new cities, service programs or devices.

## Per-fold targets

Let $f_i$ be a held-out logit, $p_i=\operatorname{sigmoid}(f_i)$, and
$y_i\in\{0,1\}$. Define $\ell_i=\log(1+\exp((1-2y_i)f_i))$ in nats and
$b_i=(y_i-p_i)^2$. Choose a scoring unit uniformly, then one of its rows
uniformly. If unit $g$ contains $n_g$ test rows, assign $w_i=1/n_g$ to each.
For a fold with $U$ units,

$$
L=\frac{1}{U}\sum_i w_i\ell_i,\qquad
B=\frac{1}{U}\sum_i w_i b_i,\qquad U=\sum_i w_i .
$$

| Source | Primary scoring unit | Rows within a unit |
|---|---|---|
| CirCor | linked patient | visits, possibly with different outcomes |
| Parkinson | participant | recordings |
| Mice | animal | protein measurements |
| Musk | molecule | conformations with a shared molecule label |
| ICU | record | one stay |
| Translocation | project | one response |
| TTC | incident | one consolidated incident |
| Shelter | program-day | one record |
| Gas | measurement | one record |

These are evaluation weights. Fitting, early stopping and calibration keep their
original objectives. The [data files](data.py) store distinct day or series IDs
for the temporal diagnostics. On those three tasks the **score** field
<code>units</code> counts rows even though the source metadata count distinct blocks.
The [fold scorer](units.py) also provides ordinary row-weighted metrics. The
[262](../weave262/plan.md) sensitivity analysis uses these and weights folds
equally. A molecule with many conformations can then receive substantial weight.

Fold ROC AUC uses the same $w_i$. Each positive-negative pair has weight $w_iw_j$,
with credit 1 for $f_i>f_j$, 1/2 for equality and 0 otherwise. Divide by the total
weight of all such pairs. If a CirCor patient has discordant visits, a pair may
come from that patient. Both classes are required in each test fold.

For Mice, Parkinson and Musk a second target allows all measurements of an entity
to be available together. If $y$ is constant within each entity, evaluate

$$
L_{\rm pooled}=-\frac{1}{U}\sum_g
  \log\left(\frac{1}{n_g}\sum_{i\in g}\exp(-\ell_i)\right).
$$

This is the loss of the arithmetic mean probability for the shared label.
Convexity of $-\log$ gives $L_{\rm pooled}\le L$ for each model, so a smaller
pooled value alone says nothing about relative performance. For Musk this
pooling rule is a diagnostic for weak labels. It does not stipulate a physical
mechanism for molecular activity. For the temporal tasks, a further diagnostic
averages the mean row loss of each test day (Toronto) or series (Gas) equally.
The two Gas series losses are also available individually.

## Across folds and sources

Within source $s$, average the primary fold losses and Brier scores with weights
$U_{sj}/\sum_j U_{sj}$. This gives the same answer as scoring all held-out units
once. Use the same weights for the fold AUCs. This avoids comparing ranks of
scores produced by different fits. A pooled ranking of all held-out rows would
answer a different question. Average the nine source summaries equally. The
21 splits, thousands of records and repeated fits never increase the number of
source votes.

For explanations, each fold receives equal weight within a source. All four
primary methods share 32 test queries from [263](units.py) and eight training
references from [259](../relay259/games.py). Query selection is independent of labels
given the fold. For the four repeated-measurement tasks, randomize rows within
an entity, then draw one row from every available entity in random entity order
before drawing second rows, and continue until 32 distinct rows are selected.
With 24 equally sized mouse groups, all 24 appear and eight appear twice.
For other tasks use a row permutation. Reference sampling retains the original
row distribution.

The common game enumerates coalitions up to ten fields and otherwise uses four
sampled orders and their reversals per query and reference. Exact WeaveBoost
values provide a separate check. Reconstruction alone cannot certify individual
sampled credits. The 90% absolute-mass fraction and signed top-three stability
under baseline-preserving transfers of up to 10% of reference mass describe
this finite design. They have sampling variability and do not measure human
understanding. Fields are the inputs to the learner before internal encoding.
In Toronto, day of year and weekday are separate inputs. Hybrid rows can violate
calendar constraints, and the same issue arises for other dependent fields.

## Paired decisions and dependence

For each calibrated library $m$ let $d_{sm}=L_{s,\rm weave}-L_{s,m}$. Negative
values favor WeaveBoost. Differences with magnitude at most $10^{-12}$ are ties
for the sign test. The mean difference uses all nine values. Among $n$ non-ties
let $w$ be the number of wins. Under independent fair signs conditional on which
tasks are non-tied, the exact two-sided probability is

$$
p=\min\left(1,\;2^{1-n}\sum_{r=0}^{\min(w,n-w)}\binom nr\right).
$$

If $n=0$, take $p=1$. This tests directional balance. The mean separately
captures magnitudes. Holm adjustment over the three library contrasts uses
the running maximum of $3p_{(1)},2p_{(2)},p_{(3)}$, capped at 1 in sorted order.
The comparisons can be dependent across libraries. The fair independent sign
assumption across sources remains substantive.

The joint criterion requires a negative mean, at least five wins and adjusted
$p\le0.05$ against each library, together with a no-larger mean 90% fraction
and no-lower mean signed stability. The explanation requirements are empirical
inequalities without a noninferiority confidence bound. With nine non-ties,
9, 8 and 7 wins give raw probabilities 0.00390625, 0.0390625 and 0.1796875.
Passing Holm in the favorable direction requires two unanimous comparisons
and at least eight wins in the third. Failure to pass cannot establish equality.

Toronto outcomes may share calendar shocks. In a sensitivity analysis replace
the two city differences by their arithmetic mean **before** assigning a sign
and give the resulting eight sources equal weight. Seven of eight wins then
give $p=0.0703125$ before adjustment. This grouping addresses one plausible
dependence and leaves other possible dependencies unresolved. Inspecting
temporal versus grouped tasks and deleting one or two sources at a time,
including removal of both Toronto tasks, assesses the influence of particular
choices. These analyses are descriptive.
They cannot replace the primary criterion or supply further independent
replications. The selected panel, small number of votes and limited future
periods constrain any general claim about tabular prediction.
