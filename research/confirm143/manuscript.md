# Can a boosted decision table ensemble improve log loss while preserving attribution quality?

**Empirical working paper** · [Study plan](plan.md) · [Frozen protocol](../../results/143/protocol.json) · [Interactive results](../../results/143/Benchmark.html) · [Arithmetic verification](check_bench.py)

## Abstract

We tested whether one fixed classifier, ConcentratedTableBoost, could outperform three tuned boosting libraries on binary log loss while meeting nine noninferiority requirements for local explanations. We evaluated predictions and explanations from the same fits on 34 previously unused public data sources. Mean log loss was lower than LightGBM by 0.00801 and XGBoost by 0.00733. Against CatBoost, the estimated difference was +0.00019 with a 98.33% paired interval of [−0.00327, +0.00365]. All nine explanation comparisons met the prespecified three-percentage-point margin. **The joint criterion failed.** Results were sensitive to which sources were included and how linked observations were split for validation. The explanation results concern measurable properties of grouped logit attributions. Human comprehension remains untested.

## 1. Motivation and method

Ensembling and configuration selection affect tabular comparisons, as illustrated by [Salinas and Erickson, 2024](https://proceedings.mlr.press/v256/salinas24a.html). An additional complication arises when predictive performance and interpretability are both objectives. Selecting a different ensemble for each objective can give a misleading account of the deployed predictor. We therefore required one fitted model to satisfy both sets of conditions.

The [classifier](../../src/boostpaths/concentrated.py) averages logits from three fits. Each combines six boosting trajectories. In one trajectory, [adaptive tables](../../src/boostpaths/adaptive_split.py) nominate axis and multivariate tests by centered Newton contrasts on one block of rows and compare them on a second block. Validation losses under 16 pairs of opposite, balanced perturbations of row weights determine path weights and a median stopping horizon per path. The selected trajectories are refitted on all outer training rows.

A final step modifies the table values. On up to 256 training rows, compute Shapley contributions to each fit's logit relative to its first path's training center. Center each field's contributions across rows, average them across fits, and let $A_g$ be the resulting root mean square for field $g$. If $S$ is the root mean square of the $A_g$ across fields, set retention to $\min(1,A_g/(0.65S))$, retaining every field when $S$ is negligible. Each test receives the lowest retention among its fields. For a common threshold varying uniformly from zero to one, average table outputs over training rows matching the surviving tests, then integrate these averages over thresholds. The [operator specification](../concentrate139/method.md) covers empty cells and unchanged additive corrections.

[Agarwal et al., 2022](https://proceedings.mlr.press/v162/agarwal22b.html) shrink tree predictions toward ancestor means using node counts. [Erion et al., 2021](https://www.nature.com/articles/s42256-021-00343-w) incorporate attribution preferences into neural training. Here the fitted attributions determine which tests define each coarser partition. On [20 development tasks](../../results/142/combined.csv), this operation reduced the mean fraction of fields explaining 90% of attribution mass from 55.59% to 50.11%, while log loss increased by 0.000374. We excluded those tasks from the main study. The new comparison evaluates the full procedure and cannot isolate the effect of this step.

## 2. Design and decision rule

Two manually curated [source lists A](sources_a.md) and [B](sources_b.md) contributed 17 tasks each, totaling 126,889 observations across datasets of 698–10,000 rows. The panel includes observed events and cross-sectional classifications. We froze the model, tasks, input hashes, splits and analysis locally before fitting. There was no external timestamp.

Each task had three outer splits and two runs per split. Each run averaged three logit predictors, each trained with six candidate trajectories, a 768-round cap and patience of 50. This produced 816 evaluated ensembles and 2,448 component fits. [CatBoost](https://papers.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html), [LightGBM](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) and [XGBoost](https://arxiv.org/abs/1603.02754) used [fixed configuration grids](../search083/run.py) and [exponential weighting of unperturbed validation losses](../../src/boostpaths/pathcontrast.py). All methods shared inner splits and numeric matrices, with categorical indicators learned on outer training rows. Only the proposed method used the field map during fitting. Equal trajectory counts allowed unequal computation.

Outer splits kept identical predictor profiles and specified linked groups together. Inner splits in the main study grouped identical profiles only. We averaged natural-log loss over runs and splits within task, then weighted tasks equally. For each competitor we required both the upper endpoint of a two-sided paired Student interval at $1-0.05/3$ and every mean after omitting one task to be negative.

Following the distinction between [Shapley games](https://proceedings.mlr.press/v119/sundararajan20b.html), we fixed the output scale, reference rows and players. Each player comprised all columns of one source field. The [common estimator](../external101/run.py) averaged marginal logit contributions over four training references, each with four random orders and their reversals, on the first 32 test rows per split. Methods and runs shared these draws.

* **Concentration** measured the smallest fraction of fields carrying 90% of absolute attribution mass. Zero mass incurred the maximum fraction.
* **Stability** measured the overlap of the two runs' three largest absolute contributions by field identity, divided by three. Empty positions earned no credit.
* **Masking** measured how often replacing the leading three fields changed the logit more in absolute value than replacing a random triple. We used four separate training rows for replacement, 16 random triples and half credit for ties.

We oriented paired differences toward harm, positive for larger field fractions or lower stability or masking scores. Each one-sided bound $\bar d+t_{n-1,1-0.05/9}s_d/\sqrt n$ had to fall below 0.03. The [joint decision](stats.py) required all three predictive and nine attribution comparisons, complete coverage and logit reconstruction within $10^{-8}$. Bonferroni adjustments were separate within families. Intervals assume sufficiently independent task differences and a suitable Student approximation. The manually selected panel limits population inference.

## 3. Main results

| Method | Log loss ↓ | Mean rank ↓ | ROC AUC ↑ | Fields for 90% ↓ | Stability ↑ | Masking ↑ |
|---|---:|---:|---:|---:|---:|---:|
| ConcentratedTableBoost | 0.517865 | 1.94 | 0.7011 | 59.53% | 92.71% | 63.88% |
| CatBoost | 0.517672 | 2.06 | 0.7046 | 64.32% | 92.26% | 62.02% |
| LightGBM | 0.525872 | 3.09 | 0.6976 | 61.64% | 93.08% | 62.30% |
| XGBoost | 0.525197 | 2.91 | 0.6963 | 62.38% | 93.10% | 62.00% |

| Competitor | Proposed minus competitor loss | 98.33% interval | Wins | Largest mean omitting one task |
|---|---:|---:|---:|---:|
| CatBoost | +0.000193 | [−0.003266, +0.003652] | 19/34 | +0.000636 |
| LightGBM | −0.008007 | [−0.014908, −0.001105] | 25/34 | −0.005752 |
| XGBoost | −0.007332 | [−0.014031, −0.000632] | 26/34 | −0.005063 |

[Task-level results](../../results/143/tasks.csv) explain the discrepancy between ranks and means. Against CatBoost the median difference was −0.000439, yet the loss disadvantage on the 100-mile trail classification alone reached 0.03158. The largest gains over LightGBM and XGBoost both occurred on Great Lakes commercial catch, around 0.082 each. The [paired estimates](../../results/143/predictive.csv) support two predictive comparisons. The CatBoost interval allows both improvements and deterioration.

The [largest attribution upper bound](../../results/143/effects.csv) was 1.919 percentage points for stability against XGBoost. Margins of two, one and zero points would yield nine, seven and six passes respectively. The model's separate exact grouped calculation yielded 59.41% concentration, 92.88% stability and 63.81% masking. Maximum reconstruction error was $2.67\times10^{-14}$ or less. In [394 direct comparisons](../../results/143/coalitions.csv) on the first row and reference with at most ten changed players, column and field attributions agreed with enumeration within $8.0\times10^{-15}$. Reconstruction alone cannot establish permutation accuracy.

[Mean fit CPU time](../../results/143/means.csv) per run was 18.76 seconds for the proposed method, 16.90 for CatBoost, 2.02 for LightGBM and 3.57 for XGBoost. Mean full-test prediction took 0.308 versus 0.022 seconds for CatBoost.

## 4. Sensitivity and interpretation

[Native categories](../../results/146/effects.csv) gave a separate CatBoost comparison on the first split and run of 23 categorical tasks. The proposed method won 17, with mean difference −0.000482 and 97.5% interval [−0.004916, +0.003952]. This control included no attribution comparison.

Two further analyses followed inspection of the main results. Correcting two municipal budget labels affected by floating-point rounding preserved all decisions. Excluding 16 sources flagged in [audit A](audit_a.md) and [audit B](audit_b.md) for issues including rounding, linkage and outcome availability left 18 tasks. [All three loss intervals](../../results/153/predictive.csv) then included zero, while [all nine attribution checks](../../results/153/effects.csv) passed. This restriction changed both panel composition and precision.

On 26 sources with explicit grouping keys, [study 154](../154.md) kept linked components intact in inner validation for all methods. It also replaced the proposed method with ClusterTableBoost, which perturbs whole blocks. Only the [XGBoost loss comparison](../../results/154/predictive.csv) passed, alongside [all nine attribution checks](../../results/154/effects.csv). Because two aspects changed together, the contrast cannot identify the effect of grouping alone.

These are [functional proxies](https://arxiv.org/abs/1702.08608). Stability conditions on shared permutations and references, leaving sensitivity to new draws unresolved. Masking can create implausible combinations and measures response to a particular intervention on inputs, with [known challenges for deletion metrics](https://proceedings.mlr.press/v235/wang24br.html). The three-point margin has no human validation. On this panel, one model met all operational explanation requirements and outperformed two libraries at a higher training cost. Establishing a broader advantage would require new sources, matched compute budgets and evaluation with intended users.

The [training procedure](training.md) documents replay. The [archive](../../results/143/runs.jsonl.gz) stores aggregates and hashes. Running `python -m research.confirm143.check_bench` from the repository root independently reconstructs all four studies' tables from those records.
