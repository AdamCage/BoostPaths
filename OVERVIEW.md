# BoostPaths

[Русская версия](README.md) · [Experiment index](README.md#карта-проекта) · [Training algorithm](research/trajectory-method.md) · [Prior work](research/trajectory-prior-art.md)

BoostPaths studies how tree ensembles build individual predictions. The repository includes Python implementations, frozen experiment plans, data provenance, numerical outputs, figures and checks. The research reports are in Russian.

## 266. BoostPathsClassifier for binary tabular data

[Consolidation](research/266.md) · [API](research/consolidation/API.md) · [Tables](results/consolidation/c01/TABLES.md) · [Reproduction](research/consolidation/REPRODUCE.md) · [Wheel and archive](https://github.com/AdamCage/BoostPaths/releases/tag/v0.96.0)

The standard estimator in boostpaths 0.2.0 uses the six calibrated trajectories and match tables of WeaveBoost 262. It led a comparison of 21 internal procedures at the main CPU budget. The axis control from 252 was selected at a quarter of that budget. Predictions from fixed development decisions matched the public implementation on all 99 folds. The installed wheel averaged 0.528104 log loss across eight new source families. The panel was too small for a general superiority claim.

~~~python
from boostpaths import BoostPathsClassifier

model = BoostPathsClassifier(random_state=42).fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
~~~

## 265. ProfileBoost and the joint choice of splits and table effects

[Technical report](output/pdf/ProfileBoost.pdf) · [Model](src/boostpaths/profile_paths) · [Proofs](research/profile265/theory.md) · [Prior work](research/profile265/related.md) · [Results](results/265/summary.csv) · [Reproduction and API](research/profile265/reproduce.md)

ProfileBoost refits a coefficient on a learned table score for every candidate threshold. The fixed-tree bound quantifies the cost of freezing earlier jumps. Profiling changed 9.75% of decisions relative to a gradient-only adjustment at the same state and beat that strategy on 17 of 23 development tasks. Updating the coefficient after each tree beat ProfileBoost on 16 tasks.

Mean log loss was 0.348055 versus 0.346541 for WeaveBoost, 0.346716 for CatBoost, 0.351717 for LightGBM and 0.357448 for XGBoost. Both criteria failed. Refitting reproduced all 345 score and attribution records.

~~~powershell
python -BS research/profile265/verify.py
~~~

## 264. CohortBoost for repeated observations

[Technical report](output/pdf/CohortBoost.pdf) · [Model](src/boostpaths/cohort_paths) · [Theory](research/cohort264/theory.md) · [Prior work](research/cohort264/related.md) · [Results](results/264/summary.csv) · [Reproduction and API](research/cohort264/reproduce.md)

CohortBoost balances subject weights and adjusts the information in each candidate split for repeated observations. On the nine development tasks from study 263, mean log loss fell from 0.494619 for WeaveBoost to 0.477169. With matched weights, CatBoost reached 0.467280, LightGBM 0.487352 and XGBoost 0.492747. The local adjustment closed 68% of the gap to CatBoost on Mice. Subject weighting accounted for most of the gain on Musk.

CohortBoost had more compact and more stable attributions on average than the three libraries on the four repeated-measurement tasks. Across all nine, CatBoost had more stable leading fields and XGBoost needed a smaller fraction of fields. Both prespecified criteria failed. Refitting reproduced all 96 new scores and 30 new attribution audits.

~~~powershell
python -BS research/cohort264/verify.py
~~~

## 263. WeaveBoost on nine new sources

[Technical report](output/pdf/ExternalTransfer.pdf) · [Scoring units](research/external263/estimands.md) · [Prior work](research/external263/related.md) · [Results](results/263/summary.csv) · [Reproduction](research/external263/reproduce.md)

The fixed WeaveBoost procedure won 2, 5 and 6 of nine tasks against calibrated CatBoost, LightGBM and XGBoost. Mean log loss was 0.494619 versus 0.484663, 0.507903 and 0.508685 respectively. CatBoost won all six comparisons on held-out groups. Both WeaveBoost wins against CatBoost came from the same city and quarter. The joint criterion for predictions and explanations failed.

WeaveBoost needed 34.05% of fields for 90% of attribution mass, versus 47.18% for CatBoost and 33.02% for XGBoost. Refitting reproduced all 210 scores and 84 attribution audits.

~~~powershell
python -BS research/external263/verify.py
~~~

## 262. WeaveBoost lets branches wait and share a jump

[Technical report](output/pdf/WeaveBoost.pdf) · [Estimator](src/boostpaths/weave_paths) · [Proofs](research/weave262/theory.md) · [Prior work](research/weave262/related.md) · [Results](results/262/summary.csv) · [Reproduction and API](research/weave262/reproduce.md)

WeaveBoost lets a branch skip a threshold and rejoin later. In deep trees the learner penalizes the length of the vector of differences between local Newton jumps. Five histogram sums per threshold suffice. The theory gives an exact level optimizer and a bound on false contrast energy for fixed candidates above a specified penalty strength. The tuned ensemble uses a weaker penalty.

Mean log loss on 23 familiar binary tasks was 0.346541 versus 0.346716 for CatBoost, 0.351717 for LightGBM and 0.357448 for XGBoost. WeaveBoost won 12, 19 and 20 tasks respectively. Predictive criteria passed against LightGBM and XGBoost. The lead over CatBoost reverses without Whisky. The joint predictive and explanation criterion remains unmet. Independent refitting reproduced all 276 evaluations.

~~~powershell
python -BS research/weave262/verify.py
~~~

## 261. StrandBoost learns from matches across groups

[Technical report](output/pdf/StrandBoost.pdf) · [Estimator](src/boostpaths/strand_paths) · [Proofs](research/strand261/theory.md) · [Prior work](research/strand261/related.md) · [Results](results/261/summary.csv) · [Reproduction and API](research/strand261/reproduce.md)

StrandBoost won on 14 of 23 development tasks against calibrated CatBoost, 19 against LightGBM and 20 against XGBoost by log loss. The latter two comparisons passed the predictive criterion after Holm adjustment. CatBoost retained the lowest mean loss at 0.346716 versus 0.347114 for StrandBoost. The joint criterion for predictions and explanations failed.

The method estimates shared effects using only matches across groups. Accounting for correlations between partitions reduced the mean number of active tables from 114 to 30 and improved on the diagonal control in 17 tasks. Table and tree contributions give exact raw-field Shapley values. Independent refitting reproduced all 276 new evaluations.

~~~powershell
python -BS research/strand261/verify.py
~~~

## 260. CrestBoost learns where to stop in a fixed ensemble

[Technical report](output/pdf/CrestBoost.pdf) · [Estimator](src/boostpaths/crest_paths) · [Proofs](research/crest260/theory.md) · [Scale analysis](research/crest260/scale.md) · [Prior work](research/crest260/related.md) · [Results](results/260/summary.csv) · [Reproduction and API](research/crest260/reproduce.md)

CrestBoost learns a mixture of early exits based on the rank and number of fields along a tree path. Compiling it into the original trees preserves exact raw-field Shapley values. On 23 development tasks, CrestBoost beat calibrated CatBoost, LightGBM and XGBoost on 8, 16 and 19 tasks by log loss. CatBoost led on average at 0.346716 versus 0.349157 for CrestBoost. The joint criterion for predictions and explanations failed.

On identical trees, adding an explanation penalty worsened log loss on 22 tasks. The net increase in stable signed lists was four out of 2,208 queries using exact attributions. A global scale change accounted for 73% of the decrease in the quadratic tail penalty. Independent refitting reproduced all 690 new scores.

~~~powershell
python -BS research/crest260/verify.py
~~~

## 259. SieveBoost selects categorical corrections across groups

[Technical report](output/pdf/SieveBoost.pdf) · [Estimator](src/boostpaths/sieve_paths) · [Conditional guarantee](research/relay259/theory.md) · [Related work](research/relay259/related.md) · [Results](results/259/summary.csv) · [Reproduction and API](research/relay259/reproduce.md)

SieveBoost optimizes a simultaneous lower bound on log-loss reduction across grouped observations. For fixed scoring inputs, one bound also covers deleting any subset of selected corrections while keeping the remaining weights fixed. The guarantee ends before refitting tables and growing trees.

On 23 development tasks with 331,189 test rows the lowest mean log loss was 0.348233 for SieveBoost. It won 8 tasks against CatBoost, 16 against LightGBM and 19 against XGBoost. Only the XGBoost comparison passed the predictive criterion. CatBoost led on average without Whisky. The joint prediction and explanation criterion failed. Repeated training reproduced all 552 evaluation records.

~~~powershell
python -BS research/relay259/verify.py
~~~

## 258. External validation of LoomBoost on five CARTE tasks

[Report](output/pdf/LoomTransfer.pdf) · [Protocol](research/carte258/plan.md) · [Source audit](research/carte258/audit.md) · [Exact field attributions](research/carte258/native_shap.py) · [Reproduction](research/carte258/reproduce.md)

With native categorical support in every library, LoomBoost won 0 of 5 tasks against CatBoost, 3 against LightGBM and 4 against XGBoost. Its mean log loss was 0.556098 versus 0.545462, 0.552627 and 0.570808. The control without pair features scored 0.544989 but its edge over CatBoost disappeared without Whisky. The joint criterion failed.

Exhaustive enumeration verified LoomBoost's field attributions and provided matched explanations for all three libraries. LoomBoost used fewer fields than CatBoost for 90% of attribution mass but had lower signed ranking stability. Repeated training reproduced all 150 evaluation records.

## 257. LoomBoost and overlapping field penalties

[English report](output/pdf/LoomBoost.pdf) · [Proof](research/loom257/theory.md) · [Prior work](research/loom257/related.md) · [Estimator](src/boostpaths/loom_paths/model.py) · [Field attribution](src/boostpaths/loom_paths/explain.py) · [Replication](research/loom257/reproduce.md)

LoomBoost uses pair frequencies and charges a split to both underlying fields. The sharp sequential guarantee extends to overlapping groups for fixed quadratic offers. A four-way traversal computes exact Shapley values for the original fields.

On the fourth repeat of 18 familiar binary tasks, LoomBoost beat XGBoost on 15 tasks with Holm-adjusted p = 0.03015. Mean log loss was 0.294060 versus 0.296197 for numeric CatBoost, 0.298257 for LightGBM and 0.298728 for XGBoost. Native CatBoost reached 0.293118. The joint criterion failed. Only five tasks used pairs and their mean effect reversed when Amazon was removed.

~~~powershell
python -BS research/loom257/verify.py
~~~

## 256. OffsetBoost and the cost of sequential decisions

[English report](output/pdf/OffsetBoost.pdf) · [Theory](research/offset256/theory.md) · [Sharp constant](research/offset256/constant.md) · [Literature](research/offset256/related.md) · [Estimator](src/boostpaths/offset_paths/model.py) · [Ensemble](src/boostpaths/offset_paths/ensemble.py) · [Replication](research/offset256/reproduce.md)

OffsetBoost gives weak first offers a positive score, shares one penalty across each original field and its out-of-fold category statistics, and explains the deployed logit by field. On a fixed list of quadratic problems for one field, sequential fitting retains at least **99.0347%** of the retrospective joint gain. A separate [trace audit](results/256/trace.jsonl) checked 7,934 fitted field histories.

Across the third repeat of 18 familiar binary tasks, the six-logit mean achieved log loss 0.295204 versus 0.296896 for numeric CatBoost, 0.298966 for LightGBM and 0.298923 for XGBoost. Native CatBoost reached 0.294092. No [primary loss contrast](results/256/paired.csv) passed the Holm threshold. With the penalty, 40.37% of fields sufficed for 90% of attribution mass. Disabling it raised that share to 42.19% and lowered loss to 0.294997.

~~~powershell
python -BS research/offset256/verify.py
~~~

## 255. EnergyBoost and the cost of field reuse

[English report](output/pdf/EnergyBoost.pdf) · [Theory](research/energy255/theory.md) · [Prior work](research/energy255/related.md) · [Estimator](src/boostpaths/energy_paths/model.py) · [Six-model predictor](src/boostpaths/energy_paths/ensemble.py) · [Paired results](results/255/paired.csv) · [Replication](research/energy255/reproduce.md)

EnergyBoost charges the increase in the norm of past and proposed Newton jumps for an original field. The profile selects a common threshold and scales all eligible jumps on a level. The accompanying proof gives sharp sequential bounds for a fixed list of local quadratic problems.

On the second repeat of 18 binary TabArena tasks, the six-configuration average required 34.61% of fields for 90% of attribution mass, compared with 45.92% for CatBoost. Mean log loss was 0.296078 versus 0.295088 for CatBoost, 0.296833 for LightGBM and 0.297602 for XGBoost. The joint criterion failed. Removing the penalty gave 0.294518. [CatBoost with native categories](results/255/native.csv) reached 0.292530. A separate [retrospective audit](results/255/transfer_summary.csv) covers 78 exposed tasks.

```powershell
python -BS research/energy255/verify.py
```

## 254. ExpressionBoost and node-local arithmetic

[Interactive results](results/254/Review.html) · [Report](research/254.md) · [PDF](output/pdf/ExpressionBoost.pdf) · [Estimator](src/boostpaths/expression_paths/model.py) · [Math](research/expression254/math.md) · [Replication](research/expression254/reproduce.md)

Every parent can choose an axis or build a ratio, nonlinear pair, triple or four-field expression from original numerical inputs. Under a common CPU budget on six previously studied sources, local-4 reached mean log loss 0.293996 against 0.297718 for local axes and 0.296800 for a frozen training-only dictionary. Both pilot continuation criteria passed. Removing one radar split reverses the comparison with the frozen dictionary.

The pair-only variant reached 0.293989. XGBoost using the same dictionary reached 0.288707. The evidence warrants an independent test and leaves the incremental value of higher orders unresolved.

```powershell
python -BS research/expression254/verify.py
```

## 252. CycleBoost and the robustness of pair splits

[18-task comparison](results/252/Review.html) · [Interactive exchange game](results/252/Cycles.html) · [Manuscript](research/gate252/theory.md) · [PDF](output/pdf/CycleBoost.pdf) · [Estimator](src/boostpaths/cycle_paths/model.py) · [Reproduction](research/gate252/reproduce.md)

CycleBoost asks whether a pair split still beats its axis when label exchanges preserve both one-bit tables. A single level-wide minimax problem gives the adoption test and the protected jumps. The manuscript proves a sharp upper bound on the value of refitting after the exchanges.

At one configuration CycleBoost wins **14, 18 and 17** of the 18 binary TabArena tasks against CatBoost, LightGBM and XGBoost by log loss. All three pass Holm adjustment within this family. Averaging all six settings yields nine wins and nine losses against CatBoost. The joint criterion for predictive quality and explanations fails. An incremental gain over the nominal pair learner remains unproven.

```powershell
python -BS research/gate252/verify.py
```

## 251. CornerVote and the stability of validation winners

[31-source comparison](results/251/Review.html) · [Weight transfer demonstration](results/251/Transfer.html) · [Russian report](research/251.md) · [English manuscript](output/pdf/CornerVote.pdf) · [Proofs](research/corner251/theory.md) · [Estimator](src/boostpaths/corner_paths/ensemble.py) · [Replication](research/corner251/reproduce.md)

CornerBoost tests a shared corner against an axis while growing each tree. At one configuration it wins 16, 17 and 21 sources against CatBoost, LightGBM and XGBoost. Both descriptive attribution criteria pass, but the sign tests fail. Under a common CPU ceiling CornerVote trails LightGBM and XGBoost in mean log loss.

Integrating the winner improves on hard selection for CornerBoost on 25 of 31 sources, with mean change -0.000323 and p = 0.00878 after Holm adjustment within twelve comparisons. Uniform logit averaging and a stratified bootstrap both have lower mean loss on this list. The manuscript shows that nearly complete disagreement in winner probabilities is possible even with matched first and second moments of row weights. Three candidates are necessary and sufficient for this limit.

## 250. TemplateBoost and the cost of changing a Boolean split

[Comparison on 25 sources](results/250/Review.html) · [Interactive example](results/250/Geometry.html) · [Manuscript PDF](output/pdf/TemplateBoost.pdf) · [Proof and results](research/common250/theory.md) · [Related work](research/common250/related.md) · [Model](src/boostpaths/common_paths/model.py) · [Reproduction](research/common250/reproduce.md)

A single configuration of the common rule from 249 wins 15, 17 and 18 sources against CatBoost, LightGBM and XGBoost. It has lower mean log loss and meets both explanation requirements in that setting. Under a common CPU limit XGBoost has lower mean loss and greater signed stability. None of the primary sign tests passes the Holm adjustment.

TemplateBoost allows local edits to a shared truth table. At price two it trails the common rule on average. We prove a sharp bound on the number of affine pieces of the fixed-level value function and supply an [exact certificate](research/common250/proof.py). The study includes a native [Interaction Forests comparison](research/common250/forest.md), two search passes and a replay of all 1,410 validation incumbents. Run `python -BS research/common250/verify.py` to check the archived results without source data.

## 249. SharedBoost and a common Boolean split per level

[Explore 22 sources](results/249/Review.html) · [Interactive split selection](results/249/Geometry.html) · [Paper](output/pdf/SharedBoost.pdf) · [Proofs](research/shared249/theory.md) · [Prior work](research/shared249/related.md) · [Estimator](src/boostpaths/shared_paths/model.py) · [Replication](research/shared249/reproduce.md)

With one configuration, the shared-axis estimator wins on 13, 15 and 18 of 22 sources against CatBoost, LightGBM and XGBoost by log loss. Only the last contrast survives Holm adjustment. A common CPU limit gives 11, 12 and 13 wins. Joint performance and explanation criteria fail.

The `common` control can replace an entire level with one corner or XOR rule. Its mean loss of 0.490227 is the lowest in the panel. Its direct comparisons with the libraries are exploratory. We also derive the exact sensitivity of a common search budget to multiplicative changes in measured costs. Verify the archive with `python -BS research/shared249/verify.py`.

## 248. PooledBoost and local exceptions to a shared cut

[Explore the results](results/248/Review.html) · [Interactive example](results/248/Geometry.html) · [Paper](output/pdf/PooledBoost.pdf) · [Derivation](research/pooled248/theory.md) · [Related work](research/pooled248/related.md) · [Estimator](src/boostpaths/pooled_paths/model.py) · [Replication](research/pooled248/reproduce.md)

Each parent may stop, accept a common threshold with a partially pooled Newton jump or pay for a local rule including a two-column interaction. The local alternative bounds the influence of a parent on shared cut selection. The paper derives this bound and the regularization path for a fixed level.

On 18 additional binary tasks the first configuration averaged **0.396739** log loss. CatBoost, LightGBM and XGBoost averaged 0.406399, 0.406131 and 0.408315. The respective win counts were **9, 15 and 16**. The primary criterion failed against CatBoost. Disabling pairs reduced the mean to 0.395577. Signed top-three stability was higher on average, while LightGBM and XGBoost required fewer fields to explain 90% of attribution mass.

Run `python -BS research/pooled248/verify.py` to check the records, summaries, reports and offline pages without raw data.

## 247. GuardBoost and the cost of changing an explanation

[Explore the results](results/247/Review.html) · [Try a mixture](results/247/Triangle.html) · [English manuscript](output/pdf/GuardBoost.pdf) · [Derivations](research/guarded247/theory.md) · [Related work](research/guarded247/related.md) · [Full report](research/247.md) · [Model](src/boostpaths/guarded_paths/model.py) · [Reproduction](research/guarded247/reproduce.md)

The primary single-path replication fails. Flat wins on 20 of 24 sources against LightGBM, 18 against XGBoost and five against CatBoost. A few large losses leave Flat slightly behind XGBoost on mean log loss. CatBoost leads.

GuardBoost pools three stopped paths against paired validation label exchanges. It improves on its first path on 15 sources and ties nine after averaging three splits per source. It regresses on two of 72 individual splits. Uniform logit averaging achieves lower mean loss. GuardBoost retains more signed top-three sets at a fixed background mean but needs more fields for 90 percent of attribution mass than LightGBM and XGBoost.

Run `python -BS research/guarded247/verify.py` to check both records, eleven CSV tables, the additional blocking analysis, two interactive pages and tables in both reports.

## 246. What changes below the first two-field split?

[Explore one prediction](results/246/Relay.html) · [Compare CPU budgets](results/246/Budget.html) · [English manuscript](output/pdf/RelayBoost.pdf) · [Derivations](research/capped246/theory.md) · [Results](research/246.md) · [Model](src/boostpaths/capped_paths/model.py) · [Reproduction](research/capped246/reproduce.md)

At a common CPU cap per task, Flat beats LightGBM on seven of eleven new tasks and XGBoost on eight. CatBoost wins six against Flat and leads on mean test log loss, 0.345327 versus 0.349323. The primary criterion fails. LightGBM has more compact and more stable explanations on the prespecified measures.

Removing the score changes below the first pair worsens ten fitted models. Retraining without pairs gives a much closer result. RelayBoost estimates separate weights for entry and continuation without adding inference decisions. Its mean loss is worse at 0.356837. A joint sensitivity calculation measures when the signed top three can change under recalibration and reference transfers.

The portable model uses 643 trees trained on 1,103,294 inspection records. Both HTML pages run offline. Run `python -BS research/capped246/verify.py` to check the released records, tables, reports and export without raw data.

## 245. The cost of replacing a threshold with a two-field gate

[Try both models](results/245/Explain.html) · [Compare methods](results/245/Angles.html) · [English manuscript](output/pdf/GateAngles.pdf) · [Proofs](research/angle245/theory.md) · [Study](research/245.md) · [Model](src/boostpaths/angle_paths/model.py) · [Reproduction](research/angle245/reproduce.md)

AngleBoost regularizes jumps between children and prices each joint split by its geometry relative to the leading threshold. On Year, SGEMM and Cook its mean test log loss was 0.219700, compared with 0.219961 for LightGBM, 0.220008 for XGBoost and 0.220565 for CatBoost. The primary method beat each library on at least two of these three tasks. CPU budgets differed. Its mean loss on two new tasks exceeded those of LightGBM and XGBoost. On the development panel 43.8% of its signed leading triples survived a 10% reference mass transfer at fixed mean logit, compared with 51.6% for LightGBM.

Flat, the constant-price control, attained the lowest development mean of 0.219321. At the same fixed configuration it beat angular pricing on all three tasks. The manuscript gives a false-selection construction and a [conditional test](src/boostpaths/angle_paths/conditional.py) for additional structure after a binary anchor wins a root search. The test is a separate diagnostic.

## 244. Longer boosting paths and signed Shapley rankings

[Try the SGEMM model](results/244/Select.html) · [Compare paths](results/244/Horizon.html) · [Change reference weights](results/244/Radius.html) · [English draft](output/pdf/FixedBaseline.pdf) · [Proofs](research/horizon244/theory.md) · [Study](research/244.md) · [Model](src/boostpaths/horizon_paths/model.py) · [Reproduction](research/horizon244/reproduce.md)

Raising the round limit from 384 to 1,536 reversed the average lead reported in study 243. On the same three tasks, mean test log loss was 0.219961 for LightGBM, 0.220008 for XGBoost, 0.220565 for CatBoost and 0.220875 for CanopyBoost. Local two-field splits still beat their single-field control on all three. Validation selection of the pair penalty gave 0.220682. The list of trials was fixed, while CPU costs differed.

A [rational certificate](src/boostpaths/horizon_paths/ranking.py) gives the smallest change in capped reference weights that breaks strict signed top-k separation at a fixed mean reference logit. On the main tasks 47.4 percent of Canopy's triples and 51.6 percent of LightGBM's survived every allowed transfer of up to ten percent of reference mass.

## 243. CanopyBoost and sharp bounds for binary splits

[Try the fitted model](results/243/Canopy.html) · [Explore the bound](results/243/Envelope.html) · [English draft](output/pdf/BinarySplits.pdf) · [Proofs](research/canopy243/theory.md) · [Study](research/243.md) · [Model](src/boostpaths/canopy_paths/model.py) · [Reproduction](research/canopy243/reproduce.md)

At each node, a threshold competes with four corners and a diagonal on a two-feature grid. On three new numerical tasks CanopyBoost beat its axis-only control three times and the libraries in eight of nine comparisons. Its mean log loss was 0.220680 against 0.221147 for LightGBM. Removing Year reverses that ordering. On the separate development task Jannis the primary method ranked last. The paper derives sharp bounds on within-node dispersion under regularized score constraints. The estimator returns exact grouped Shapley values for the logit relative to a reference.

## 242. Entropy-constrained logit ensembles from finite tuples

[Compare 108 tasks](results/242/Compare.html) · [Interactive example](results/242/Tuples.html) · [English draft](output/pdf/TupleWeights.pdf) · [Proofs](research/paired242/theory.md) · [Study](research/242.md) · [Model](src/boostpaths/paired_paths/model.py) · [Reproduction](research/paired242/reproduce.md)

TuplePathBoost scores four-tuples of trajectories and collapses the solution to six logit weights. Across 108 development tasks, overlap of the top three features rose from 89.03% to 90.19%. An entropy-matched control reached 90.16%. Mean log loss changed from 0.434665 to 0.434813, with no established gain. The manuscript derives the leading change in the weights as tuple length grows and the transition to uniform weighting.

## 241. How much interaction does a moving split force?

[Interactive example](results/241/Thresholds.html) · [English draft](output/pdf/MovingThresholds.pdf) · [Proofs](research/hinge241/theory.md) · [Study](research/241.md) · [Model](src/boostpaths/hinge_paths/model.py) · [Reproduction](research/hinge241/reproduce.md)

HingePathBoost lets a threshold move across the two sides of an earlier test. For independent inputs we obtain sharp bounds on the interaction share of one table and on the sensitivity of Shapley attributions. All 6,328 eligible fitted pairs met the variance bounds. The comparison on 108 tasks did not establish a predictive benefit. On Jannis the wider, slower control with shared cutpoints outperformed the conditional rule.

## 240. Neighboring leaves and the accuracy of explanations

[Smoothing and XOR](results/240/Cube.html) · [Reference calculator](results/240/References.html) · [English research draft](output/pdf/ReferencePairs.pdf) · [Study](research/240.md) · [Model](src/boostpaths/cube_paths/model.py) · [Reproduction](research/cube240/reproduce.md)

CubePathBoost reduced the edge energy of accepted corrections by 86%. Mean log loss across 108 tasks was 0.434783 versus 0.434665 for the original model. All ten adjusted intervals covered zero. A separate analysis gives an exact formula for the mean squared error of Shapley values averaged over finitely many references. For independent fair bits, pairing references with their complements lowers the sharp upper bound by one third.

## 239. Can leaf refinement transfer to three new tasks?

[Interactive results](results/239/Shift.html) · [English research draft](output/pdf/AnchoredLeaves.pdf) · [Study](research/239.md) · [Single-crossing result](research/shift239/rate.md) · [Reproduction](research/shift239/reproduce.md)

RefitPathBoost improved log loss over its original version on all three new tasks and 14 of 17 held-out blocks. Equal task weights give a mean loss of 0.410831 versus 0.421226 for XGBoost, 0.430734 for CatBoost and 0.436909 for LightGBM. The refined variant won four of nine library comparisons. Its lead in the mean depends on CanadaFiresD. Every library beat it on every Jannis fold. Exact contributions reconstructed logits to within 2.2 × 10⁻¹⁴.

## 238. When does a second look at leaf values help?

[Interactive example and results](results/238/Refit.html) · [Study](research/238.md) · [Model](src/boostpaths/refit_paths/model.py) · [Derivation](research/refit238/theory.md) · [Reproduction](research/refit238/reproduce.md)

RefitPathBoost optimizes each leaf around the hierarchical estimate and checks the actual scaled update. On seven large tasks where the old model often reached the search limit, it beat the 237 control seven times and closed 74.6% of the mean log loss gap to CatBoost. Across all 108 tasks mean loss increased by 0.000674. All eleven adjusted intervals covered zero.

## 237. Different features on each side of a split

[Interactive example and results](results/237/Context.html) · [Study](research/237.md) · [Model](src/boostpaths/context_paths/model.py) · [Derivation](research/context237/theory.md) · [Reproduction](research/context237/reproduce.md)

ContextPathBoost lets a binary partition of a two-column grid compete with an axis threshold at the root. Each branch learns its own thresholds. Two masked tables with at most six columns each preserve exact single-reference Shapley values. The model allowing grid roots beat the 232 control on 69 of 108 previously examined tasks. Restricting the root to an axis gave 73 wins. All ten adjusted log loss intervals covered zero.

## 236. Which thresholds can be tested?

[Interactive results](results/236/Feasible.html) · [Study](research/236.md) · [Model](src/boostpaths/feasible_paths/model.py) · [Derivation](research/feasible236/theory.md) · [Reproduction](research/feasible236/reproduce.md)

On fresh synthetic samples, three starting grids recovered 14 of 16 four-field products after a common positive shift and 10 of 16 after a negative shift. The previous search recovered none. With separate shifts both methods recovered five. Across 108 known real tasks the number of final admissions rose from 13 to 76. Mean log loss changed by −0.000000467 and all seven adjusted intervals included zero.

## 235. When can a tree confirm an interaction?

[Interactive results](results/235/Conditional.html) · [Study](research/235.md) · [Conditional test](research/conditional235/theory.md) · [Attainability bound](research/conditional235/support.md) · [Reproduction](research/conditional235/reproduce.md)

The conditional test removed all 11 admissions in the additive synthetic refits while preserving the 16 primary four-field signals. Across 108 previously evaluated tasks, ConditionalPathBoost improved log loss on five, tied on 98 and lost on five versus the original path. All six adjusted intervals include zero. The technical note derives a sharp feasibility bound and a pruning rule for fixed-cut refinements.

## 234. Finding four hidden thresholds among 128 fields

[Interactive results](results/234/Collision.html) · [Study](research/234.md) · [Algorithm](src/boostpaths/collision_paths/model.py) · [Derivation](research/collision234/derivation.md) · [Reproduction](research/collision234/reproduce.md)

CollisionPathBoost recovered the four fields in all 16 final refits of the primary synthetic task. Expected log loss was 0.513279 versus 0.693549 for CatBoost. The L1 error of contributions in a shared six-player game fell by 47.3%. All eight adjusted comparisons with the original path and the three libraries passed. The libraries achieved lower loss on the shifted and additive tasks. This study tests a specific mechanism on generated data.

## 233. Three published test sets under a CPU budget

[Interactive results](results/233/Official.html) · [Study](research/233.md) · [Data sources](research/official233/sources.md) · [Why a pure interaction can change a main effect](research/official233/identity.md) · [Reproduction](research/official233/reproduce.md)

SubspacePathBoost lost all nine log-loss comparisons with CatBoost, LightGBM and XGBoost on the published test partitions of Dota 2, Scania APS and modeldata cells. Its mean loss was 0.360067 against 0.354057 for LightGBM. All 18 library searches met the CPU floor. Restricting the comparisons to six preset configurations preserved all nine signs. The candidate had the lowest mean cost on Scania under the specified loss matrix. Its attributions were more concentrated on average but less stable across fits.

## 232. What does a four-child split contribute?

[Results](research/232.md) · [Interactive report](results/232/Contrast.html) · [SubspacePathBoost](src/boostpaths/contrast_paths/model.py) · [Derivation](research/contrast232/theory.md) · [Reproduction and example](research/contrast232/reproduce.md)

Five variants allow independent subtrees below the same four-way test. The pure interaction had the lowest mean log loss (0.434914) on 108 previously inspected tasks. All four adjusted intervals include zero. Even with zero local update, the four-child transition retained 68.8% of the mean improvement over binary splits alone. This descriptive comparison leaves the specific benefit of the pure update unresolved.

## 231. Local split orders and pure pairwise interactions

[Research draft](output/pdf/LatticeStep.pdf) · [Results](research/231.md) · [LatticePathBoost](src/boostpaths/lattice_paths/model.py) · [Derivation](research/lattice231/derivation.md) · [Reproduction and example](research/lattice231/reproduce.md)

At each node, a tree may inspect one bit or two and continue in a different order in each branch. Integrating over these trees takes 729 states for six selected threshold bits. The fitted step stores just 64 leaf values.

On 108 previously inspected tasks the prespecified model obtained mean log loss 0.434937. It won 75 tasks against ScalePathBoost and 68 against MainEffectBoost. The upper bounds for both mean differences were negative after adjustment for eight comparisons. The model won 47 tasks against CatBoost. Adjusted intervals against all three libraries included zero. Nine bounds on explanation diagnostics were below the 0.03 margin.

## 230. An additive start on 108 real tasks

[Results](research/230.md) · [Interactive comparison](results/230/Start.html) · [MainEffectBoost](src/boostpaths/main_effects/model.py) · [Optimization](research/start230/optimization.md) · [Reproduction and example](research/start230/reproduce.md)

One of six paths starts with a sum of smoothed main effects. On 108 previously inspected tasks MainEffectBoost had the lowest mean log loss of the six variants at 0.435798. It won 69 tasks against ScalePathBoost and 44 against CatBoost. All five adjusted intervals for loss differences include zero. Exact grouped contributions reconstruct the logit relative to a reference row. Capturing 90% of absolute attribution mass required more fields than for ScalePathBoost.

## 229. Screening for hidden switches under a dominant additive effect

[Results](research/229.md) · [Interactive report](results/229/Residual.html) · [Estimator](src/boostpaths/peel_paths/model.py) · [Theory](research/peel229/theory.md) · [Reproduction](research/peel229/reproduce.md)

Excluding the leading field from the auxiliary search recovered all six switch inputs in 24 of 24 new synthetic samples, up from 0 of 24 for CompetingRouteBoost. Expected test log loss dropped from 0.465178 to 0.429345. Exclusion alone reached 0.429738. The additional benefit of residualization remains uncertain. Two equally strong additive fields still blocked recovery in every trial.

On 108 previously inspected tasks ResidualRouteBoost averaged 0.436502 log loss, versus 0.436062 for ScalePathBoost and 0.436876 for CatBoost. It beat CatBoost on 44 tasks and lost on 64. Paired intervals against each of the three libraries include zero.

## Allowing a hidden switch to compete in every boosting round

[English research draft](output/pdf/HiddenSwitch.pdf) · [Model](src/boostpaths/step_switch/model.py) · [Runnable example](research/mixed228/demo.py) · [Reproduction](research/mixed228/reproduce.md)

CompetingRouteBoost estimates the candidate signs on training data. On the second of six trajectories it then compares an ordinary step, a two-sign table, a switching tree and a projected Newton direction at each round. The [single-step gain](research/226.md) did not persist for the [full ensemble](research/227.md) on 108 previously used datasets. Mean log loss was 0.436233 versus 0.436062 for ScalePathBoost. All three paired intervals against the libraries spanned zero.

In [study 228](research/228.md) the conditional rule explained only part of the signal. With eight additional predictors, expected loss was 0.4959 versus 0.5514 for direct replacement and 0.5715 for the original ensemble. All twelve primary risk and attribution contrasts passed on 16 fresh draws. One strong additive effect displaced an expert in the second law, as predicted by the [population calculation](research/mixed228/population.md). Run `python -m research.mixed228.demo` with the locked environment to reproduce the first result.

## A root split with no marginal label signal

[Interactive example](results/221/Switch.html) · [Model](src/boostpaths/switch_paths/model.py) · [Theory](research/switch221/theory.md) · [Related work](research/switch221/related.md) · [Reproduction](research/switch221/reproduce.md)

In [221](research/221.md) four threshold signs determine which of two other variables a tree should test next. Their entire block is independent of the label. SwitchRouteBoost learns a product split on disagreements between two fitted signs. On 16 fresh samples of this law in [222](research/222.md) it reduced expected log loss from 0.5944 to 0.5078. All 12 primary comparisons with three libraries and three controls passed. On [108 previously examined datasets](research/223.md) the proposed tree never replaced a boosted path. The model therefore reproduced ScalePathBoost on this panel.

[224](research/224.md) isolates the selector search on 64 further samples. Even when given the same transformed label and rows, six standard boosted classifiers made more routing errors. The contrast with the same product search on a random subset was inconclusive. In [225](research/225.md) one four-leaf tree retained almost the entire reduction in expected log loss. Exact reference Shapley values reversed one conclusion drawn using a limited permutation sample.

Run `python -BS research/switch221/verify.py` for standard-library verification. With the locked environment, `python -m research.switch221.demo` retrains the illustrated fit and checks all 64 inputs. For studies 221–223 use `python -m research.switch221.replay 222 --workers 6` with the relevant number to compare serialized tuples consistently.

## Sharing effects and continuing below a multivariate split

[English research draft](output/pdf/SharedEffects.pdf) · [Finite-sample theory](research/share215/theory.md) · [Related methods](research/context210/pooling.md) · [Interactive comparison](results/212/Scale.html) · [Reproduction](research/context210/reproduce.md)

[ScalePathBoost](src/boostpaths/scale_paths/ensemble.py) integrates three shrinkage levels for Hessian-centered sibling effects before averaging over nested prunings. The experimental [ProjectedRouteBoost](src/boostpaths/projected_paths/ensemble.py) projects a common code effect onto parent-specific partitions and averages over recurring shared and local levels. Both preserve exact fixed-reference Shapley values for the logit. Both accept finite numeric matrices for binary classification.

In [study 219](research/219.md) a four-field regime determines which of two additional variables matters. ScalePathBoost improved expected log loss and attribution error relative to its axis-only ablation and the three library controls in all eight primary comparisons. GrowingRouteBoost with hybrid search was even stronger on this law. In [study 220](research/220.md), replacing descendants by training branch means raised risk on all 16 repetitions for both estimators. Performance depended on the regime having a detectable effect of its own.

On [83 development tasks](research/212.md), ScalePathBoost achieved 0.433192 mean log loss against 0.433700 for its predecessor. On [25 other previously examined tasks](research/218.md) the change reversed. In a descriptive pool of 108 tasks with six fixed configurations per library, its mean was lower than all three libraries but CatBoost won 64 of the 108 head-to-head comparisons. On [one million training rows](research/213.md), XGBoost led at both budgets. Broad superiority remains unproven. Run `python -BS research/context210/verify.py` for the offline audit.

## Finding shifted interactions in boosted decision tables

[English paper](output/pdf/AlignedRouteBoost.pdf) · [Population recovery](research/grow206/theory.md) · [Error bound](research/seal201/gain.md) · [Prior work](research/seal201/related.md) · [External evaluation](results/203/External.html) · [Ablations](results/207/Growth.html) · [Reproduction](research/seal201/reproduce.md)

[GrowingRouteBoost](src/boostpaths/grown_routes/model.py) screens starting subsets of up to four inputs. It optimizes one threshold at a time and appends the most useful additional factor. In an independent pure parity model with exact population moments and constant curvature, this rule recovers the unknown support and its thresholds. The finite implementation combines growth and anchored proposals in the `hybrid` configuration. In [207](research/207.md) it passed all eight primary comparisons of expected log loss and attribution error on random shifted interactions. At extreme cuts, however, all three libraries scored better on prediction. On [83 familiar tasks](research/208.md), growth did not improve mean loss over the previous classifier.

The [prospective study](research/203.md) evaluated the previous classifier AlignedRouteBoost separately on 25 new collections. With a minimum CPU allocation to each library it scored 0.445323 versus 0.446289 for CatBoost, 0.449250 for LightGBM and 0.446592 for XGBoost. Every adjusted paired interval crossed zero. All nine explanation bounds met the diagnostic tolerance. CatBoost led on rank, ROC AUC and Brier. These results leave an overall advantage unresolved.

Run `python -m research.branch207.demo` in the locked environment to replay a real model fit on a synthetic sample, check compiled predictions and print the numeric rules along a four-way branch. Verify the journals offline with `python -BS research/seal201/verify.py`.

## Screening interactions and aligning split thresholds

[Research draft](research/ratio188/manuscript.md) · [Model](src/boostpaths/aligned_routes.py) · [Threshold experiments](results/199/Thresholds.html) · [24-source evaluation](results/194/Wide.html) · [83-task transfer](research/200.md) · [Reproduction](research/ratio188/reproduce.md)

AlignedRouteBoost screens quantized gradient parities, refines individual thresholds by profiled Newton scores, and lets the resulting predicates compete with ordinary splits. Each level shares one transformation, while parents can assign codes to children differently. Exact reference-based group contributions, per-tree paths and [numeric branch regions](src/boostpaths/route_rules.py) are available. Run `python -m research.align198.demo` for one complete example.

Across 83 previously studied binary tasks the method averaged 0.433700 log loss against 0.434291 for CatBoost, 0.437452 for LightGBM and 0.437855 for XGBoost. All three paired intervals contain zero. Excluding the 34-task small panel reverses each difference. All nine pooled explanation bounds met the diagnostic tolerance. The earlier prospective test of the predecessor on 24 of those tasks failed the predictive criterion. The updated method remains unconfirmed on fresh applied sources.

On a specific synthetic interaction with independently displaced thresholds, all eight adjusted comparisons of predictive risk and attribution error favored refinement in study 199. The reference game has analytic Shapley values. Verify studies 188–200 offline with `python -BS research/ratio188/verify.py`.

## Averaging prunings in a curvature-centered basis

[Research draft](research/subtree177/manuscript.md) · [Related work](research/subtree177/related.md) · [External evaluation](results/182/Field.html) · [Model](src/boostpaths/mixed_subtree.py) · [Reproduction](research/subtree177/reproduce.md)

MixedSubtreeBoost integrates sibling contrasts over rooted prunings of multiway decision tables. Each routing structure can continue below multivariate conditions. Two passes yield an ordinary table with exact reference-based grouped Shapley values. Run `python -m research.subtree177.demo` to trace a real prediction through an XOR example.

The locked classifier scored 0.444249 log loss on 25 new sources, behind CatBoost (0.441390), LightGBM (0.444205) and XGBoost (0.442677). Six of nine explanation diagnostics met the thresholds. On 34 known sources with three outer splits it matched CatBoost closely and improved on the two other controls. A post hoc half-power variant led the pooled mean on 59 sources, but removing one source reverses its average advantage over CatBoost. No general superiority claim follows. Multivariate predicates improved loss on 43 of 59 tasks relative to axis-only search. The axis-only control had more stable and compact explanations.

Offline audit with Python 3.13 and no training dependencies is available through `python -BS research/subtree177/verify.py`.

## Two proposals per tree level

[Interactive example](results/171/Fork.html) · [Research manuscript](research/fork165/manuscript.md) · [Prior work](research/fork165/related.md) · [Code](src/boostpaths/fork_table.py) · [Reproduction](research/fork165/reproduce.md)

ForkTableBoost assigns a pair of competing split proposals to the parents at a level. Each parent can also remain idle. The union of columns per table is bounded by five by default. Exact grouped Shapley values for the single-reference logit game require at most 32 coalitions per table and reference. [Study 171](research/171.md) gives a sharp loss separation for a single two-level table on a five-field distribution. It allows a learned first level and parent-specific maps even under the one-proposal restriction.

The [primary evaluation](research/169.md) on 14 additional observational sources tested predictive superiority and three explanation margins against each of CatBoost, LightGBM and XGBoost. All three predictive intervals included zero. Only the three masking diagnostics passed. At 768 rounds, [LightGBM led the comparison](research/172.md). Subsequent development on those tasks produced [LadderForkBoost](src/boostpaths/ladder_fork.py). Mean log loss was 0.295154 versus 0.296291 for LightGBM, 0.300145 for XGBoost and 0.300968 for CatBoost with [ten fixed leaf updates](research/174.md). Ladder won 6 of 14 paired comparisons against each method. Removing ukfrost reversed the mean advantage over LightGBM and XGBoost. See [the paired estimates](results/173/paired.csv), [training perturbations](research/175.md) and [transfer to 34 small sources](research/176.md).

Run `python -BS research/fork165/verify.py` from the repository root to verify the archived journals and reported tables for 165–176 with the Python standard library.

## Multivariate splits and external validation

[Interactive example](results/157/Branches.html) · [Joint evaluation on 34 tasks](results/143/Benchmark.html) · [Large external panel](research/161.md) · [Replication 143–156](research/confirm143/reproduce.md) · [Code example and replication 157–164](research/duo157/reproduce.md)

[DuoTableBoost](src/boostpaths/duo_table.py) allows a bivariate lookup to compete with scalar tests at any level of selected decision tables. Each parent can learn its own map for the chosen columns. Subsequent branches use the resulting partition. Five raw columns per table suffice for this design, limiting each exact grouped fixed-reference Shapley calculation to 32 coalitions per table.

The [mechanism paper](research/order159/manuscript.md) gives a sharp log-loss floor under a four-field support constraint and a finite-sample certificate for selecting a particular pair. With five informative signs, adding a fifth ordinary level closed almost the entire gap. Adding four irrelevant signs gave the bivariate method a mean advantage of 0.02635 over this deeper control. The separate [compression paper](research/ranks149/manuscript.md) establishes sharp bounds for signed pairs of Shapley values and [an exact finite calculation](research/norm150/proof.md) through eight players.

The [empirical paper](research/confirm143/manuscript.md) reports a different classifier, ConcentratedTableBoost, on 34 new binary tasks. It passed two of three predictive requirements and all nine automatic explanation criteria. The CatBoost comparison was inconclusive. The predictive conclusions were sensitive to removing 16 sources in a broad post hoc audit.

On seven further sources with 1,314,401 rows, DuoTableBoost achieved mean log loss 0.223354 versus 0.236437 for CatBoost, 0.228505 for LightGBM and 0.227069 for XGBoost. None of the twelve requirements passed. Removing both wildfire registries reversed the mean comparisons against LightGBM and XGBoost. [StableDuoBoost](src/boostpaths/stable_duo.py), developed on that panel, improved mean log loss to 0.222631 and repeat agreement of the top three fields from 83.93% to 87.65%. Both external studies used shared numerical inputs and compared six paths per fit. The numbers of repeats per prediction and limits per path differed across studies. Neither joint hypothesis was established.

In an additional [matched weighting control](research/164.md), all library fits also received the same entropy budget. The mean log loss of DuoTableBoost with entropy weighting was 0.222293. All three adjusted intervals included zero. LightGBM achieved the highest agreement of the top three fields at 94.49%.

## AdaptiveTableBoost and ConcentratedTableBoost

[Working paper](research/adaptive127/manuscript.md) · [Specification](research/adaptive127/method.md) · [Conditional selection proof](research/transfer133/theory.md) · [Primary benchmark](results/131/Benchmark.html) · [Equal repeats](results/142/Tradeoffs.html) · [Reproduction](research/adaptive127/reproduce.md)

[AdaptiveTableBoost](src/boostpaths/adaptive_table.py) transfers sibling contrasts between two blocks of training rows, selecting axis or sparse multivariate tests at each level of its third boosting path. A single predicate reads at most four columns. The eight-column table support allows exact grouped Shapley values for logit changes relative to one reference. The other five paths and the refit procedure are described in the [specification](research/adaptive127/method.md).

On 20 previously unused binary tasks with 58,512 rows, three outer splits per task and six paths per fit, mean log loss was 0.395220 versus 0.399161 for CatBoost, 0.399771 for LightGBM and 0.400311 for XGBoost. All three prespecified adjusted intervals favored AdaptiveTableBoost on shared numeric inputs. The differences from native CatBoost and PairedTableBoost remain uncertain. The contribution of multivariate splits alone was small and inconclusive. The [large-task comparison](research/135.md) favored LightGBM and XGBoost over AdaptiveTableBoost.

The original model passed five of nine automatic explanation criteria. [ConcentratedTableBoost](src/boostpaths/concentrated.py), developed after opening the panel, projects decision tables using field contributions across three refits. With three refits per prediction for all methods, it passed all nine checks in an exploratory analysis. Mean loss was 0.394768, above the unprojected mean of 0.394394 and below all three library averages. Only the comparison with LightGBM had a predictive interval below zero. The primary predictive result and this exploratory explanation result concern different models.

Run `python research/adaptive127/verify.py` for standard-library verification of experiments 127–142.

## PairedTableBoost and joint predicate search

[Working paper](research/joint115/manuscript.md) · [Specification](research/joint115/method.md) · [Prior work](research/joint115/related.md) · [Benchmark](results/118/Benchmark.html) · [Interactive tree](results/115/PredicateSearch.html) · [Reproduction](research/joint115/reproduce.md)

[PairedPredicateBoost](src/boostpaths/joint.py) chooses two sparse predicates jointly in a four-cell Newton table. Each predicate can read four columns. On 12 signs with no marginal signal, the first pair captured the eight relevant fields in 16 of 16 experiments versus three with coordinate maximization. At width 100 a weak marginal effect let a conditional scan recover both true groups in 16 of 16 runs. With no marginal signal the candidate set failed in every run at that width. The [proposal bound](research/coverage125/theory.md) and [nomination bound](research/certify120/theory.md) study different designs.

[PairedTableBoost](src/boostpaths/paired.py) inserts this search into the third of six validation-weighted paths. On 24 previously unused binary tasks with three outer splits each, mean log loss was 0.422377 versus 0.422823 for CompactBoostSix, 0.424038 for CatBoost, 0.424057 for LightGBM and 0.424371 for XGBoost. Every adjusted interval included zero. Mean fit CPU was 6.45 seconds versus 0.56 for LightGBM. A retrospective axis-only variant of the third path reached 0.422181. The empirical advantage of multivariate tests remains uncertain.

Exact grouped logit Shapley values are available through `.explain()`. Four of nine noninferiority checks against library explanations passed. Averaging four fits per method improved our top-three overlap from 87.30% to 93.20%. In this separate, single-outer-split analysis, LightGBM had the lowest mean loss and our model passed five of nine checks. The [large-table variant](src/boostpaths/racing.py) reduced total training CPU by a factor of 4.01 on six development tables. Its optional local correction retains sensitive training information.

Run `python research/joint115/verify.py` for standard-library checks of the archive and paired statistics for experiments 115–126.

## GeometryBoost and GeometryBoostSix

[Interactive tree](results/110/GeometryBoost.html) · [Single path](src/boostpaths/geometry.py) · [Six paths](src/boostpaths/geometry_six.py) · [Working paper](research/geometry110/manuscript.md) · [Specification](research/geometry110/method.md) · [Prior work](research/geometry110/related.md) · [Examples and replication](research/geometry110/reproduce.md)

GeometryBoost chooses among axis, projection, radial, product and parity tests at each node. A multivariate test can have two different subtrees. Each test reads up to four columns and each path up to eight, permitting exact grouped Shapley values for a fixed-reference logit contrast.

The [synthetic study](research/110.md) includes 748 fits. A [depth-two example](research/depth112/theory.md) separates two successive four-field conditions from any finite sum of terms each missing at least one of eight signs. The learner crossed the population risk floor in all 16 repetitions with strong root signal and in none without root signal. A [proposal probability bound](research/geometry110/coverage.md) explains why widening the table can prevent a suitable pair from ever reaching the learner.

On 26 previously examined real tasks, replacing the fourth path of CompactBoostSix with GeometryBoost yielded [mean log loss](research/113.md) of 0.445099 versus 0.445409 for a matched axis replacement, 0.445127 for CompactBoostSix and 0.447990 to 0.448266 for the three library ensembles. The adjusted intervals all included zero. Training CPU increased from 4.81 seconds for CompactBoostSix to 12.35 seconds. [Four of nine external explanation checks](research/114.md) met a three-point tolerance. These results are exploratory.

Run `python research/geometry110/verify.py` from the repository root for offline checks of experiments 096–114, including [TailBoost](results/100/TailBoost.html), the [large-task evaluation](research/102.md) and [geographic transfer](research/107.md).

## CompactBoost and CompactBoostSix

[Interactive results](results/090/CompactBoostSix.html) · [Binary classifier](src/boostpaths/compact_six.py) · [Working paper](research/compact085/manuscript.md) · [Training and exact grouped attributions](research/compact085/method.md) · [Prior work](research/compact085/related.md) · [Recovery theorem](research/recovery091/theory.md) · [Replication](research/compact085/reproduce.md)

CompactBoost trains bounded-support nonlinear corrections alongside symmetric trees. The public six-path estimator reproduces all 90 outer splits of [experiment 090](research/090.md) when given the same validation indices. It computes exact logit-scale Shapley values for a fixed reference row and a user-defined grouping of columns.

In the primary two-path comparison on 30 additional tasks, only the contrast against LightGBM met the prespecified superiority rule. With six configurations per method on the same panel, mean log loss fell to 0.381167 for CompactBoostSix, compared with 0.387455 for CatBoost, 0.386160 for LightGBM and 0.387181 for XGBoost. PulseBoost had the lowest mean loss at 0.379287. The six-path results are exploratory. CatBoost led on three of [four larger cohorts](research/092.md). Four of [nine matched explanation checks](research/095.md) met the three-point tolerance. Refit stability remains unresolved.

## PulseBoost

[Paper draft](research/fast076/manuscript.md) · [Method and proofs](research/fast076/method.md) · [Classifier](src/boostpaths/pulse.py) · [Offline viewer](results/081/PulseBoost.html) · [Reproduction](research/fast076/reproduce.md)

PulseBoost jointly selects how much of a tree to retain and how much of one additional function to add. The interval between searches increases after unsuccessful attempts. A separate tree trajectory is retained. The binary classifier accepts finite numeric matrices and supports [compiled inference](src/boostpaths/compiled.py) and [grouped reference Shapley values](src/boostpaths/shapley.py) for the full logit.

On [22 additional datasets](research/078.md), average log loss was 0.394516 for PulseBoost, 0.396661 for a matched tree control, 0.396983 for CatBoost, 0.398275 for LightGBM and 0.397342 for XGBoost. The 95% paired interval for the difference against the tree control was entirely negative. Each adjusted interval against a library included zero. CatBoost attained the best mean ROC AUC. The [six-path comparison](research/083.md) and [study of interaction recovery](research/084.md) show how the findings depend on tuning and feature count. The [explanation audit](research/079.md) identifies a failure of secant-based attributions addressed by [full trajectory evaluation](research/081.md).

## When should a boosting step depart from a tree?

[ContrastBoost](src/boostpaths/contrast.py) compares a histogram tree with linear, recurrent, spectral and sign-product updates. [PathContrastBoost](src/boostpaths/pathcontrast.py) preserves a separate tree path and weights both paths using validation curves. Both classifiers provide additive logit explanations. The complete model uses a combination of reference Shapley and secant rules.

On 84 previously studied sources, PathContrastBoost averaged lower log loss than three two-configuration library controls. The uncertainty intervals depend on the comparison protocol. On 25 additional sources the primary comparison yielded 0.485718 for PathContrastBoost, 0.487593 for CatBoost, 0.485356 for LightGBM and 0.486704 for XGBoost. All three paired intervals included zero. The clearest evidence concerns controlled high-order interactions and rotated boundaries.

[Research draft](research/step075/manuscript.md) · [Interactive comparisons](results/074/BoostPaths-071-074.html) · [New-source protocol](research/external074/plan.md) · [Per-task results](results/074/tasks.csv) · [Reproduction](research/time073/reproduce.md)

## When should boosting revisit a feature pair?

[Studies 062–070](https://github.com/AdamCage/BoostPaths/releases/tag/v0.43.0) examine how to decide whether to revisit feature pairs using held-out predictions. In [study 070](research/070.md), [PursuitPairBoost](src/boostpaths/pursuitpair.py) revisits selected pairs with oblique and product thresholds. On 98 previously studied datasets with 64 or 128 training labels, it reduced mean log loss by 0.92% relative to Gate and 1.02% relative to CatWide, a calibrated CPU CatBoost procedure. The training CPU cap was one second for up to 64 features and three seconds otherwise.

The gain relative to the same base with pair search disabled was 0.000104 in log loss, with a paired 95% interval crossing zero. Most of the observed gain over the two primary baselines was already present without pair search. Further validation on independent sources is needed.

[Results](results/070/effects.csv) · [Study design](research/protocols/070.md) · [Mechanism](research/renew070/weight.md) · [Reproduction](research/renew070/reproduce.md) · [Scientific review of studies 001–061](research/review-061/README.md)

## Does correcting the maximum improve split selection?

[Study 061](research/061.md) estimates the remaining optimism of the largest of several individually centered scores. [MaxBiasBoost](src/boostpaths/maxbias.py) permutes gradients jointly across candidates and uses the estimated bias to shrink Newton predictions toward shallower trees. On 12 additional UCI tasks with 128 labels, calibrated log loss averaged 0.32347 for Max, 0.32218 for the original FB and 0.32795 for internally tuned CatBoost. Both primary paired intervals included zero. On noise, the correction centered the first root approximately and overcorrected late in training.

[English manuscript draft](research/maxbias/paper.md) · [Prospective protocol](research/maxbias/plan.md) · [Reproduction](research/maxbias/reproduce.md) · [Release v0.42.0](https://github.com/AdamCage/BoostPaths/releases/tag/v0.42.0)

## How many candidate splits should a small sample support?

[Study 060](research/060.md) compares adaptive search budgets, permutation centering and a penalty for disagreement between three boosting paths. On 42 development tasks with 128 training labels, calibrated SearchBoost achieved mean log loss of 0.35666 versus 0.36148 for calibrated CatBoost and 0.35568 for a fixed budget profile. Both primary paired intervals include zero after adjustment for the two comparisons. Generalization to new task families remains untested.

[Model](src/boostpaths/search.py) · [Local bound and assumptions](research/budget/theory.md) · [Results](results/060/effects.csv) · [Reproduction](research/budget/reproduce.md) · [Release v0.41.0](https://github.com/AdamCage/BoostPaths/releases/tag/v0.41.0)

## When should individual predictions stop changing?

[Study 059](research/059.md) tests whether the same block of boosting rounds helps some observations and hurts others. At 128 training labels, independent refits confirmed opposite changes in conditional risk for two groups in 9 of 16 simulation settings. On 192 fresh training and test samples from one heterogeneous regression problem, choosing a prefix for each observation reduced normalized MSE by 0.00784 relative to a shared cross-validated prefix. Changing tree training with local weights increased the loss by 0.01819 relative to global damping. Training paths became smoother but less reproducible across refits. Classification results do not establish an advantage. The external evaluation remains unopened.

[Review of studies 001–058](research/review-058/README.md) · [Early and late phases](research/two_phase/README.md) · [Local stopping and damping](research/local_phase/README.md) · [Examples and reproduction](research/local_phase/reproduce.md) · [Release](https://github.com/AdamCage/BoostPaths/releases/tag/v0.40.0)

## How much protection does shared noise offer against near duplicates?

[Study 058](research/058.md) isolates the effect of dependence at a balanced root with identical positive gains. With 16 splits differing pairwise on 16 of 512 rows, the weak-signal family wins with probability 0.624 for linear noise and 0.675 for quadratic substitution. Independent noise gives 0.941. Changing the test label law reverses the risk ordering on the same training root. Studies 056 and 057 found no stable advantage for the proposed ensemble over randomized controls at 128 labels. The external evaluation was never opened.

[English research draft](output/pdf/BoostPaths-058.pdf) · [Source](research/BoostPaths-058.tex) · [Reproduction guide](research/reproduce-058.md) · [Standalone example](research/example_058.py) · [Tables](results/058) · [Release](https://github.com/AdamCage/BoostPaths/releases/tag/v0.39.0)

## Does a wider search help under balanced classes?

[057. Balance-dependent noise](research/057.md) improved upon the previous rule by 0.009190 on fresh paired histories at 128 labels and 40 steps. Only four of seven [prespecified comparisons](results/057/gate.csv) passed. The advantage over random thresholds reversed when the rare-event mechanism was omitted. The study stopped development of this version before external testing.

## Does row-level noise improve split selection?

[056. Conditional risks](research/056.md) compares 15 procedures on 384 histories across six synthetic mechanisms. At 128 labels and 40 steps, perturbing near-best splits with a shared Gaussian vector reduced expected log loss by 0.001564 versus greedy search but lost by 0.008315 to random thresholds and 0.009847 to randomized CatBoost. Exact duplication invariance held in a separate fixed-root test. The candidate failed six of seven prespecified comparisons. [Numerical results](results/056) and [implementation](src/boostpaths/noise_tree.py).

## Can later trees compensate for a different threshold?

[055. Split mechanisms](research/055.md) checks all 78,261 scored thresholds on 32 synthetic LightGBM paths. The history penalty changed 183 of 1,063 eligible decisions on identical states. A separate controlled experiment with stumps found that 206 of 251 one-step changes exchanged the order of two consecutive splits. Applying the penalty throughout training delayed the second useful feature by about one step. See [the numerical audit](native/trace.md) and [raw results](results/055).

## Which baselines matter at 128 labels?

[054. A fixed label budget](research/054.md) covers 336 paired splits on 42 previously used tasks. All tuning fits within 128 labels. Default CatBoost reached mean log loss 0.364611, the inner-CV choice among three boosting procedures 0.367792 and the trajectory penalty 0.381310. Additional training draws reduced conditional error more than repeated random seeds on the 12-task variance panel. See the [research review](research/scientific_review/README.md), [development registry](research/development-registry.md) and [tables](results/054).

## Can a split penalty stabilize LightGBM?

[051. Native threshold search](research/051.md) adds an incremental curvature cost before the numerical threshold argmax in CPU LightGBM 4.7.0. The [patch](native/lightgbm-4.7.0.patch) preserves tree structures and all 5,040,000 tested prefix logits when disabled. Independent enumeration confirmed 45 winning decisions in targeted cases.

[052. Small training samples](research/052.md) compares LightGBM, CatBoost, XGBoost and sklearn histogram boosting. At 1,000 training rows and 80 trees under simulated covariate shift, the penalty reduced dispersion and absolute future change in log loss. The two controls gave similar stability despite substantially higher curvature.

[053. SBA and Prosper](research/053.md) reuses 16 real credit windows with maturity gaps, borrower exclusions and matched training draws. At 1,000 training rows and 80 trees, the penalty decreased four-period log loss dispersion by 0.83% on SBA and 3.04% on Prosper. The absolute Test-to-Holdout change rose slightly on Prosper because Holdout improved more than Test. After choosing tree counts on Validation, dispersion increased slightly on both sources. The joint stability criterion failed. Download the [offline report](https://github.com/AdamCage/BoostPaths/releases/download/v0.34.0/BoostPaths-v0.34.0-053.zip) and open `results/053/explorer.html` to explore nine variants.

## Which labels matter for small-sample monitoring?

The [interactive report](https://github.com/AdamCage/BoostPaths/releases/download/v0.31.0/BoostPaths-v0.31.0-050.zip) covers 048–050. Open `results/050/explorer.html` offline to vary one sample size at a time and compare absolute and relative changes. The [two-booster interface](src/boostpaths/score_monitor.py) takes an independent labeled diagnostic sample and two unlabeled feature matrices. The simulations do not justify switching models based on trajectory shape.

## Can scoring deterioration be detected before labels arrive?

[042](research/042.md). A common initial logit eliminated the zero-penalty discrepancies across all 62 cases. The original failures arose on the first attempt, before the trajectory penalty took effect.

[043](research/043.md). In 96 new simulations with an isolated shift in debt, calibrated conservative LightGBM passed the joint stability criterion. Four-period loss dispersion fell by 0.01098 and distant loss by 0.00658.

[044](research/044.md). The curvature-based selector increased distant log loss by 0.001301 relative to validation selection. The joint minimum benefit was ruled out on the 96 new simulation histories.

[045](research/045.md). On 96 simulated histories, the order-aware diagnostic missed all ten transfer criteria. RMSE was 0.007230 with tree order, 0.007202 without it and 0.004163 with a historical probability estimate. Predictions were committed before outcomes were generated.

[046](research/046.md). On SBA 504 series B, recalibration reduced four-period loss dispersion from 0.1863 to 0.0895 while far-horizon loss rose from 0.0201 to 0.1199. Only 16 events per B holdout make this exploratory.

[047](research/047.md). With 1,000 labeled rows, the train–holdout AUC gap reached 0.292 versus 0.116 at 10,000. Adding tree order to a ridge model reduced deterioration RMSE by 3.13% at the smallest budget. Predicting zero change still had about half the error.

[048](research/048.md). Across 288 fresh histories, a 16-cell factorial design separated training, tuning, calibration and diagnostic sample sizes. The small-sample advantage of tree order did not replicate. All six simultaneous intervals included zero.

[049](research/049.md). With 150 diagnostic labels, conditional label variance accounted for 84.8% of the direct order-based predictor’s MSE. Only 58 of 10,000 diagnostic label redraws on the original 047 histories matched or exceeded its observed gain.

[050](research/050.md). On 192 new histories, adding a path interaction to a compact risk estimate changed relative deterioration RMSE from 0.008323 to 0.008536. Only the proxy world drove the aggregate benefit over predicting no change.

## How stable is credit scoring over time?

The [six-stage study](research/temporal-findings.md) covers controlled drift simulations and two historical loan panels. The [downloadable archive](https://github.com/AdamCage/BoostPaths/releases/download/v0.22.0/BoostPaths-v0.22.0-041.zip) includes an offline explorer in Russian. Open `results/041/credit.html` to compare calendar windows, event rates, ranking and calibration. All exported observations are aggregates.

[036](research/036.md). In stationary credit simulations, more curved paths had a 0.000613 larger test–train loss gap within matched LightGBM profiles. Most of it came from better training fit.

[037](research/037.md). Severe covariate drift produced 7.51 percentage points of mean underprediction in conservative LightGBM. Matched curvature did not reliably identify extra deterioration.

[038](research/038.md). Neither path compensation nor curvature reliably improved held-out forecasts of absolute test-to-holdout deterioration over the baseline.

[039](research/039.md). The trajectory penalty cut curvature by 81%. The training-to-holdout gap narrowed while both losses increased. The joint stability criterion failed.

[040](research/040.md). One permutation lowered test and holdout loss compared with the mean of 64 penalties. The joint stability criterion was not met.

[041](research/041.md). On SBA and Prosper, the mean train-to-distant-holdout ROC-AUC gap was 0.098 and 0.124 for the unrestricted profile. A conservative profile narrowed both gaps, mostly through lower training AUC. The link between path curvature and temporal instability did not replicate across sources.

## Why did shuffled updates rank first?

**[Experiments 029–035](research/random-findings.md)** traced the initial result to a combination of split randomization, tuning and task composition. One permutation per tree outperformed a lower-variance estimate of the same penalty on the first 22 tasks. The effect remained uncertain on a second panel of 20 tasks. The direct comparison on that second panel favored tuned LightGBM.

The [matched experiment](research/035.md) used the same Newton leaf updates and the same settings for each pair. The two methods differed only in whether they used one random permutation or averaged the rectified penalty over 64 permutations before choosing a split. The settings came from selection for shuffle and zero, or a shared fixed profile. The 64-draw method had no separate tuning. Both panels had already been studied when this diagnostic was designed.

<details>
<summary>Results by experiment</summary>

[029](research/029.md). On the 028 folds with profiles fixed, shuffled updates beat LightGBM on the 22-task average in all 64 fresh pairs of runs. The task bootstrap interval for the mean difference still covered zero.

[030](research/030.md). After nested retuning across three new splits, shuffled updates and LightGBM won 11 tasks each. The mean log loss difference was −0.000620 (95% interval −0.003276 to +0.001735).

[031](research/031.md). With closely matched decision change rates, normalized Gaussian noise outperformed shuffled updates by 0.000961 expected log loss across 192 fresh simulations.

[032](research/032.md). In 192 fresh simulations, random priorities beat deterministic selection under the same mean penalty by 0.000753 expected log loss (95% interval for the reduction 0.000298 to 0.001214).

[033](research/033.md). LightGBM beat shuffle on 15 of 20 new UCI tasks (+0.009186 for shuffle minus LightGBM). Noise beat the mean penalty on 15 tasks, but the 97.5% interval for the mean difference included zero.

[034](research/034.md). Averaging 64 permutation penalties raised log loss by 0.003075 on the first 22 tasks under selected settings. On 20 other tasks with fixed settings, the estimated increase was 0.000387 and the interval included zero.

[035](research/035.md). Using both regimes on each panel, the mean reductions were 0.000958 and 0.000387 with fixed settings, and 0.003075 and 0.002851 with selected settings. Both 97.5% intervals on the second panel included zero.

</details>

## Does prediction history help?

**[Experiments 021–028](research/leafwise-findings.md)** cover paired model selection, a custom LightGBM objective and a split penalty in a separate histogram booster. The latter keeps ordinary Newton leaf values. The [external comparison](research/028.md) used 22 previously unused UCI tasks with nested profile and prefix selection. Its result does not support replacing tuned LightGBM with the proposed split criterion. [Data sources and attribution](research/holdout-sources.md)

The [internal review](research/peer-review-001-020.md) and [research plan](research/leafwise-agenda.md) separate model selection from interventions during training. Each new experiment has a [GitHub release](https://github.com/AdamCage/BoostPaths/releases) with a result archive and checksum.

[021 · Matching on training loss](research/021.md). Across 96 simulated training histories with 32 starts per engine, selecting the lower-curvature model changed test log loss by +0.000034 for CatBoost and −0.000106 for LightGBM. Both 95% intervals included zero.

[022](research/022.md). Resolving validation near-ties by training curvature changed the winner in 20 of 96 CatBoost histories and 21 of 96 LightGBM histories. The sign of the test effect was uncertain for both.

[023](research/023.md). With nested samples of 300, 1,000 and 3,000 rows, the size-by-depth interaction in the validation policy was −0.000144 (95% interval −0.000689 to +0.000369).

[024](research/024.md). A history-aware LightGBM objective reduced curvature by 64%. Test log loss changed by +0.000572 (95% interval −0.003158 to +0.004106). Two zero-penalty candidates with an unsplit first tree differed from the built-in objective without changing model selection.

[025](research/025.md). Shrinking toward the previous update increased loss by 0.004220 versus shrinking toward zero across 72 fresh simulations (95% interval +0.001006 to +0.007848), with separate tuning for each method.

[026](research/026.md). Penalizing increases in trajectory curvature changed 39.73% of split decisions on identical states. The expected loss difference from a zero-centered control was +0.000401 (95% interval −0.000235 to +0.001019).

[027](research/027.md). The effect of history relative to a zero-centered control differed by +0.000223 between best-first and level-first growth (95% interval −0.000897 to +0.001288) at eight leaves.

[028](research/028.md). On 22 new UCI tasks, history-aware split selection won 8 comparisons and lost 14 against tuned LightGBM. The mean log loss difference was +0.002891 (95% interval −0.000007 to +0.005760). The interval includes zero but excludes the prespecified 0.001 improvement under this design.

## After the [v0.1.0 release](https://github.com/AdamCage/BoostPaths/releases/tag/v0.1.0)

### Transfer from an earlier credit-limit expansion

[Experiments 018–020](research/rollout-findings.md) train diagnostics using observed binary outcomes from an earlier simulated expansion, from 12.5 to 25 million. We evaluate them on requests above 25 and up to 50 million. True probabilities are reserved for simulation and evaluation. Under a continuing increase in risk and with 600 earlier outcomes, ranking by disagreement with a logistic regression recovered 62.53% of the largest probability errors under a 10% review budget. Ranking by the amount-to-revenue ratio recovered 53.33%, and a residual model with trajectory features recovered 31.02%.

The [first-nine study](research/first-nine.md) evaluates one review before any outcomes from the new range are available. With a threshold-based risk function and a continued increase in risk, the logistic comparison picked the largest error in 12.50% of groups. A random choice would average 11.11%. Download the [offline exercise in Russian](results/020/review.html) and open it locally to explore all 576 groups and two possible risk scenarios.

[Reproduction commands](README.md#перенос-между-расширениями-лимита) · [EpistemeOS audit of 018](integration/rollout.md)

### Credit-limit expansion and tree order

[Experiments 015–017](research/support-findings.md) study credit scoring when models see ratios and the requested amount is available separately to the diagnostic. [Proportionally scaling the amount, revenue and debt](research/credit-twins.md) preserved every input, leaf, intermediate score and TreeSHAP attribution in 2,304 comparisons. Increasing only the amount changed the path for the same company.

We added nine high requests to 3,000 historical observations. In one simulation, the odds of the event doubled at the new ceiling at fixed ratios. Within the central range of two financial ratios, using tree order recovered 36.30% of the largest probability errors under a 10% review budget. Shuffling gave 34.88%. The paired difference was positive in all 16 independent repetitions. A simpler diagnostic using the model inputs, prediction, distances and requested amount reached 36.49%. The ordering advantage reversed when the extra effect on log odds was negative. The diagnostic regressors learned from separate simulations with known probabilities. Nine observed outcomes alone would provide far less information.

[Reproduction commands](README.md#расширение-кредитного-лимита) · [EpistemeOS audit of 015](integration/support.md)

### Label noise and calibration

[Experiments 013–014](research/calibration-findings.md) compare the excess-length penalty with ordinary boosting as the number of labels available for calibration increases. When errors were concentrated in one region of feature space, the penalty reduced expected log loss in 96 of 96 simulated pairs before calibration and 52 of 96 after fitting a logistic calibrator on 50 extra labels. The mean paired difference after calibration was −0.00077 with a 95% bootstrap interval from −0.00210 to +0.00055.

On [four UCI datasets](research/public-calibration.md) with 20% random label flips, mean test log loss fell from 0.45580 to 0.44274 with the penalty before calibration. After calibration with 50 labels, the baseline scored 0.40932 and the penalty 0.41182. Both studies used a separate 150 labels to tune each method. The results do not establish a general advantage after calibration. The [EpistemeOS audit of 013](integration/calibration.md) reproduced 16 differences from the recorded scores.

## Release findings from experiments 001–012

- [Instability and interpretation](research/findings.md). Comparing two prediction paths explains which trees changed the score when an input changed. Predicting sensitivity to retraining is a separate task.
- [Transfer across datasets and boosters](research/transfer-findings.md). When the target dataset and boosting library were both excluded from diagnostic training, adding leaf information raised top-decile recall from 32.08% to 37.54%. Adding tree order yielded 37.33%. The 96 groups reuse rows and datasets.
- [Training interventions](research/regularization-findings.md). The adaptive penalty reduced curvature in every one of 16 simulated credit trials. Expected log loss improved in eight. In a separate label-noise study, penalizing excess path length improved expected log loss in 71 of 72 comparisons at 20% corruption. The average advantage disappeared after calibration on 300 separate clean labels.

![Expected loss difference before and after calibration](results/012/calibration.png)

The blue points show loss differences before calibration and green points after calibration. Negative values favor the excess-length penalty. Error bars summarize paired resampling within the three synthetic data generators.

## Quick start

From the repository root, use Python 3.13 and uv. The original numerical runs used Windows and CPython 3.13.1. Exact output bytes can depend on the platform and package versions.

```sh
uv sync --project env/regularization --frozen --python 3.13
uv run --project env/regularization --frozen python -m pytest -q
uv run --project env/regularization --frozen python -m boostpaths.cycle3 verify 011
```

The last command checks the recorded files and reconstructs the comparisons from saved predictions. See the [reproduction guide](README.md#регуляризация-траектории) for full refits. The [EpistemeOS audit](integration/regularization.md) runs separately and requires a pinned local checkout. It checks calculations on the same data. The work has not been independently peer reviewed.

## Data

We use [South German Credit](data/public/README.md) and [three further UCI datasets](data/public/transfer/README.md). Their source files are redistributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit-limit changes are entirely [simulated](research/worlds.md). The results cannot establish creditworthiness or a safe lending limit for any real applicant.
