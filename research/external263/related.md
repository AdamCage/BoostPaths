# What an external panel can establish

## What transfers?

[Study 262](../weave262/plan.md) developed WeaveBoost on familiar tasks. [Blum and Hardt](https://proceedings.mlr.press/v37/blum15.html) show why repeated feedback can lead to overfitting a benchmark. Its practical magnitude varies. [Roelofs et al.](https://proceedings.neurips.cc/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html) found little evidence of substantial overfitting across more than 100 Kaggle competitions. Testing a frozen training procedure on additional sources checks whether the earlier pattern recurs. A change in results would also reflect differences in task composition, making it hard to attribute that change to benchmark reuse.

Two related benchmarks clarify the scope. [Wild-Time, §2.2](https://proceedings.neurips.cc/paper_files/paper/2022/file/43119db5d59f07cc08fca7ba6820179a-Paper-Datasets_and_Benchmarks.pdf#page=3) distinguishes testing beyond a fixed date from evaluating repeated updates as observations arrive. The chronological tasks here address the former. [TableShift](https://proceedings.neurips.cc/paper_files/paper/2023/file/a76a757ed479a1e6a5f8134bea492f83-Paper-Datasets_and_Benchmarks.pdf#page=4) measures the gap between in-domain and out-of-domain performance. A future-period comparison alone cannot isolate the loss attributable to drift. Likewise, a new subject from a familiar population can be a valid test case without any distribution shift.

## How much independent evidence?

Within a source, repeated measurements can reveal identity. [Saeb et al.](https://academic.oup.com/gigascience/article/6/5/gix019/3071704) demonstrated how this can inflate apparent performance on a new-subject task. Even with correct separation, many measurements on a few subjects leave substantial uncertainty. [Varoquaux](https://arxiv.org/abs/1706.07581) illustrates this in small samples. Overlapping training sets also correlate fold errors, which can undermine uncertainty estimates based on fold dispersion alone ([Bengio and Grandvalet](https://www.jmlr.org/papers/v5/grandvalet04a.html)).

Across sources, [Demšar, §3.1.4](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf#page=8) discusses the limited power of counting wins. Suppose one method independently beats a given competitor with probability 0.75 on each of nine tasks, with no ties. Its chance of winning at least eight is only $9(0.75)^8(0.25)+(0.75)^9\approx 0.30$. This illustrates the sensitivity of a single comparison. The [joint decision](estimands.md) involves several correlated comparisons. Replaying a fit verifies computation without adding independent sources.

[Boulesteix, Wilson and Hapfelmeier](https://epub.ub.uni-muenchen.de/41534/1/Boulesteix_Wilson_Hapfelmeier_Towards_evidence_based_computational_statistics.pdf#page=5) explain why accessible datasets form a selective sample. Here a large loss on one source can expose a concrete failure mode. Its frequency in future applications cannot be inferred from this panel.

## What would support a broader comparison?

[TabArena v0.1](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf#page=2) evaluated 16 models on 51 datasets and explicitly left temporal dependence, subject groups and very small samples outside its main scope. Study 263 complements that coverage. Its comparison with CatBoost, LightGBM and XGBoost concerns the specified pipelines, including stopping, ensembling and calibration. Equal configuration counts do not equalize compute.

A claim of leadership across tabular methods would warrant direct comparisons with neural ensembles such as [TabM](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html) and foundation models such as [TabPFN](https://www.nature.com/articles/s41586-024-08328-6) on shared eligible tasks. Report coverage, tuning budgets, training cost and prediction latency separately. The [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist) also asks authors to identify the sources of uncertainty and report computational resources.

Explanation compactness and stability describe model behavior. Assessing whether users can anticipate predictions or recognize mistakes requires separate evidence. [Poursabzi-Sangdeh et al.](https://arxiv.org/abs/1802.07810) found that these abilities can diverge in controlled experiments.
