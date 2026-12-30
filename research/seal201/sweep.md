# Shifted parity on a fixed grid

Exploratory simulation after study 203. [Theorem and assumptions](gain.md) · [Code](sweep.py) · [Results](../../results/205/sweep.csv) · [Tests](../../tests/test_sweep201.py).

## Design

For each cell we generated 128 independent training samples. Each replicate drew a uniform random four-element support among eight independent uniform coordinates. The four thresholds in the table apply in ascending order of the selected column indices. Given the inputs, the label is Bernoulli with probability

$$
P(Y=1\mid U)=0.5+0.3\prod_{j=1}^4(2\mathbf1\{U_{S_j}\ge q_j\}-1).
$$

The observation stored for each input is its eighth-bin index $\lfloor8U\rfloor$. This preserves every sign used in the experiment. At zero initial logit the curvature is $H=1/4$. For each sign product $s$ we maximize the centered empirical score

$$
\widehat D(s)=\frac{(\overline{Ys}-\bar Y\bar s)^2}{0.25(1-\bar s^2)+0.01}.
$$

The ridge is fixed in **mean units**. The screen evaluates all 70 four-coordinate supports at the population medians using the same sample as refinement. Products of orders one through three are outside this search. A sweep visits the four selected coordinates in ascending index order, maximizing over $1/8,2/8,\ldots,7/8$ with the other three cuts held fixed. The second sweep starts at the end of the first. Both use a fixed support. The current cut stays on an exact score tie for first place. Other ties, including the initial screen, are broken uniformly at random.

The selected search only sees the inputs, labels and its own winning subset. A paired diagnostic supplies the true support and starts at the same medians. Neither search uses the true cuts. The streams use NumPy default_rng with integer key `[201205, case_index, n, replicate, stage]`. The case order is median, quarter, eighth. Replicates are numbered 0–127. Stage 0 generates data, stage 1 handles screen ties and stage 2 handles refinement ties, restarted identically for the two searches.

## Exact recovery counts out of 128

“Support” measures the four-column screen alone. “Selected” requires the correct subset and all four correct thresholds. “Supplied” measures all four correct thresholds with the true subset provided in every replicate. Both columns for each search use all replicates as denominator, including failed screens in the selected results.

| Cuts in eighths | Rows | Support | Selected, one | Selected, two | Supplied, one | Supplied, two |
|---|---:|---:|---:|---:|---:|---:|
| 4,4,4,4 | 512 | 128 | 128 | 128 | 128 | 128 |
| 4,4,4,4 | 2048 | 128 | 128 | 128 | 128 | 128 |
| 4,4,4,4 | 8192 | 128 | 128 | 128 | 128 | 128 |
| 2,6,2,6 | 512 | 3 | 1 | 2 | 36 | 97 |
| 2,6,2,6 | 2048 | 27 | 17 | 26 | 98 | 126 |
| 2,6,2,6 | 8192 | 102 | 100 | 102 | 126 | 128 |
| 1,7,1,7 | 512 | 4 | 0 | 0 | 3 | 21 |
| 1,7,1,7 | 2048 | 0 | 0 | 0 | 7 | 53 |
| 1,7,1,7 | 8192 | 2 | 0 | 1 | 25 | 104 |

At the largest sample and strongest shift, correct support selection occurred twice. Giving both sweeps the correct support recovered all cuts 104 times. Only one end-to-end search recovered all cuts. The first sweep with supplied support also struggled, with 25 recoveries. For this shift, the population product of the four median correlations is $1/256$ and the squared attenuation is $1/65536$. At the quarter shift the corresponding factors are $1/16$ and $1/256$. A uniform guess would get the support right with probability $1/70$.

The maximum Monte Carlo standard error of a single proportion is about 0.044. Outcomes within each replicate are paired. Seeing zero or 128 successes leaves uncertainty. These are counts of exact parameter recovery on deterministic grids. They do not measure held-out prediction, the production short list, the impact of changing logits or the final choice of split in boosting.

## Reproduction

From the repository root in the ML environment, use one thread per numerical library. The default action regenerates the CSV in memory and checks every byte. `--check` is equivalent. `--build` creates an absent file and refuses to replace an existing one.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
env\regularization\.venv\Scripts\python.exe -B research/seal201/sweep.py
env\regularization\.venv\Scripts\python.exe -B -m pytest -q tests/test_sweep201.py
```
