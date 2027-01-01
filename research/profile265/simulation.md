# 265. Controlled study of a shared direction in split selection

## Design

We isolate the profiled denominator from the score projection using a known table direction. This experiment supplies the scalar feature directly. It does not evaluate how well the dictionary learns that direction. There is no model selection on this experiment.

Let $X_1,X_2,E$ be independent equiprobable signs. Only the two $X$ columns are available as tree predicates. Let $s=\sqrt{1-\rho^2}$ and set

$$
B=\rho X_2+sE,\qquad R=sX_2-\rho E,\qquad X_2=\rho B+sR.
$$

Both directions have variance one and are uncorrelated. A coefficient on $X_2$ combined with a correction along $B$ can recover $R$ exactly. A candidate ranked solely by its correlation with the residual can miss this possibility when $s$ is small.

Use $\rho\in\{0,0.6,0.9,0.98\}$. In each setting 64 observations at each of the eight corners give 512 training responses. Draw independent Bernoulli labels with the indicated logit.

| Scenario | Logit | Interpretation |
|---|---|---|
| null | 0 | All fitted signal is spurious |
| direct | $0.65X_1+1.1 B$ | The table and one unrelated cut suffice |
| hidden | $0.65X_1+1.1 R$ | The stronger term needs cancellation |
| mixed | $0.65X_1+1.1 R+1.1 B$ | Both directions matter |

For each cell use 256 trials with PCG64 seed [265011, scenario index, correlation index], both indices zero-based. Share labels across methods. Use the actual ProfilePath learner for 24 depth-one trees per trial. Set learning rate 0.25, tree ridge 1, step ridge 4, minimum leaf size 3, no field penalty, no stabilizer, no subsampling and no early stopping. Uniform input design makes all cases reproducible even when all labels agree. For that degenerate event use the constant zero logit for all methods and report the count.

Compare after, residual and profile at 1, 4 and 24 rounds. The primary diagnostic is the expected Log Loss at four rounds, averaged equally over the eight corners, using known probabilities for new labels. Record excess over the population optimum, standard errors over trials, first-cut frequency for $X_2$, and paired changes of profile relative to each comparator. Also evaluate the exact same fitted models if the prediction-time direction loses its $E$ term, using $B'=\rho X_2$ while leaving the target distribution unchanged. This stress test addresses loss of signal when a training-time offset is unavailable at inference. The direct and null regimes and the altered channel provide checks for costs of aggressive steps. Do not select settings or make task-level claims from the simulation.

## Observations

At four rounds with the original signal, negative differences favor ProfileBoost. These are means of paired changes over 256 simulated samples. The last two columns report how often the first split uses the field that can recover the hidden term in combination with the supplied direction.

| Scenario | Correlation | Profile minus residual | Paired MC error | First Z, profile | First Z, residual |
|---|---:|---:|---:|---:|---:|
| Null | 0.90 | +0.00017 | 0.00003 | 50.39% | 26.17% |
| Direct | 0.90 | +0.00001 | 0.00002 | 0% | 0% |
| Hidden | 0.60 | −0.01661 | 0.00007 | 100% | 96.88% |
| Hidden | 0.90 | −0.04761 | 0.00019 | 99.22% | 10.94% |
| Hidden | 0.98 | −0.03515 | 0.00027 | 83.59% | 0% |
| Mixed | 0.90 | −0.03994 | 0.00016 | 100% | 33.20% |

Z denotes the second field in the report. At correlation 0.98 in the hidden scenario, reducing the signal at prediction changes the four-round difference from −0.03515 to +0.01247. At 24 rounds the corresponding differences are −0.07751 and −0.00417. The sensitivity therefore depends on the number of rounds. No degenerate training sample occurred.

All observations and standard errors are in [the simulation table](../../results/265/simulation.csv). [The code](simulation.py) runs 12,288 training paths. Repeating the simulation and comparing all 96 rows is part of the [reproduction guide](reproduce.md).
