# Study 264. Repeated observations and the information in a split

## Plan fixed before computation

The [implementation](../../src/boostpaths/cohort_paths/model.py) adjusts the gradient and curvature of each split. We test its working variance at a fixed threshold and its predictive risk after adaptive tree growth. These checks use synthetic data only. The first calculation enumerates all possible labels. The second integrates out the outcomes of fresh units and samples the training data and fresh covariates.

### One fixed cut

Take eight independent units with eight equally weighted rows each. For $k=0,1,2,3,4$, four units send $k$ rows right and four send $8-k$ right. Fix the probability at $1/2$, zero stabilizer and ridge $\lambda=6$. The right curvature share is $q=1/2$. For the right indicator $T$, write

$$
z=\sum_j (T_j-q)(y_j-1/2),\quad v=\tfrac14\sum_j (T_j-q)^2=4,\quad
C=\tfrac14\sum_u\left[\sum_{j\in u}(T_j-q)\right]^2.
$$

The three multipliers are $a=\min(1,v/C)$ for **local** with $a=1$ at $C=0$, $a=1/8$ for **global** and $a=1$ for **none**. Compare the variance of $az$ with the working curvature $av$. Their ratio $a\operatorname{Var}(z)/v$ measures calibration before the ridge. Also report the mean unpenalized-by-history score $(az)^2/(6+av)$. Check the multipliers against the selected-split routine in [kernel.py](../../src/boostpaths/cohort_paths/kernel.py).

For **shared**, each unit draws one fair binary outcome. Enumerate all $2^8$ assignments at each $k$. Then $\operatorname{Var}(z)=C=2(4-k)^2$. For **two_blocks**, at $k=4$ only, use independent fair outcomes for each unit's four left and four right rows, enumerating all $2^{16}$ assignments. The resulting variance is 16 while $C=0$. This negative control checks what happens when the assumed cancellation within units fails.

### Prediction for new units

Use 128 independent repetitions, numbered $r=0,\ldots,127$. In repetition $r$ use NumPy PCG64 seeded by $[264041,r]$. Generate training data for 96 units, then test covariates for 384 different units. In each role even-numbered units have four rows, odd-numbered units twelve, starting at unit zero. Draw a matrix of four independent standard normals per unit ($S$), then a matrix of four independent standard normals per row ($V$). Repeat each unit's $S$ across its rows. Concatenate $S,V$ in that order. Draw one independent uniform $U$ per training unit **after** both designs.

Use the same covariates and uniforms for all scenarios and all adjustments. Each training response is $\mathbf 1\{U<\sigma(f_*)\}$. This makes outcomes identical within units for the first two scenarios. In the third, visits share a random threshold but their outcomes can differ.

| Scenario | True logit $f_*$, one-based columns |
|---|---|
| null | $0$ |
| stable | $1.5 S_1-S_2$ |
| visit | $1.5 V_1-V_2$ |

Fit one **CohortPath** for each adjustment and scenario, 1,152 fits in total. Always balance unit mass. Use 24 trees, depth 4, learning rate 0.1, minimum 3 rows per child, ridge 6, 16 bins, all fields, seed 264023, field penalty strength 0.2, logit stabilization 0.05, deferral enabled and contrast penalty zero. Fix length in advance to isolate the adjustment from early stopping. Use no tables or subsequent calibration.

For predicted logit $f$, score $\log(1+\exp f)-\sigma(f_*)f$ averaged first within each test unit and then equally across units. This is the expected natural-log loss conditional on the fitted model and fresh covariates. Evaluate the Bayes rule $f_*$ and training intercept as references. Report mean loss, excess over Bayes, paired differences against **global** and **none**, and Monte Carlo standard errors from the sample standard deviations across repetitions divided by $\sqrt{128}$. Negative differences favor the named row. Count strictly lower losses versus each comparator. Also record the mean split count and the mean of each fit's average multiplier over its selected splits. No model or parameter is chosen from this simulation.

### Reproduction

Run `python -B -m research.cohort264.simulation` in the regularization environment from the project root to write [simulation.csv](../../results/264/simulation.csv) and [simulation_cut.csv](../../results/264/simulation_cut.csv). Add `--check` for a byte comparison without writing results. The script uses one computational thread. Each row includes the SHA-256 of this plan through the blank line preceding the results heading, encoded in UTF-8 with LF line endings.

## Results

**Fixed cut.** With a shared binary outcome per unit and $k=0,1,2,3,4$ in that order, the variance-to-curvature ratios are

| Adjustment | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| local | 1 | 1 | 1 | 0.5 | 0 |
| global | 1 | 0.5625 | 0.25 | 0.0625 | 0 |
| none | 8 | 4.5 | 2 | 0.5 | 0 |

Local recovers exact equality when the shared outcome inflates variance. It retains more information than global as units cross the cut. In the two-block control, both halves of each unit have independent outcomes. At $k=4$ the proxy still vanishes, but the actual variance is 16. The local ratio reaches 4, compared with 0.5 for global. Within-unit cancellation therefore needs a dependence assumption. This calculation concerns a fixed cut before any data-dependent search.

**Fresh units.** Mean expected log loss across 128 draws, with paired Monte Carlo standard errors in parentheses. Lower is better.

| Scenario | None | Global | Local | Local minus global | Local minus none |
|---|---:|---:|---:|---:|---:|
| null | 0.752875 | 0.716281 | 0.710423 | −0.005859 (0.000395) | −0.042452 (0.001159) |
| stable | 0.565972 | 0.578195 | 0.586756 | +0.008561 (0.000639) | +0.020784 (0.001293) |
| visit | 0.534845 | 0.568228 | 0.526141 | −0.042087 (0.000342) | −0.008704 (0.000467) |

Local beat global in 118, 15 and 128 of 128 draws respectively. With visit-level signal, local also beat none in 124 draws. The ordering reversed for stable signal, where none had the lowest mean loss. Under the null, even local lost to the intercept alone (0.698006). The adjustment mitigated overfitting in this setting but could not prevent it.

All variants used 24 trees. Their fitted complexity differed. Under the null, the mean counts of splits were 288 for local, 237 for global and 231 for none. These comparisons describe one fixed training budget and three data-generating processes. They leave open how early stopping, retuning or different dependence structures would change the ordering.
