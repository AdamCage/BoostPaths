# 198. Searching for thresholded interactions during boosting

## Closest precedents

**Selecting variables and cut points together.** [Etzioni et al. (2003), §2](https://research.fredhutch.org/content/dam/research/kooperberg/publications/2003etzioni.pdf#page=3) construct threshold literals on grids that can include percentiles, then search over AND/OR trees by simulated annealing. This already couples rule structure with cut selection. [Su et al., §§3–4](https://krvarshney.github.io/pubs/SuWVM_whi2016.pdf) update one Boolean clause at a time with the others fixed and use ten quantile thresholds per continuous feature in their UCI study. [Abeyrathna, Granmo and Goodwin (2021)](https://www.mdpi.com/2079-9292/10/17/2107) learn continuous lower and upper limits within Tsetlin clauses and separately control their inclusion. Adaptive discretization inside logical rules has substantial prior art.

**Logical splits and boosting.** A [TU Delft bachelor project, §5.1](https://repository.tudelft.nl/file/File_fe9d7266-d061-452a-9768-449e9b354573#page=9) explicitly extends MurTree with two-feature AND, OR and XOR tests on binary inputs. [logicDT](https://link.springer.com/article/10.1007/s10994-023-06488-6) searches for conjunctions of binary predictors used in decision trees. [Rapp et al., §4](https://epub.ub.uni-muenchen.de/91737/1/2006.13346v1.pdf#page=8) greedily extend conjunctions of conditions using gradients and Hessians in multi-label rule boosting. [OC1, §3](https://sites.bu.edu/phenogeno/files/2014/06/A-System-for-induction-of-oblique-decision-trees.pdf) optimizes one hyperplane coefficient at a time with randomized escapes. [XGBoost, §§2–3](https://kdd.org/kdd2016/papers/files/rfp0697-chenAemb.pdf) establishes regularized second-order scoring and approximate threshold proposals. Each is a precedent for part of the search.

**Recovery from forests.** [Basu et al., iRF and simulations](https://www.stat.berkeley.edu/~yugroup/pubs/BBKY_2017_iRF_preprint.pdf#page=19) iteratively reweight variables, then mine decision paths using randomized intersections. Their thresholded XOR examples include settings designed to retain marginal information. [Signed iRF](https://arxiv.org/abs/1810.07287) pools paths sharing variable identities and inequality directions across different cut values. [Behr et al. (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9295780/) prove interaction recovery for LSSFind under assumptions including nonoverlapping basic interactions. [Vuk et al.](https://arxiv.org/abs/2512.11081) extend path-based recovery to locally important signed features. These guarantees do not establish recovery of cut points for a balanced parity in a finite boosting pilot.

## What 198 tests

The [implementation](../../src/boostpaths/route_alignment.py) screens three- and four-column sign products at **shared** anchors 5, 8 and 11 on a 16-unit bin scale. These are positions in a discretized representation, with no guarantee of exact empirical quantiles. The [packed score](../../src/boostpaths/bit_screen.py) ranks subsets on up to 512 rows, retaining up to two per order and anchor. On up to 2,048 rows including that pilot, the algorithm profiles out a common Newton intercept and scores a ridge-penalized sign coefficient. At fixed support, two optional sweeps optimize individual cuts via signed gradient and Hessian histograms. Neither exhaustive joint optimization nor convergence follows.

Multiplying signs gives XOR up to complementation. An AND rule instead singles out one corner. A parity score can respond to AND without identifying its logic. For independent uniform inputs, write $s_a=\prod_j(2\mathbf1\{U_j\ge a_j\}-1)$. Two signs disagree on an interval of length $|a_j-t_j|$, so independence gives

$$
\operatorname{Cov}(s_a,s_t)=
\prod_j (1-2|a_j-t_j|)-
\prod_j(1-2a_j)\prod_j(1-2t_j).
$$

This explains why mismatched anchors can eliminate a true subset before refinement. It describes unweighted population covariance, with no screening guarantee for correlated inputs or changing Hessians.

The [plan](plan.md) tests whether such refinement improves risk beyond coarse screening on shifted interactions. The winning map enters ordinary [routing competition](../../src/boostpaths/aligned_routes.py). A changed map can affect other predicates, and it need never produce the nominated split. The logarithmic charge is heuristic because the pilot is reused and further cuts are searched. Results after 197 are exploratory.

The strongest follow-up would compare against a matched-budget multistart search, a direct conjunction search and an exhaustive cut grid on small supports. Record shortlist recall, cut error conditional on inclusion, actual split use, held-out risk and CPU separately. Include mixed cut locations, null labels and balanced XOR alongside AND. The defensible question is the incremental value of the search schedule within a fixed booster. No priority claim is warranted.
