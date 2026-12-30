# 150. Finite Shapley operator norm certificate

Compute the squared induced norm of the Shapley linear map from the maximum absolute error over **all** coalitions to Euclidean attribution error, separately for 1 through 8 players. The empty coalition can have nonzero error. There is no assumption of monotonicity or independence. All calculations that decide a maximum use integers.

An exploratory calculation suggested the answers before this protocol was written. Freezing records the proof procedure for reproducibility. This is a deterministic calculation with no fitted models, sampled data, confidence intervals or claims of prospective statistical evidence.

1. Enumerate sorted families of positive proper subsets with opposite complement signs and necessary shift, disjoint union and full union intersection rules. These rules may admit extra games. Every such game is feasible for the unrestricted norm.
2. Independently encode forbidden sign patterns as clauses, using partitions into three blocks. Require agreement on every retained game, including nonwinners.
3. Use integer columns of the Shapley map multiplied by the dimension factorial. Independently recompute the vector for every game by marginal differences. Check efficiency, reduce the maximum squared norm as a rational and retain the numerically smallest maximizing bitset.
4. For dimensions 1 through 4 test against every vertex of the game cube including arbitrary endpoint signs. In dimension 5 test all complementary signs with fixed antipodal endpoints. Check rejection of missing or repeated records.
5. Archive sorted games, totals and witnesses. The default check verifies the archive from clauses and marginal differences. Replay additionally regenerates the first enumeration and compares all games. Any discrepancy fails the check. The computation is single-threaded and uses only the Python standard library. The test runner uses pytest.

The theorem concerns arbitrary bounded games. Sparse additive models inherit an upper bound by linearity and dummy players. For a particular fitted model the exact error may be much smaller.
