"""Train an XOR-root example, inspect one real path and verify two exact logit sums."""
import numpy as np
from scipy.special import expit
from boostpaths.mixed_subtree import MixedSubtreeBoost
from boostpaths.subtree_trace import trace


def sample(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    xor = (x[:,0]>0) != (x[:,1]>0)
    logits = np.where(xor, 2.+1.4*np.sign(x[:,2]), -2.+1.4*np.sign(x[:,3]))
    return x, (rng.random(n)<expit(logits)).astype(int)


def main():
    x,y = sample(3200,187)
    z,target = sample(1000,188)
    m = MixedSubtreeBoost(n_estimators=64, schedule="half", random_state=17).fit(x,y)
    logits = m.decision_function(z)
    bias, trees = trace(m,z[0])
    base, phi = m.explain(z[:1],reference=x[0])
    np.testing.assert_allclose(bias+sum(t.contribution for t in trees), logits[0],rtol=0.,atol=1.e-11)
    np.testing.assert_allclose(base+phi.sum(), logits[0],rtol=0.,atol=1.e-11)
    chosen = max((t for t in trees if t.continues and set(t.decisions[0].columns)=={0,1}),
                 key=lambda t:abs(t.contribution))
    print("Held-out log loss", np.mean(np.logaddexp(0.,logits)-target*logits))
    print("Row 0", z[0])
    print("Class 1 probability", m.predict_proba(z[:1])[0,1], "logit", logits[0])
    print("Reference logit", float(np.asarray(base).item()), "contributions", phi[0])
    print("Weighted intercept", bias, "tree count",len(trees))
    print("Example path",chosen.path,"tree",chosen.tree,"weighted increment",chosen.contribution)
    for decision in chosen.decisions:
        print(decision)


if __name__ == "__main__":
    main()
