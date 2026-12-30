"""Detect a fourth-order condition. Continue splitting below it and audit one row."""
import numpy as np
from scipy.special import expit
from boostpaths.route_profiles import estimator
from boostpaths.subtree_trace import trace


def sample(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,24))
    parity = np.prod(np.sign(x[:,[0,1,2,3]]),axis=1)
    f = 2.*parity + np.where(parity>0,1.3*np.sign(x[:,4]),1.3*np.sign(x[:,5]))
    return x, (rng.random(n)<expit(f)).astype(int)


def main():
    x,y = sample(6400,188)
    z,target = sample(1000,189)
    groups = np.arange(x.shape[1])
    m = estimator("shared",random_state=17,n_estimators=64).fit(x,y,groups=groups)
    logits = m.decision_function(z)
    bias,trees = trace(m,z[0])
    base,phi = m.explain(z[:4],reference=x[0],groups=groups)
    np.testing.assert_allclose(bias+sum(t.contribution for t in trees), logits[0],rtol=0.,atol=1.e-11)
    np.testing.assert_allclose(base+phi.sum(axis=1),logits[:4],rtol=0.,atol=1.e-11)
    chosen = max((t for t in trees if t.continues and set(t.decisions[0].columns)=={0,1,2,3}),
                 key=lambda t:abs(t.contribution))
    print("Held-out log loss",np.mean(np.logaddexp(0.,logits)-target*logits))
    print("Class 1 probability",m.predict_proba(z[:1])[0,1],"logit",logits[0])
    print("Reference logit",float(np.asarray(base).item()),"contributions",phi[0])
    print("Weighted intercept",bias,"tree count",len(trees))
    print("Example path",chosen.path,"tree",chosen.tree,"weighted increment",chosen.contribution)
    for d in chosen.decisions:
        print(d)


if __name__=="__main__":
    main()
