"""Inspect the actual numeric thresholds in one trained, non-terminal multivariate rule."""
import numpy as np
from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.route_rules import regions
from boostpaths.subtree_trace import trace
from research.vary199.run import sample


def main():
    (x,y,z,_,_,valid,groups),signal,_ = sample("varying",199011)
    m = AlignedRouteBoost(n_estimators=128,random_state=199011)
    m.fit(x,y,validation_indices=valid,groups=groups)
    bias,trees = trace(m,z[0])
    target = m.decision_function(z[:1])[0]
    base,phi = m.explain(z[:1],reference=x[0],groups=groups)
    np.testing.assert_allclose(base+phi.sum(),target,atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(bias+sum(t.contribution for t in trees),target,atol=1.e-10,rtol=0.)
    print("True interacting columns",signal[:5])
    print("Probability",m.predict_proba(z[:1])[0,1],"logit",target)
    print("Reference logit",float(np.asarray(base).item()),"five largest field effects")
    for j in np.argsort(-abs(phi[0]))[:5]:
        print(f"  x[{j}] {phi[0,j]:+.8f}")
    chosen = max((t for t in trees if t.continues and t.decisions[0].family=="four"),
                 key=lambda t:abs(t.contribution))
    print("Path",chosen.path,"tree",chosen.tree,"weighted logit increment",chosen.contribution)
    for d in chosen.decisions:
        boxes = list(regions(m,chosen.path,chosen.tree,d.depth,d.parent))
        match, = [b for b in boxes if b.contains(z[0])]
        assert match.branch==d.branch
        print(f"  level {d.depth}, branch {d.branch}, {d.family}",match.describe())


if __name__=="__main__":
    main()
