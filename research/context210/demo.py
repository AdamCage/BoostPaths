"""Train two small illustrative classifiers, then verify the exact reference sum."""
import numpy as np
from sklearn.metrics import log_loss
from boostpaths.fast_routes import CompiledAligned
from boostpaths.scale_paths import ScalePathBoost
from boostpaths.projected_paths import ProjectedRouteBoost

def generate(n=5000,seed=220101):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,10))
    s = np.where(x>0.,1.,-1.)
    u = s[:,:4].prod(axis=1)
    f = 1.5*u+1.4*np.where(u>0.,s[:,4],s[:,5])
    y = (rng.random(n)<1./(1.+np.exp(-f))).astype(int)
    return x,y


def demo():
    x,y = generate()
    train,test = x[:4000],x[4000:]
    groups = np.arange(x.shape[1])
    val = np.arange(3200,4000)
    for cls in (ScalePathBoost,ProjectedRouteBoost):
        model = cls(n_estimators=64,random_state=42).fit(train,y[:4000],validation_indices=val,groups=groups)
        snapshot = CompiledAligned().capture(model)
        raw = model.decision_function(test)
        np.testing.assert_array_equal(raw,snapshot.decision_function(test))
        b,v = snapshot.explain(test[:32],reference=train[0],groups=groups)
        np.testing.assert_allclose(b+v.sum(axis=1),raw[:32],atol=1.e-10,rtol=0.)
        print(cls.__name__, "test loss",round(log_loss(y[4000:],snapshot.predict_proba(test)),6))
        print("rounds",model.rounds_.tolist(), "weights",model.weights_.round(3))
        print("first prediction",round(raw[0],6),"reference",round(b,6),"effects",v[0].round(4))


if __name__=="__main__":
    demo()
