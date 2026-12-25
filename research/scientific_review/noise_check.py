"""Fixed-node identities only. No training or claim of improved risk."""
import numpy as np
from scipy.special import ndtr

rng = np.random.default_rng(85593)
n, m = 128, 24
p = rng.uniform(.03,.85,n)
h, g = p*(1-p), p-rng.binomial(1,p)
left = rng.random((m,n)) < rng.uniform(.2,.8,(m,1))
left[1] = left[0]
beta, tau = 2., .25


def gains(grad):
    return sum((mask@grad)**2/(mask@h+beta) for mask in (left, ~left)) - grad.sum()**2/(h.sum()+beta)


def derivative():
    return 2*(sum(((mask@g)/(mask@h+beta))[:,None]*mask
                  for mask in (left, ~left)) - g.sum()/(h.sum()+beta))


if __name__ == "__main__":
    v = rng.normal(size=n)
    jac = derivative()
    np.testing.assert_allclose((gains(g+.5*v)-gains(g-.5*v)), jac@v, atol=1e-10)
    np.testing.assert_allclose(jac[0],jac[1])
    q, b = gains(g), jac*np.sqrt(h)
    assert np.sum(q>0) >= 2
    i,j = np.argsort(q)[-2:][::-1]
    sigma = tau*np.linalg.norm(b[i]-b[j])
    assert sigma>0 and q[i]>q[j]
    expected = ndtr(-(q[i]-q[j])/sigma)
    count = 0
    draws = 200000
    for _ in range(draws//1000):
        eps = rng.standard_normal((n,1000))
        values = q[:,None] + tau*b@eps
        np.testing.assert_allclose(values[0],values[1],atol=1e-12)
        count += np.sum(values[j]>values[i])
        for frac in [0.,.05,.2,1.]:
            eligible = (q>0)&(q>=(1-frac)*q.max())
            win = np.argmax(np.where(eligible[:,None],values,-np.inf),axis=0)
            assert (q[win]>0).all() and (q[win]>=(1-frac)*q.max()).all()
    assert abs(count/draws-expected)<6*np.sqrt(expected*(1-expected)/draws)+1/draws
    print(f"Q1={q[i]:.8f} Q2={q[j]:.8f} sigma={sigma:.8f} theory={expected:.8f} MC={count/draws:.8f}")
