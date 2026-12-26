"""Independent finite calculations for local phases, no experiment modules.

Run in the repository root with the regularization environment:
    python research/local_phase/theory.py
"""
from itertools import product
from pathlib import Path
import csv
import numpy as np
from scipy.special import expit, softmax, logsumexp, ndtr
from scipy.stats import binom

OUT = Path(__file__).parent
T = 65
ETA = .08
C = .15
GRID = np.r_[0, 1:66:4]
TARGETS = {
    1: np.array([.8, 1.2]),
    2: np.array([19., 29.])/32,
    3: np.array([20., 28.])/32,
    8: np.array([11., 25.])/32,
}


def write(stem, rows):
    with (OUT / ("theory_" + stem + ".csv")).open("w", encoding="utf-8", newline="") as out:
        wr = csv.DictWriter(out, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def risk(k, z, p):
    # For classification, z is log(probability of the distinguished label /
    # probability of any one of the other (equally likely) labels).
    if k == 1:
        return 1+(z-p)**2
    return np.logaddexp(z, np.log(k-1))-p*z


def gradient(k, z, p):
    if k == 1:
        return ETA*(p-z)
    return ETA*k*k/(k-1)*(p-expit(z-np.log(k-1)))


def projected(k, pairs, rule="prox", independent=False):
    """Fixed leaf, two cells of equal mass. 'independent' gives them separate leaves."""
    z = np.zeros(pairs.shape, dtype=float)
    path = [z.copy()]
    for t in range(1, T+1):
        g = np.where(t <= pairs, 1., C)
        w = gradient(k, z, TARGETS[k])
        if independent:
            step = w
        else:
            den = np.sum(g if rule=="prox" else g**2, axis=1, keepdims=True)
            step = g*np.sum(g*w, axis=1, keepdims=True)/den
        z += step
        path.append(z.copy())
    return np.stack(path, axis=0)


def verify_full(k, pairs, expected):
    """Independent check with explicit 128 training rows, centered K logits, no collapse."""
    strata = np.tile(np.repeat([0, 1], 32), 2)
    if k == 1:
        # +/-1 noise with cell mean zero, symmetric signal on the other leaf.
        y = (np.tile([-1., 1.], 64) +
             np.repeat([1., -1.], 64)*TARGETS[k][strata])[:, None]
        start = np.full_like(y, y.mean())
    else:
        def counts(j, target_class):
            m = round(32*TARGETS[k][j])
            return [m if index == target_class else (32-m)//(k-1) for index in range(k)]
        labs = np.concatenate([np.repeat(np.arange(k), counts(j, a))
                               for a, j in product(range(2), range(2))])
        y = np.eye(k)[labs]
        start = np.zeros_like(y)
    assert y.shape == (128, k)
    for pair, answer in zip(pairs, expected, strict=True):
        z = start.copy()
        for t in range(1, T+1):
            g = np.where(t <= pair[strata], 1., C)[:, None]
            w = ETA*k*(y-(softmax(z, axis=1) if k>1 else z))
            step = np.zeros_like(z)
            for leaf in (slice(64), slice(64, None)):
                coef = np.average(w[leaf], axis=0, weights=g[leaf, 0])
                step[leaf] = g[leaf]*coef
            np.testing.assert_allclose((step*w).sum(), np.sum(step**2/g),
                                       rtol=2e-13, atol=1e-14)
            z += step
        if k == 1:
            val = np.mean((y-z)**2)
        else:
            val = np.mean(logsumexp(z, axis=1)-(z*y).sum(axis=1))
        np.testing.assert_allclose(val, answer, rtol=0., atol=2e-13)


def phase_table(k):
    tau = np.array(list(product(GRID, repeat=2)))
    pos = np.flatnonzero((tau == T).all(axis=1)).item()
    same = np.flatnonzero(tau[:, 0] == tau[:, 1])
    path = projected(k, tau)
    plain = path[:, pos, :]
    p = TARGETS[k]
    losses = risk(k, plain, p)
    # Opposite signs also hold at each individual step, with no averaging.
    tail = np.diff(losses[21:], axis=0)
    assert np.all(tail[:, 0] > 0) and np.all(tail[:, 1] < 0)
    full = losses[GRID]
    hard = plain[tau, np.arange(2)]
    post = C*plain[-1]+(1-C)*hard
    hard_vals = risk(k, hard, p).mean(1)
    post_vals = risk(k, post, p).mean(1)
    joint = risk(k, path[-1], p).mean(1)
    ls = projected(k, tau, "ls")
    ls_vals = risk(k, ls[-1], p).mean(1)
    rich_path = projected(k, tau[[pos]], independent=True)
    rich = risk(k, rich_path[-1, 0], p).mean()
    np.testing.assert_allclose(ls_vals[same], joint[pos], atol=1e-13, rtol=0.)
    h_best, p_best, j_best = [int(np.argmin(a)) for a in (hard_vals, post_vals, joint)]
    ids = dict(plain=pos, hard_global=same[hard_vals[same].argmin()],
               hard_local=h_best, post_global=same[post_vals[same].argmin()], post_local=p_best,
               prox_global=same[joint[same].argmin()], prox_local=j_best,
               prox_hard_choice=h_best, prox_post_choice=p_best,
               prox_swap=np.flatnonzero((tau==tau[j_best,::-1]).all(1)).item(),
               ls_local=ls_vals.argmin(), separate_leaves=pos)
    rows = []
    for name, ix in ids.items():
        a, b = map(int,tau[ix])
        vals = (hard_vals if name.startswith("hard") else post_vals if name.startswith("post")
                else ls_vals if name=="ls_local" else joint)
        value = float(rich if name=="separate_leaves" else vals[ix])
        rows.append(dict(K=k, choice=name, tau_A=a, tau_B=b, risk=value,
                         minus_plain=value-joint[pos], minus_prox_global=value-joint[ids["prox_global"]]))
    indices = sorted(set(ids.values()))
    verify_full(k, tau[indices], joint[indices])
    # Explicit solution for the regression example on the one-change subfamily.
    if k == 1:
        subset = tau[:, 1] == T
        u = tau[subset, 0]
        f = 1-(1-ETA)**u
        lam = (1+C*C)/(1+C)
        size = (1-(1-ETA*lam)**(T-u))*(C*(p[0]-f)+(p[1]-f))/(1+C*C)
        closed = f[:, None]+size[:, None]*np.array([C, 1.])
        np.testing.assert_allclose(path[-1, subset], closed, atol=1e-14, rtol=0)
    intervals = []
    for j in range(len(GRID)-1):
        delta = full[j+1]-full[j]
        oracle = (np.mean(np.abs(delta))-abs(delta.mean()))/2
        intervals.append(dict(K=k, start=GRID[j], end=GRID[j+1], delta_A=delta[0],
                              delta_B=delta[1], oracle_gain=oracle,
                              opposing=int(delta[0]*delta[1]<0)))
    return rows, intervals


def noisy_action(k, m):
    """Diagnostic: choosing between two frozen predictions from m new labels."""
    p = TARGETS[k]
    path = projected(k, np.array([[T, T]]))[:, 0, 0]
    f, z = path[33], path[65]
    delta = z-f
    assert delta>0
    boundary = ((f+z)/2 if k==1 else
                (np.logaddexp(z, np.log(k-1))-np.logaddexp(f, np.log(k-1)))/delta)
    diff = risk(k, z, p)-risk(k, f, p)
    if k == 1:
        # Gaussian noise variance 1. This models new diagnostic labels.
        take = ndtr((p-boundary)*np.sqrt(m))
        sd = np.full_like(p, 2*delta/np.sqrt(m))
    else:
        take = binom.sf(int(np.floor(boundary*m)), m, p)
        sd = delta*np.sqrt(p*(1-p)/m)
    error = np.where(diff<0,1-take,take)
    available = min(0.,diff.mean())-np.minimum(diff,0).mean()
    regret = np.mean(abs(diff)*error)
    return dict(K=k,m=m,old=f,new=z,boundary=boundary,delta_A=diff[0],delta_B=diff[1],
                sd_A=sd[0],sd_B=sd[1],error_A=error[0],error_B=error[1],
                possible=available,regret=regret,gain=available-regret)


def sign_example():
    a, b = [1-(1-ETA)**t for t in (33, 65)]
    rows = []
    for snr in (0., 1., 4., 16., 32., 64.):
        theta = np.sqrt(snr)
        # Z is the training leaf average, variance 1 in these units.
        improves = ndtr(theta*(2/(a+b)-1))-ndtr(-theta)
        expected = (b-a)*((a+b)*(1+snr)-2*snr)
        rows.append(dict(snr=snr,improves=improves,delta=expected))
    return rows


if __name__ == "__main__":
    calculations, signs, choice = [], [], []
    for k in TARGETS:
        rows, intervals = phase_table(k)
        calculations.extend(rows)
        signs.extend(intervals)
        choice.extend(noisy_action(k,m) for m in (1, 4, 8, 16, 32, 64, 128, 512))
    write("policies",calculations)
    write("intervals",signs)
    write("estimation",choice)
    write("signs",sign_example())
    print(len(calculations), "policies,", len(signs), "intervals,", len(choice), "noisy decisions")
