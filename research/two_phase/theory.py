"""Fixed partitions. Exact finite sums over the training label counts and scalar checks.

Run from the repository root with the regularization environment:
    python research/two_phase/theory.py
All data are generated in memory. NumPy and SciPy suffice. No study imports.
"""
from pathlib import Path
import csv
from itertools import product
from math import sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, logsumexp, softmax

OUT = Path(__file__).parent
ETA = .08
CUT = 33
END = 65
MODES = ("plain", "shrink", "late", "reset")
SIGNALS = (0., .1, .4, .8, .98)
SNRS = (0., 1., 8., 20., 64.)
TOL = 1e-12


def write(stem, rows):
    with (OUT / ("theory_" + stem + ".csv")).open("w", encoding="utf-8", newline="") as out:
        wr = csv.DictWriter(out, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def scalar(h, mode, end=END):
    # Independent forward iteration on target 1.
    z = v = 0.
    steps = []
    for t in range(1, end + 1):
        w = ETA*h*(1-z)
        if 2 <= t <= CUT and mode in ("push", "fast"):
            v = 1.25*w - (.25*v if mode == "push" else 0.)
        elif t <= CUT or mode == "plain":
            v = w
        elif mode == "shrink":
            v = w/3
        else:
            assert mode in ("late", "reset", "push", "fast")
            if mode == "reset" and t == CUT + 1:
                v = 0.
            v = (w + 2*v)/5
        z += v
        steps.append(z)
    return np.array(steps)


def closed(h, n, reset=False):
    a = ETA*h
    g, m = a/3, .4
    trace = 1 + m - (1-m)*g
    root = sqrt(trace**2 - 4*m)
    hi, lo = (trace + root)/2, (trace - root)/2
    b = 0. if reset else a/(1-a)
    c = (1 - (1-m)*g - m*b - lo)/(hi-lo)
    e = c*hi**n + (1-c)*lo**n
    return e, hi, lo


def scalar_table():
    out = []
    for h in (.1, .25, .5, 1., 1.5, 2., 3., 4.):
        a = ETA*h
        n = np.arange(1, 2001)
        warm, hi, lo = closed(h, n)
        reset = closed(h, n, reset=True)[0]
        shrink = (1-a/3)**n
        cut_e = (1-a)**CUT
        assert np.all((warm > 0) & (warm < shrink))
        cross = int(n[reset < shrink][0])
        for mode, e in zip(("late", "reset", "shrink"), (warm, reset, shrink), strict=True):
            np.testing.assert_allclose(scalar(h, mode)[CUT:], 1-cut_e*e[:END-CUT],
                                       atol=3e-14, rtol=0.)
        j = END-CUT-1
        e_l, e_s, e_r = cut_e*warm[j], cut_e*shrink[j], cut_e*reset[j]
        coeff = (2-e_l-e_s)*cut_e*(shrink[j]-warm[j])
        derivative = .4*(hi**(j+1) - lo**(j+1))/(hi-lo)
        critical = (reset[j]-shrink[j])/derivative
        np.testing.assert_allclose(warm[j], reset[j]-derivative*a/(1-a), atol=1e-14, rtol=0.)
        out.append(dict(h=h, root_large=hi, root_small=lo, e33=cut_e, e65_late=e_l,
                        e65_shrink=e_s, e65_reset=e_r, reset_first_faster=cross,
                        carry_threshold=critical, carry_fraction_threshold=critical*(1-a)/a,
                        snr_optimum_at_33=1/cut_e-1, snr_late_vs_shrink=2/(e_l+e_s)-1,
                        snr_late_vs_stop=2/(e_l+cut_e)-1, delta_V_per_variance=coeff))
    return out


def late_shape(z):
    # z is a sequence including step zero, 1D scalar response.
    v = np.diff(z, axis=0)
    movement = np.abs(v[CUT:]).sum()
    return (np.abs(np.diff(v[CUT-1:])).sum()/movement,
            1-abs(z[-1]-z[CUT])/movement)


def phase_table():
    rows = []
    for mode in (*MODES, "push", "fast"):
        z = np.r_[0., scalar(1., mode)]
        if mode == "push":
            assert np.all(z[2:CUT+1] < scalar(1., "plain")[1:CUT])
            assert np.all(z[2:CUT+1] < scalar(1., "fast")[1:CUT])
        knots = z[CUT::2]
        u = np.linspace(0., 1., 17)
        err = knots - ((1-u)*knots[0] + u*knots[-1])
        h, s = late_shape(z)
        rows.append(dict(mode=mode, gain1=z[1], gain33=z[CUT], gain65=z[END],
                         threshold_early=2/(2-z[1]-z[CUT])-1,
                         threshold_late=2/(2-z[CUT]-z[END])-1,
                         H=h, S=0. if abs(s)<TOL else s,
                         D_factor=np.mean(np.abs(err[1:-1]))))
    return rows


def regression(n):
    rows = []
    noise = 1.
    var = noise/n
    for snr in SNRS:
        theta = sqrt(snr*var)
        for mode in MODES:
            f = np.r_[0., scalar(1., mode)]
            b, v = (1-f)**2*theta**2, f**2*var
            r = noise + b + v
            # A second calculation: symmetric two-point error is enough for MSE.
            np.testing.assert_allclose(
                r, noise + np.mean((f[:, None]*(theta+sqrt(var)*np.array([-1, 1]))-theta)**2,
                                   axis=1), atol=1e-14, rtol=0.)
            hh, ss = late_shape(f)
            ss = 0. if abs(ss) < TOL else ss
            rows.extend(summary(n, 1, snr, mode, noise, b, v, r, hh, ss, 0))
    return rows


def sorted_counts(total, length, low=0):
    if length == 1:
        if total >= low:
            yield (total,)
        return
    for x in range(low, total//length + 1):
        for rest in sorted_counts(total-x, length-1, x):
            yield (x, *rest)


def counts(n, k):
    # First class distinguished. Other classes exchangeable, so enumerate orbits.
    c = np.array([(j, *rest) for j in range(n+1)
                  for rest in sorted_counts(n-j, k-1)], dtype=int)
    mult = np.array([gammaln(k) - gammaln(np.bincount(x)+1).sum() for x in c[:, 1:]])
    coef = gammaln(n+1)-gammaln(c+1).sum(axis=1)+mult
    p = np.full((len(SIGNALS), k), 1.) * ((1-np.array(SIGNALS))[:, None]/k)
    p[:, 0] += SIGNALS
    weights = np.exp(coef[None, :] + np.log(p) @ c.T)
    np.testing.assert_allclose(weights.sum(1), 1., atol=3e-14, rtol=0.)
    np.testing.assert_allclose(weights @ c[:, 0], n*p[:, 0], atol=1e-12, rtol=0.)
    return c/n, p, weights


def class_risks(z, p, weights):
    # Sum over the permutations of non-distinguished classes before averaging
    # logits. Using the mean of sorted logit coordinates would be incorrect.
    avg_z = np.column_stack((z[:, 0], np.repeat(z[:, 1:].mean(1, keepdims=True),
                                                z.shape[1]-1, axis=1)))
    center = weights @ avg_z
    center_prob = softmax(center, axis=1)
    entropy = -(p*np.log(p)).sum(1)
    b = (p*np.log(p/center_prob)).sum(1)
    log_norm = logsumexp(z, axis=1)
    v = weights @ log_norm - logsumexp(center, axis=1)
    r = np.sum(weights * (log_norm[None, :] - p @ z.T), axis=1)
    np.testing.assert_allclose(r, entropy + b + v, atol=2e-13, rtol=0.)
    assert np.all(b > -1e-13) and np.all(v > -1e-13)
    return b, v, r


def classifier(n, k):
    freq, p, weights = counts(n, k)
    entropy = -(p*np.log(p)).sum(1)
    rows = []
    z = np.zeros_like(freq)
    early = [class_risks(z, p, weights)]
    for _ in range(CUT):
        prev = ETA*k*(freq-softmax(z, axis=1))
        z += prev
        early.append(class_risks(z, p, weights))
    z0, prev0 = z.copy(), prev.copy()
    for mode in MODES:
        risk = list(early)
        z, prev = z0.copy(), prev0.copy()
        tv, bend = np.zeros(len(z)), np.zeros(len(z))
        for t in range(CUT+1, END+1):
            w = ETA*k*(freq-softmax(z, axis=1))
            if mode == "plain":
                step = w
            elif mode == "shrink":
                step = w/3
            elif mode == "reset" and t == CUT+1:
                step = w/5
            else:
                step = (w + 2*prev)/5
            tv += np.linalg.norm(step, axis=1)
            bend += np.linalg.norm(step-prev, axis=1)
            z += step
            prev = step
            risk.append(class_risks(z, p, weights))
        assert np.max(np.abs(z.sum(axis=1))) < 1e-12
        h = np.divide(bend, tv, out=np.zeros_like(tv), where=tv>TOL)
        s = 1-np.divide(np.linalg.norm(z-z0, axis=1), tv, out=np.ones_like(tv),
                        where=tv>TOL)
        s[np.abs(s) < TOL] = 0.
        for j, signal in enumerate(SIGNALS):
            b, v, r = np.array(risk)[:, :, j].T
            rows.extend(summary(n, k, signal, mode, entropy[j], b, v, r,
                                weights[j] @ h, weights[j] @ s, len(freq)))
    return rows


def summary(n, k, signal, mode, irreducible, b, v, r, h, s, states):
    # Include the null predictor in the stopping comparison.
    best = int(np.argmin(r))
    return [dict(leaf_n=n, K=k, signal=signal, mode=mode, states=states,
                 irreducible=irreducible, B33=b[CUT], V33=v[CUT], R33=r[CUT],
                 B65=b[END], V65=v[END], R65=r[END],
                 best_step=best, best_risk=r[best], H=h, S=s)]


def brute_check(rows):
    # Verify the reduction by symmetry against all ordered labels, not just
    # counts, at K=3, n=8, signal=.4. Direct softmax KL for B and V.
    y = np.array(list(product(range(3), repeat=8)))
    p = np.array([.6, .2, .2])
    w = p[y].prod(axis=1)
    labels = np.eye(3)[y]
    for mode in MODES:
        z = np.zeros((len(y), 3))
        prev = np.zeros_like(z)
        for t in range(1, END+1):
            step = (.24*(labels-softmax(z, axis=1)[:, None, :])).mean(axis=1)
            if t > CUT and mode != "plain":
                if mode == "shrink":
                    step /= 3
                elif mode == "reset" and t == CUT+1:
                    step /= 5
                else:
                    step = (step + 2*prev)/5
            z += step
            prev = step
        q = softmax(w @ z)
        prob = softmax(z, axis=1)
        b = p @ np.log(p/q)
        v = w @ np.log(q/prob) @ q
        r = -w @ np.log(prob) @ p
        row, = [a for a in rows if a["K"] == 3 and a["leaf_n"] == 8
                and a["signal"] == .4 and a["mode"] == mode]
        np.testing.assert_allclose([b, v, r], [row["B65"], row["V65"], row["R65"]],
                                   atol=1e-13, rtol=0.)


def differences(rows):
    out = []
    for x in rows:
        if x["mode"] != "late":
            continue
        peers = {y["mode"]: y for y in rows if all(y[a] == x[a] for a in
                                                   ("leaf_n", "K", "signal"))}
        shrink, reset = peers["shrink"], peers["reset"]
        out.append(dict(leaf_n=x["leaf_n"], K=x["K"], signal=x["signal"],
                        delta_B=x["B65"]-shrink["B65"], delta_V=x["V65"]-shrink["V65"],
                        delta_R=x["R65"]-shrink["R65"], delta_H=x["H"]-shrink["H"],
                        delta_S=x["S"]-shrink["S"],
                        late_minus_stop=x["R65"]-x["R33"],
                        late_minus_plain=x["R65"]-peers["plain"]["R65"],
                        reset_delta_V=reset["V65"]-shrink["V65"],
                        reset_delta_R=reset["R65"]-shrink["R65"]))
    return out


def tilted_moments(n, signal_energy, sigma2):
    """Three Gaussian integrals for a random inverse sample variance."""
    d = n-1
    lam = n*signal_energy/sigma2
    coeff = []
    for j in range(3):
        density = lambda q: .5*q**(d/2+j-2)*np.exp(-.5*lam*(1-q))
        value = quad(density, 0., 1., epsabs=1e-14, epsrel=1e-13)[0]
        # Expand exp(lam*q/2); use a long nonnegative series for verification.
        index = np.arange(2048)
        term = np.exp(-lam/2+index*np.log(lam/2)-gammaln(index+1)) if lam else (index==0)
        series = np.sum(term/(d+2*j+2*index-2))
        np.testing.assert_allclose(value, series, atol=2e-15, rtol=2e-12)
        coeff.append(value)
    c0, c1, c2 = coeff
    np.testing.assert_allclose(d*c1 + lam*c2, 1., atol=3e-14, rtol=0.)
    return d*c0/sigma2, c1/c0, c2/c0


def mean_start_table():
    """Balanced four-leaf check matching the synthetic regression signal."""
    rows = []
    targets = np.array([-1.6, -.4, .4, 1.6])/sqrt(1.36)
    signal = np.var(targets)
    sigma2 = 1.
    modes = dict(first=.08, stop=scalar(1., "plain")[CUT-1])
    modes.update({name: scalar(1., name)[-1] for name in MODES})
    for n in (64, 128, 256, 512):
        d0 = sigma2/n
        d1 = (len(targets)-1)*d0
        omega, k, ratio = tilted_moments(n, signal, sigma2)
        for mode, a in modes.items():
            b0 = signal*(1-a)**2
            v0 = d0 + a*a*d1
            b = omega*signal*(1-a*k)**2
            v = omega*(d0 + a*a*(d1*k+signal*(ratio-k*k)))
            r = omega*sigma2 + b + v
            rows.append(dict(N=n, mode=mode, A=a, w_mean=omega, kappa=k, ratio=ratio,
                             raw_B=b0, raw_V=v0, raw_R=sigma2+b0+v0,
                             B=b, V=v, R=r, raw_optimal_A=signal/(signal+d1),
                             optimal_A=signal*k/(signal*ratio+d1*k)))
    return rows


def check_mean_start(rows):
    """Check moments by fresh Gaussian labels, independently of integration."""
    theta = np.array([-1.6, -.4, .4, 1.6])/sqrt(1.36)
    checks = []
    for n in (64, 128):
        rng = np.random.default_rng([591903, n])
        aa = {x["mode"]: x for x in rows if x["N"] == n}
        draws = []
        for batch in range(256):
            arr = rng.standard_normal((1024, 4, n//4)) + theta[None, :, None]
            avg = arr.mean(axis=2)
            center = avg.mean(axis=1, keepdims=True)
            w = 1./arr.var(axis=(1, 2), ddof=1)
            risks = {}
            for mode, x in aa.items():
                f = center + x["A"]*(avg-center)
                if batch == 0:
                    # A second computation uses direct residuals with fixed masks.
                    z = center.copy()
                    v = 0.
                    end = {"first": 1, "stop": CUT}.get(mode, END)
                    for t in range(1, end+1):
                        step = ETA*(arr-z[:, :, None]).mean(axis=2)
                        if t > CUT and mode == "shrink":
                            v = step/3
                        elif t > CUT and mode in ("late", "reset"):
                            v = (step + (0 if t == CUT+1 and mode == "reset" else 2*v))/5
                        else:
                            v = step
                        z = z + v
                    np.testing.assert_allclose(f, z, atol=4e-15, rtol=2e-14)
                risks[mode] = 1 + np.mean((f-theta)**2, axis=1)
            draws.append(np.column_stack((w, risks["plain"]-risks["stop"],
                                         risks["late"]-risks["shrink"])))
        w, d1, d2 = np.concatenate(draws).T
        for x, y, d in (("plain", "stop", d1), ("late", "shrink", d2)):
            for metric, draw in (("raw_R", d), ("R", w*d)):
                exact = aa[x][metric]-aa[y][metric]
                est, se = draw.mean(), draw.std(ddof=1)/sqrt(len(draw))
                err = (est-exact)/se
                assert abs(err) < 5
                checks.append(dict(N=n, a=x, b=y, metric=metric, draws=len(draw),
                                   expectation=exact, estimate=est, se=se, z=err))
    return checks


if __name__ == "__main__":
    calc = scalar_table()
    rows = []
    for n in (8, 32):
        rows.extend(regression(n))
        for k in (2, 3, 8):
            rows.extend(classifier(n, k))
    brute_check(rows)
    delta = differences(rows)
    write("modes", calc)
    write("phases", phase_table())
    write("risks", rows)
    write("contrasts", delta)
    corrected = mean_start_table()
    write("mean_start", corrected)
    write("mean_check", check_mean_start(corrected))
    print("Scalar modes", len(calc), "risk rows", len(rows), "paired designs", len(delta))
    for k in (1, 2, 3, 8):
        a = [r for r in delta if r["K"] == k]
        print(k, {name: int(sum(r[name] > TOL for r in a)) for name in
                  ("delta_B", "delta_V", "delta_R", "reset_delta_V", "reset_delta_R")})
