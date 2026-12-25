"""Binary temporal evaluation and univariate drift. See research/temporal-metrics.md."""
from math import log

import numpy as np
from scipy.special import expit

SLOPE_RIDGE = 1e-6  # added to the *mean* loss, original logit scale
PSI_FLOOR = 1e-6


def _auc(z, positive, count):
    """Mann–Whitney probability with half credit for each tied pair."""
    # Search the smaller group in the sorted larger one. Reversing class
    # roles and the score preserves concordance and all ties.
    if count > len(z) - count:
        majority, minority = np.sort(-z[positive]), -z[~positive]
    else:
        majority, minority = np.sort(z[~positive]), z[positive]
    left = np.searchsorted(majority, minority, side="left")
    right = np.searchsorted(majority, minority, side="right")
    return float((left.sum() + right.sum()) / (2 * count * (len(z) - count)))


def _slope(y, z, rate):
    """Two-variable Newton solve with a free intercept and a weak slope ridge."""
    if z.min() == z.max():
        return 0.
    # Centre to keep the cross term small. Scaling changes the ridge weight
    # so the regularised parameter is still the slope of the original logit.
    x = z - z.mean()
    scale = max(1., float(np.max(np.abs(x))))
    x /= scale
    xx = x*x
    ridge = (len(y) * SLOPE_RIDGE / scale) / scale
    a = log(rate / (1. - rate))
    sign = 1.-2.*y
    # At (logit(rate), 0) the intercept score and cross term vanish.
    b = np.dot(x, y-rate) / (rate * (1.-rate) * xx.sum() + ridge)
    # A first step on imbalanced, almost separated data can overshoot.
    b = min(1.5, max(-1.5, b))
    for _ in range(100):
        linear = a + b*x
        # Signed residuals preserve tiny negative gradients for y=1 even
        # when 1-expit(linear) would round to zero under separation.
        residual = expit(sign*linear)
        w = residual * (1.-residual)
        residual *= sign
        h0 = w.sum()
        if h0 <= 0.:
            break
        h1 = np.dot(w, x)
        denom = np.dot(w, xx) - h1 * (h1 / h0)
        if denom < 1e-8 * ridge:
            # Recover a near-zero weighted variance without cancellation.
            denom = np.dot(w, (x - h1/h0)**2)
        ga = residual.sum()
        gb = np.dot(residual, x) + ridge*b
        db = (gb - h1 * (ga/h0)) / (denom + ridge)
        da = (ga - h1*db) / h0
        length = abs(da) + abs(db)
        if length <= 1e-9 * (1. + abs(a) + abs(b)):
            return float((b-db) / scale)
        if 1.5 < length <= 3.:
            da *= 1.5 / length
            db *= 1.5 / length
        elif length > 3.:
            # Along this direction the linear predictor changes by at most
            # length. Small Newton steps decrease logistic risk directly.
            initial = np.logaddexp(0., sign*linear).sum() + .5*ridge*b*b
            while length > 1.5:
                trial = np.logaddexp(0., sign*((a-da) + (b-db)*x)).sum()
                if trial + .5*ridge*(b-db)**2 <= initial - 1e-4*(da*ga + db*gb):
                    break
                da *= .5
                db *= .5
                length *= .5
        a -= da
        b -= db
    raise ArithmeticError("Calibration slope failed to converge")


def metrics(y, z):
    """Score one period of finite logits with both binary outcomes present."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if (y.ndim != 1 or y.shape != z.shape or not len(y) or not np.isfinite(z).all()
            or not ((y == 0.) | (y == 1.)).all()):
        raise ValueError("Expected aligned one-dimensional binary outcomes and finite logits")
    positive = y == 1.
    count = int(positive.sum())
    if count == 0 or count == len(y):
        raise ValueError("AUC and calibration require both classes in each period")
    rate = count / len(y)
    auc = _auc(z, positive, count)
    p = expit(z)
    predicted = float(p.mean())
    return dict(loss=float(np.logaddexp(0., np.where(positive, -z, z)).mean()),
                auc=auc, gini=2.*auc - 1., brier=float(np.mean((p-y)**2)),
                calibration=predicted - rate, slope=_slope(y, z, rate),
                rate=rate, predicted=predicted)


def gaps(losses):
    """Summarise four Log Loss values in train, validation, test, holdout order."""
    values = np.asarray(losses, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Expected four finite losses in train, val, test, holdout order")
    train, val, test, holdout = values.tolist()
    return dict(fit=val-train, future=holdout-test, total=holdout-train,
                spread=float(values.std(ddof=0)), span=float(np.ptp(values)),
                worst=max(train, val, test, holdout))


def _cuts(sorted_train):
    """Choose nonempty training bins without breaking blocks of equal values."""
    n = len(sorted_train)
    ranks = np.flatnonzero(sorted_train[1:] != sorted_train[:-1]) + 1
    if len(ranks) > 9:
        # Nearest achievable decile ranks, breaking exact ties downward.
        target = n * np.arange(1, 10)
        pos = np.searchsorted(10*ranks, target)
        lower = ranks[np.maximum(pos-1, 0)]
        upper = ranks[np.minimum(pos, len(ranks)-1)]
        ranks = np.unique(np.where(target - 10*lower <= 10*upper - target, lower, upper))
    return sorted_train[ranks-1]


def _shares(values, lower, upper):
    # A bin below the training minimum, right-closed interior bins ending
    # at the training maximum, and a bin strictly above the training maximum.
    cumulative = np.empty(len(upper)+3, dtype=np.int64)
    cumulative[0] = 0
    cumulative[1] = np.searchsorted(values, lower, side="left")
    cumulative[2:-1] = np.searchsorted(values, upper, side="right")
    cumulative[-1] = len(values)
    shares = np.maximum(np.diff(cumulative) / len(values), PSI_FLOOR)
    return shares / shares.sum()


def drift(X_train, X_period):
    """Unweighted mean and maximum of feature-wise PSI and two-sample KS."""
    A = np.asarray(X_train, dtype=np.float64)
    B = np.asarray(X_period, dtype=np.float64)
    if (A.ndim != 2 or B.ndim != 2 or not A.size or not B.size
            or A.shape[1] != B.shape[1] or not np.isfinite(A).all()
            or not np.isfinite(B).all()):
        raise ValueError("Expected finite nonempty matrices with matching feature counts")
    n, m = len(A), len(B)
    train_counts = np.arange(1, n+1, dtype=np.int64) * m
    period_counts = np.arange(1, m+1, dtype=np.int64) * n
    psi, ks = [], []
    for u, v in zip(np.sort(A.T, axis=1), np.sort(B.T, axis=1), strict=True):
        upper = np.append(_cuts(u), u[-1])
        p = _shares(u, u[0], upper)
        q = _shares(v, u[0], upper)
        psi.append(float(np.dot(q-p, np.log(q/p))))
        # Each one-sided maximum occurs at the last row of a tie block.
        # side="right" includes the entire other block at the same value.
        plus = (train_counts - n*np.searchsorted(v, u, side="right")).max()
        minus = (period_counts - m*np.searchsorted(u, v, side="right")).max()
        ks.append(float(max(plus, minus)/(n*m)))
    return dict(psi_mean=float(np.mean(psi)), psi_max=max(psi),
                ks_mean=float(np.mean(ks)), ks_max=max(ks))
