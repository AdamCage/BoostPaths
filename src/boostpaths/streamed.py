"""Blockwise validation for the six paths of AdaptiveTableBoost."""
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .adaptive_paths import perturbations, evidence
from .adaptive_table import AdaptiveTableBoost
from .compact_six import CompactBoostSix
from .contrast import _encode
from .tail import _prior
from .tail_tree import train_path


BLOCK = 32


def _reduce(curve, increments, intercept, vy, pairs, seed, block=BLOCK):
    """Stream signed sums of validation losses. Each increment reads the previous margin."""
    n = len(vy)
    signs = perturbations(n, pairs, seed)
    scores = np.empty((2*pairs, len(curve)))
    loss = np.empty((min(len(curve), block), n))
    f = np.full(n, float(intercept))
    aux = np.empty_like(f)
    with threadpool_limits(limits=1, user_api="blas"):
        for i, move in zip(range(len(curve)), increments, strict=True):
            f += move(f)
            row = loss[i % block]
            np.logaddexp(0., f, out=row)
            np.multiply(vy, f, out=aux)
            row -= aux
            if (i+1) % block == 0 or i+1 == len(curve):
                start = i - i % block
                section = loss[:i+1-start]
                if not np.allclose(section.mean(axis=1), curve[start:i+1], rtol=1e-12, atol=1e-13):
                    raise ValueError("Replayed validation losses changed")
                scores[:, start:i+1] = signs @ section.T
    return scores


class StreamedTableBoost(AdaptiveTableBoost):
    """Recompute validation predictions in blocks, retaining signed sums only.

    The same prefix prior, perturbations, stopping rule and final projection as
    AdaptiveTableBoost are used. Different BLAS reduction orders can give small
    rounding differences. This is a memory/compute tradeoff, not a new loss.
    """

    def _fit_curve(self, i, a, b, valid):
        vx, vy = valid
        if i == 2:
            path = self._adaptive(self.n_estimators)
            center, scale, intercept, trees, curve = path._train(
                a, b.astype(float), self.n_estimators, path._check(), valid)
            if not self.pairs or not self.amplitude:
                return curve, None
            z = np.ascontiguousarray((vx-center)/scale)
            moves = (lambda f, t=t: t.predict_standardized(z) for t in trees)
        else:
            path = CompactBoostSix(random_state=self.random_state)._path(i, self.n_estimators)
            if i == 5 and len(a) >= 2048:
                path.set_params(depth=8, l2=.3, learning_rate=.10)
            large = i == 5 and len(a) > 16384
            path, _ = train_path(path, a, b, valid, self.patience, trace_rows=slice(0),
                                 large=large, importance=.8 if large else 0.)
            curve = path.validation_loss_
            if not self.pairs or not self.amplitude:
                return curve, None
            z = _encode(vx, path.center_, path.scale_)
            intercept = path.intercept_
            moves = (lambda f, t=t: t.predict(vx, z, f) for t in path.steps_)
        return curve, _reduce(curve, moves, intercept, vy, self.pairs, self.random_state)

    def select(self, curves, traces, vy):
        if not self.pairs or not self.amplitude:
            return evidence(curves, None, vy, self.pairs, self.random_state,
                            self.temperature, self.coverage, self.amplitude)
        lengths = list(map(len, curves))
        if any(s.shape != (2*self.pairs, n) for s, n in zip(traces, lengths, strict=True)):
            raise ValueError("Expected signed projections per prefix")
        logmass = np.log(_prior(curves))-len(vy)*np.concatenate(curves)/self.temperature
        scores = logmass-self.amplitude*np.concatenate(traces, axis=1)/self.temperature
        if not np.isfinite(scores).all():
            raise ValueError("Invalid validation scores")
        posterior = softmax(scores, axis=1).mean(axis=0)
        masses = np.split(posterior, np.cumsum(lengths)[:-1])
        weights = np.array([s.sum() for s in masses])
        conditional = []
        for mass, w in zip(masses, weights, strict=True):
            if w == 0.:
                conditional.append(np.ones(1))
                continue
            p = mass/w
            stop = min(len(p), 1+int(np.searchsorted(p.cumsum(), self.coverage)))
            q = p[:stop].copy()
            if self.coverage == .5:
                q.fill(0.)
            q[-1] = max(0., 1.-q[:-1].sum())
            conditional.append(q)
        return weights/weights.sum(), conditional
