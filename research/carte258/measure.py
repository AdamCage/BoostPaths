"""Logit games on original variables, stability and fidelity of a short list."""
import numpy as np

from boostpaths.capped_paths.joint import transfers
from research.capped246.data import digest
from research.carte258.ledger import require
from research.external101.run import compactness


def retained(values, base, k, fixed):
    weights = transfers(4, .10, base if fixed else None)
    all_games = np.einsum("lr,rnp->lnp", weights, values)
    order = np.argsort(-np.abs(all_games[0]), axis=1, kind="stable")
    ranked = np.take_along_axis(all_games, order[None], axis=-1)
    signed = ranked[:, :, :k]*np.sign(ranked[:1, :, :k])
    gap = signed.min(-1)-np.abs(ranked[:, :, k:]).max(-1)
    return int(np.all(gap > 1.e-10, axis=0).sum())


def display(base, phi, f, sample, refs, design, predict, worst):
    """Reveal each query's k strongest fields, then actually reevaluate the model."""
    p = sample.shape[1]
    k = min(3, p-1)
    require(phi.shape == (8, 32, p) and base.shape == (8,) and refs.shape == (8, p), "Game shape")
    mean = phi[:4].mean(0)
    size, active = compactness(mean)
    error = max(float(np.max(np.abs(f[None, :32]-base[:, None]-phi.sum(2)))), float(worst))
    top = np.argsort(-np.abs(mean), axis=1, kind="stable")[:, :k]
    mask = np.zeros_like(mean, dtype=bool)
    np.put_along_axis(mask, top, True, axis=1)
    hybrid = np.where(mask[None], sample[None], refs[:4, None])
    pred = predict(hybrid.reshape(-1, p)).reshape(4, 32).mean(0)
    gap = float(np.abs(f[:32]-base[:4].mean()).mean())
    residual = float(np.abs(f[:32]-pred).mean())
    return dict(design=design, digest=digest(base, phi), size=int(size), active=int(active),
                error=error, k=k, fixed10=retained(phi, base, k, True),
                free10=retained(phi, base, k, False), gap=gap, residual=residual,
                relative=residual/gap if gap > 1.e-10 else 1., hybrid=digest(top, pred))
