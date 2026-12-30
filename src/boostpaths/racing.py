"""Two full paths and four short trials on large binary tables."""
from numbers import Integral

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .joint import PairedPredicateBoost
from .local_pair import Neighborhood, choose, pairs
from .paired import PairedTableBoost
from .pathcontrast import path_weights
from .radius_pair import RadiusPairBoost, radii
from .tail_tree import train_path

ANCHORS = (0, 5)
TRIALS = (1, 2, 3, 4)


def _promotion(paths, limit, n_val):
    """Compare equal prefixes. A tie favors an already funded path."""
    loss = [float(p.validation_loss_[:limit].min()) for p in paths]
    winner = min(TRIALS, key=loss.__getitem__)
    if loss[winner] + np.log(2.) / n_val < min(loss[i] for i in ANCHORS):
        return winner
    return None


def _prefix(path, length):
    """Keep the validation-selected prefix in place, avoiding another inner fit."""
    if isinstance(path, PairedPredicateBoost):
        path.estimators_ = path.estimators_[:length]
        path.rounds_ = length
    else:
        path.steps_ = path.steps_[:length]
        path.n_estimators_ = length
    return path


class RacingTableBoost(RadiusPairBoost):
    """Budgeted PairedTableBoost with an optional local residual correction.

    Up to 16,384 construction rows the predictor is PairedTableBoost. Above
    this size only two paths and at most one promoted trial run to the full
    budget. Inference uses only paths of weight >= 1e-4 before normalization.
    There is no leaf projection on this branch. An activated nearest-neighbor
    term retains coordinates and label-derived values. Protect the model
    like training data. The local term assumes deployment near training rows.

    weights_, rounds_ and evaluated_ follow the original six-path order.
    evaluated_ counts reruns of promoted prefixes. base_ predicts without
    the local term. explain() evaluates the exact grouped logit game for a
    single reference, including the contribution of the optional index.
    """

    def __init__(self, *, n_estimators=768, patience=50, random_state=0, pilot=48):
        super().__init__(n_estimators=n_estimators, patience=patience, random_state=random_state)
        self.pilot = pilot

    def _inner(self, i, length, x, y, valid):
        # Keep *all* fitted steps, including those after the validation minimum.
        if i == 2:
            path = PairedPredicateBoost(n_estimators=length, patience=self.patience,
                                        random_state=self.random_state, learning_rate=.12, l2=2.)
            validate_data(path, x, dtype=np.float64, order="C")
            path.classes_ = np.arange(2)
            (path.center_, path.scale_, path.intercept_, path.estimators_,
             path.validation_loss_) = path._train(x, y.astype(float), length, path._check(), valid)
            return path
        path = CompactBoostSix(random_state=self.random_state)._path(i, length)
        if i == 5:
            path.set_params(depth=8, l2=.3, learning_rate=.10)
        return train_path(path, x, y, valid, self.patience, trace_rows=slice(0),
                          large=i == 5, importance=.8 if i == 5 else 0.)[0]

    def _race(self, x, y, valid):
        limit = min(self.pilot, self.n_estimators)
        paths = [self._inner(i, self.n_estimators if i in ANCHORS else limit, x, y, valid)
                 for i in range(6)]
        work = np.array([len(p.validation_loss_) for p in paths])
        promoted = None
        if limit < self.n_estimators:
            i = _promotion(paths, limit, len(valid[0]))
            if i is not None and work[i] == limit:
                paths[i] = self._inner(i, self.n_estimators, x, y, valid)
                work[i] += len(paths[i].validation_loss_)
                promoted = i
        curves = [p.validation_loss_ for p in paths]
        rounds, weights = path_weights(curves, len(valid[0]))
        weak = weights < 1e-4
        self.dropped_mass_ = float(weights[weak].sum())
        weights[weak] = 0.
        self.weights_ = weights / weights.sum()
        self.rounds_ = np.where(weak, 0, rounds)
        self.retained_ = np.flatnonzero(~weak)
        self.promoted_, self.evaluated_, self.validation_curves_ = promoted, work, curves
        return paths

    def fit(self, X, y, *, validation_indices=None):
        """Learn on a common validation split, then refit selected paths on all input rows."""
        if isinstance(self.pilot, bool) or not isinstance(self.pilot, Integral) or self.pilot < 1:
            raise ValueError("pilot must be a positive integer")
        base = PairedTableBoost(n_estimators=self.n_estimators, patience=self.patience,
                                random_state=self.random_state)
        base._validate_options()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        tr, val = CompactBoostSix(random_state=self.random_state)._split(target, validation_indices)
        choice, index, candidates = None, None, []
        if len(tr) <= 16384:
            base.fit(x, y, validation_indices=val)
            self.weights_ = base.weights_.copy()
            self.rounds_ = np.where(self.weights_ > 0, base.rounds_, 0)
            self.retained_ = np.flatnonzero(self.weights_ > 0)
            self.validation_curves_ = base.validation_curves_
            self.evaluated_ = np.array(list(map(len, self.validation_curves_)))
            self.promoted_, self.dropped_mass_ = None, 0.
        else:
            a, b = x[tr], target[tr]
            vx, vy = x[val], target[val]
            paths = self._race(a, b, (vx, vy))
            candidates = pairs(a)
            if candidates:
                f, vf = np.zeros(len(a)), np.zeros(len(vx))
                for i in self.retained_:
                    p = _prefix(paths[i], int(self.rounds_[i]))
                    f += self.weights_[i] * p.decision_function(a)
                    vf += self.weights_[i] * p.decision_function(vx)
                choice = choose(candidates, a, b, f, vx, vy, vf)
            del paths
            base.n_features_in_, base.classes_ = x.shape[1], classes
            base.rounds_, base.weights_ = self.rounds_[self.retained_], self.weights_[self.retained_]
            base.estimators_ = [base._path(i, int(self.rounds_[i]), len(tr), x, target)
                                for i in self.retained_]
            if choice is not None and choice["bound"] > choice["threshold"]:
                index = Neighborhood(x[:, choice["pair"]], target, base.decision_function(x))
        self.base_, self.classes_ = base, classes
        self.choice_, self.index_ = choice, index
        self.n_pairs_, self.local_ = len(candidates), index is not None
        self.radii_ = None if index is None else radii(index, choice["k"])
        return self
