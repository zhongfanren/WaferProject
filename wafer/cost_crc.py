"""Score-only post-processing. Smaller priority values enter the prediction set earlier."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from .conditional import ScoreMapper

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression


def _matrix(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or not all(a.shape) or not np.isfinite(a).all():
        raise ValueError("Expected a finite nonempty sample-by-class matrix")
    return a


def _vector(v, k):
    v = np.broadcast_to(np.asarray(v, dtype=float), (k,))
    if not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("Weights and prices must be positive and finite")
    return v


def shares(y, weights):
    """Loss contributions per true label. Normal maps have zero loss."""
    y = _matrix(y)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Labels must be binary")
    mass = y * _vector(weights, y.shape[1])
    total = mass.sum(1, keepdims=True)
    return np.divide(mass, total, out=np.zeros_like(mass), where=total > 0)


def _features(scores):
    scores = _matrix(scores)
    if scores.min() < 0 or scores.max() > 1:
        raise ValueError("Supply scores in [0,1], e.g. sigmoid of logits")
    n, k = scores.shape
    flat = scores.ravel()
    return np.column_stack((logit(flat.clip(1e-7, 1-1e-7)), flat,
                            (scores.sum(1, keepdims=True) - scores).ravel(),
                            np.tile(np.eye(k), (n, 1))))


def fit_mapper(scores, y):
    """Fit exclusively on validation scores, before accessing calibration labels."""
    scores, y = _matrix(scores), _matrix(y)
    if scores.shape != y.shape or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Need aligned validation arrays and both binary outcomes")
    return LogisticRegression(solver="newton-cg", max_iter=500, tol=1e-8).fit(
        _features(scores), y.ravel())


def probabilities(mapper, scores):
    scores = _matrix(scores)
    return mapper.predict_proba(_features(scores))[:, 1].reshape(scores.shape).clip(1e-12, 1-1e-12)


def priority(p, weights, miss, false_alarm=1., *, adjust=True):
    """Estimate incremental cost / expected prevented loss. Use zero as the economic floor."""
    p = _matrix(p)
    if (p <= 0).any() or (p >= 1).any():
        raise ValueError("Estimated probabilities must be strictly inside (0,1)")
    w, fn, fp = (_vector(v, p.shape[1]) for v in (weights, miss, false_alarm))
    delta = fp * (1 - p) - fn * p
    mass = p * w
    # Replace the other true labels' total weight by its estimated mean.
    # This is a ranking proxy, not the exact conditional expected loss.
    benefit = mass / (w + (mass.sum(1, keepdims=True) - mass)) if adjust else mass
    return delta / benefit


@dataclass(frozen=True)
class Rule:
    threshold: float
    classes: int

    def predict(self, values):
        values = _matrix(values)
        if values.shape[1] != self.classes:
            raise ValueError("Different number of classes at prediction time")
        return values <= self.threshold


def calibrate(values, y, weights, alpha, *, floor=-np.inf):
    """First feasible nested set. Include all ties at the threshold."""
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")
    return _with_budget(values, y, weights, (len(y) + 1) * alpha - 1, floor)


def _with_budget(values, y, weights, budget, floor):
    """Loss budget in units of total calibration mass, not a fraction."""
    values = _matrix(values)
    loss = shares(y, weights)
    if values.shape != loss.shape or np.isnan(floor):
        raise ValueError("Incompatible shape or floor")
    n, k = values.shape
    if budget < 0:
        return Rule(np.inf, k)  # deterministic full set, including unseen labels
    active = loss > 0
    v = values[active]
    order = np.argsort(v)[::-1]
    # Only labels strictly above the boundary can be omitted.
    cumulative = np.cumsum(loss[active][order], dtype=np.longdouble)
    i = np.searchsorted(cumulative, budget, side="right")
    cut = v[order[i]] if i < len(v) else -np.inf
    return Rule(float(max(floor, cut)), k)


def joint_budget(n, alpha, delta):
    """KL lower-tail inversion intersected with CRC. Negative means report all."""
    if n < 1 or not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("Need n >= 1 and interior risk/confidence parameters")
    target = -np.log(delta) / n
    if -np.log1p(-alpha) < target:
        return -1.
    lo, hi = 0., alpha
    for _ in range(55):
        x = (lo + hi) / 2
        kl = x*np.log(x/alpha) + (1-x)*(np.log1p(-x)-np.log1p(-alpha))
        if kl >= target:
            lo = x
        else:
            hi = x
    return min((n+1)*alpha-1, n*lo)


def calibrate_confident(values, y, weights, alpha, delta=.05, *, floor=0.):
    """Add a one-path high-probability bound under IID calibration and deployment."""
    return _with_budget(values, y, weights, joint_budget(len(y), alpha, delta), floor)


@dataclass(frozen=True)
class CostCRC:
    """A fitted, score-only decision rule. Supply disjoint validation and calibration sets."""
    mapper: Union[LogisticRegression, "ScoreMapper"]
    weights: np.ndarray
    miss: np.ndarray
    false_alarm: np.ndarray
    rule: Rule

    @classmethod
    def fit(cls, val_scores, val_labels, cal_scores, cal_labels, *,
            weights, miss, false_alarm=1., alpha=.005, mapping="original", delta=None):
        if mapping == "original":
            mapper = fit_mapper(val_scores, val_labels)
            p = probabilities(mapper, cal_scores)
        elif mapping in ("slope", "context"):
            from .conditional import ScoreMapper
            mapper = ScoreMapper.fit(val_scores, val_labels, context=mapping == "context")
            p = mapper.predict(cal_scores)
        else:
            raise ValueError("mapping must be original, slope or context")
        w, fn, fp = (_vector(v, p.shape[1]).copy() for v in (weights, miss, false_alarm))
        for v in (w, fn, fp):
            v.setflags(write=False)
        d = priority(p, w, fn, fp)
        rule = (calibrate(d, cal_labels, w, alpha, floor=0.) if delta is None else
                calibrate_confident(d, cal_labels, w, alpha, delta, floor=0.))
        return cls(mapper, w, fn, fp, rule)

    def predict(self, scores):
        p = (probabilities(self.mapper, scores) if isinstance(self.mapper, LogisticRegression)
             else self.mapper.predict(scores))
        return self.rule.predict(priority(p, self.weights, self.miss, self.false_alarm))
