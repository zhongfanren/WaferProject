"""Score-only sensitivity to dependence and to normalized-label estimation."""
from dataclasses import dataclass

import numpy as np
from scipy.special import logit, softmax
from sklearn.linear_model import LogisticRegression

from .cost_crc import _features, _matrix, _vector, shares


def _inputs(p, weights):
    p = _matrix(p)
    w = _vector(weights, p.shape[1])
    if (p <= 0).any() or (p >= 1).any():
        raise ValueError("Interior fitted probabilities required")
    if not np.equal(w, np.floor(w)).all() or w.sum() > 256:
        raise ValueError("Exact quadrature requires integer weights summing to at most 256")
    return p, w


def product_shares(p, weights):
    """Exact up to rounding under conditional independence, for small integer weights."""
    p, w = _inputs(p, weights)
    # 1 / D = integral_0^1 u^(D-1) du. Polynomial degree at most sum(w)-1.
    nodes, quadrature = np.polynomial.legendre.leggauss((int(w.sum()) + 1) // 2)
    out = np.zeros_like(p)
    for u, scale in zip((nodes + 1)/2, quadrature/2):
        term = 1 - p + p * u**w
        other = term.prod(axis=1, keepdims=True) / term
        out += scale * other * (w * u**(w-1))
    return out * p


@dataclass(frozen=True)
class PatternModel:
    """Shrink the empirical label distribution toward a product with the same marginals."""
    patterns: np.ndarray
    freq: np.ndarray
    prior: np.ndarray

    @classmethod
    def fit(cls, y):
        y = _matrix(y)
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Expected binary labels")
        patterns, counts = np.unique(y, axis=0, return_counts=True)
        return cls(patterns, counts / len(y), y.mean(0).clip(1e-9, 1-1e-9))

    def infer(self, p, weights, mix=.5, block=1024):
        p, w = _inputs(p, weights)
        if not 0 <= mix < 1 or len(w) != len(self.prior) or block < 1:
            raise ValueError("Invalid mixture, class count or block size")
        independent = product_shares(p, w)
        if mix == 0:
            return p.copy(), independent
        # One column for the product component and one per observed pattern.
        sm = shares(self.patterns, w)
        state_moments = np.column_stack((self.patterns, sm))
        joint_p, joint_q = np.empty_like(p), np.empty_like(p)
        for start in range(0, len(p), block):
            section = slice(start, start+block)
            r = p[section]
            base = np.log1p(-r) - np.log1p(-self.prior)
            log_ratio = (logit(r) - logit(self.prior)) @ self.patterns.T
            log_ratio += base.sum(axis=1, keepdims=True)
            log_ratio += np.log(self.freq) + np.log(mix)
            resp = softmax(np.column_stack((np.full(len(r), np.log1p(-mix)), log_ratio)), axis=1)
            moments = resp[:, 1:] @ state_moments
            jp, jq = np.hsplit(moments, 2)
            joint_p[section] = jp + resp[:, :1] * r
            joint_q[section] = jq + resp[:, :1] * independent[section]
        return joint_p, joint_q


def fit_direct(scores, y, weights):
    """Fractional logistic regression using normalized shares as soft labels."""
    x = _features(scores)
    a = shares(y, weights)
    if a.shape != np.shape(scores) or not 0 < a.mean() < 1:
        raise ValueError("Need aligned data and nonconstant fractional outcomes")
    target = a.ravel()
    positive = target > 0
    return LogisticRegression(solver="newton-cg", max_iter=500, tol=1e-8).fit(
        np.vstack([x, x[positive]]), np.r_[np.zeros(len(x)), np.ones(positive.sum())],
        sample_weight=np.r_[1 - target, target[positive]])


def direct_shares(mapper, scores):
    return mapper.predict_proba(_features(scores))[:, 1].reshape(np.shape(scores)).clip(1e-14, 1.)


def _expanded(scores, context):
    """Common slope plus shrunk label-specific slopes, optionally other scores."""
    scores = _matrix(scores)
    x = _features(scores)
    k = scores.shape[1]
    identity = x[:, 3:]
    terms = [x, identity * (x[:, :1]/4), identity * (x[:, 1:2]-.5)]
    if context:
        others = np.repeat(scores, k, axis=0) * (1-identity)
        interaction = identity[:, :, None] * (others[:, None, :]-.5)
        uncertainty = np.minimum(others, 1-others)
        terms.extend([interaction.reshape(len(x), -1), uncertainty.sum(1, keepdims=True),
                      uncertainty.max(1, keepdims=True)])
    return np.column_stack(terms)


@dataclass(frozen=True)
class ScoreMapper:
    reg: LogisticRegression
    context: bool

    @classmethod
    def fit(cls, scores, labels, context=True):
        labels = _matrix(labels)
        if np.shape(scores) != labels.shape or not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("Need aligned binary labels and scores")
        reg = LogisticRegression(solver="lbfgs", C=1., max_iter=1500, tol=1e-9)
        reg.fit(_expanded(scores, context), labels.ravel())
        return cls(reg, context)

    def predict(self, scores):
        p = self.reg.predict_proba(_expanded(scores, self.context))[:, 1]
        return p.reshape(np.shape(scores)).clip(1e-12, 1-1e-12)
