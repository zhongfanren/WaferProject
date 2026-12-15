"""Continuous one-label control. Population integrals use incomplete beta functions."""
import numpy as np
import pandas as pd
from scipy.special import betainc
from .boundary import DEST

# s in [0, 6], density (s+3)/36, P(Y=1|s)=1/(s+3), FP=1 and FN=2.
L, F = 6., 1/36
ALPHA = 1/12
TAU = L - ALPHA/F
HALF = .5


def moment(n, degree, limit):
    """Integral of r^degree against the untruncated beta law from 0 to limit."""
    k = (n+1)//12
    if k == 0:
        raise ValueError("Example requires n >= 11")
    factor = np.prod([(k+j)/(n+1+j) for j in range(degree)])
    return factor*betainc(k+degree, n+1-k, limit)


def triangle(n, center):
    """Expected cost increment from swapping adjacent score intervals."""
    left, mid, right = F*(L-center-np.array([HALF, 0., -HALF]))
    def integrate(i, start, end):
        return moment(n, i, end)-moment(n, i, start)
    return HALF*(integrate(1, left, mid) - left*integrate(0, left, mid)
                 + right*integrate(0, mid, right) - integrate(1, mid, right))


def continuous(n):
    Q = F*L
    atoms = 1-moment(n, 0, Q)
    r = moment(n, 1, Q) + Q*atoms
    r2 = moment(n, 2, Q) + Q**2*atoms
    local = (r2-2*ALPHA*r+ALPHA**2)/(2*F)
    reserve = TAU*(ALPHA-r)
    gap = local+reserve
    return dict(n=n, risk=r, local=local, reserve=reserve, gap=gap, scaled=n*gap,
                equal_weighted_mse=2*F*HALF**3,
                near_increment=triangle(n, TAU), far_increment=triangle(n, 1.))


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([continuous(n) for n in [95, 383, 1535, 6143, 24575]])
    frame.to_csv(DEST / "continuous.csv", index=False)
    print(frame.to_string(index=False))
