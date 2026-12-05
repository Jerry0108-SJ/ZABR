import numpy as np
from scipy.special import erfcx


_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _axes(maturities, strikes):
    t, k = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (maturities, strikes))
    for a in (t, k):
        if a.ndim != 1 or not a.size or not np.all(np.isfinite(a)) or np.any(np.diff(a) <= 0):
            raise ValueError("Maturities and strikes must be finite, strictly increasing 1D grids.")
    if t[0] < 0:
        raise ValueError("Maturities must be nonnegative.")
    return t, k


def _normal_tail_factor(xi):
    # Stable evaluation of 2[1 - xi Phi(-xi)/phi(xi)], including the far wings.
    inv = (1 / np.maximum(xi, 30.))**2
    wing = 2*inv*(1 - inv*(3 - inv*(15 - inv*(105 - 945*inv))))
    u = np.minimum(xi, 30.)
    core = 2 * (1 - u * np.sqrt(np.pi / 2) * erfcx(u / np.sqrt(2)))
    return np.where(xi > 30, wing, core)


def _normal_time_value(distance, std):
    """OTM Bachelier call or put value, evaluated without ITM cancellation."""
    distance, std = np.broadcast_arrays(distance, std)
    with np.errstate(over="ignore", under="ignore"):
        z = np.divide(distance, std, out=np.zeros_like(std, dtype=float), where=std > 0)
        return std * np.exp(-0.5*z*z) * _normal_tail_factor(z) / np.sqrt(8*np.pi)
