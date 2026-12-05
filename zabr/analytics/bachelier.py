import numpy as np

from ..utilities.numerics import _axes, _normal_time_value


def normal_iv(prices, f0, maturities, strikes):
    """Annual Bachelier IV of undiscounted calls, in forward units/sqrt(year).

    Preserves the input shape (surface, single-expiry row or scalar).
    IV is zero at intrinsic for T>0 and NaN at expiry or for nonfinite
    or below-intrinsic prices.
    """
    t, k = _axes(maturities, strikes)
    p = np.asarray(prices, dtype=float)
    if not np.isfinite(f0):
        raise ValueError("f0 must be finite.")
    if p.shape != (t.size, k.size) and not (t.size == 1 and
            (p.shape == (k.size,) or (k.size == 1 and p.ndim == 0))):
        raise ValueError("Expected a price surface of shape (len(maturities), len(strikes)).")
    surface = p.reshape(t.size, k.size)
    m = f0 - k
    tv = surface - np.maximum(m, 0)
    iv = np.full_like(surface, np.nan)
    live = np.isfinite(surface) & (t[:, None] > 0)
    iv[live & (tv == 0)] = 0.0
    i, j = np.nonzero(live & (tv > 0))
    if i.size:
        d, target = np.abs(m[j]), tv[i, j]
        # At this upper bound the ATM value exceeds the target by at least d.
        # Moving the strike by d can reduce the option value by at most d.
        lo = np.zeros_like(target)
        hi = np.sqrt(2 * np.pi) * (target + d)
        for _ in range(64):
            mid = (lo + hi) * 0.5
            low = _normal_time_value(d, mid) < target
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        iv[i, j] = (lo + hi) * 0.5 / np.sqrt(t[i])
    return iv.reshape(p.shape)


def terminal_density(prices, strikes):
    """Estimate C''(K) at interior strikes along the last axis.

    The estimate can be negative on a nonconvex smile and excludes boundary atoms.
    """
    _, k = _axes(0, strikes)
    p = np.asarray(prices, dtype=float)
    if k.size < 3 or p.ndim == 0 or p.shape[-1] != k.size:
        raise ValueError("Supply at least three strikes, matching the final price axis.")
    slope = np.diff(p, axis=-1) / np.diff(k)
    return 2 * np.diff(slope, axis=-1) / (k[2:] - k[:-2])


def market_gamma(f0, T, strikes, market_vol_bp):
    """Unit-annuity Bachelier call curvature on an irregular strike grid.

    Endpoints inherit the nearest three-point estimate.
    """
    _, k = _axes(T, strikes)
    vol = np.asarray(market_vol_bp, dtype=float)
    if (not np.isfinite(f0) or T <= 0 or k.size < 3 or vol.shape != k.shape
            or not np.isfinite(vol).all() or np.any(vol <= 0)):
        raise ValueError("Market gamma needs a positive expiry and at least three positive normal IV quotes.")

    time_value = _normal_time_value(np.abs(f0-k), vol * 1e-4 * np.sqrt(T))
    spacing = np.diff(k)
    span = k[2:] - k[:-2]
    # C = intrinsic + time value. Differencing the parts separately preserves deep ITM premiums.
    intrinsic_slopes = -np.clip((f0-k[:-1]) / spacing, 0., 1.)
    intrinsic_gamma = 2 * np.diff(intrinsic_slopes) / span
    gamma = terminal_density(time_value, k) + intrinsic_gamma
    if not np.isfinite(gamma).all():
        raise ValueError("The quoted smile produced nonfinite market gamma.")

    # Scale the roundoff tolerance to the three premiums in each stencil.
    slope_scale = (time_value[:-1] + time_value[1:]) / spacing
    tol = 64 * np.finfo(float).eps * (2 * (slope_scale[:-1] + slope_scale[1:]) / span
                                      + np.abs(intrinsic_gamma))
    negative = np.flatnonzero(gamma < -tol)
    if negative.size:
        details = []
        for i in negative:
            quotes = ", ".join(f"{strike:.6%}: {iv:.8g} bp"
                               for strike, iv in zip(k[i:i+3], vol[i:i+3]))
            details.append(f"K={k[i+1]:.6%}, gamma={gamma[i]:.8g}, quotes [{quotes}]")
        raise ValueError("Negative market price curvature. Check the neighboring quotes:\n" + "\n".join(details))
    return np.pad(np.maximum(gamma, 0.), 1, mode="edge")
