import numpy as np
from scipy.special import log_ndtr, ndtr

from ..utilities.numerics import _LOG_SQRT_2PI, _axes, _normal_tail_factor, _normal_time_value


def _z_over_x(z, rho):
    if not np.any(z):
        return np.ones_like(z)
    scale = np.sqrt((1 - rho) * (1 + rho))
    x = np.arcsinh((z - rho) / scale) + np.arcsinh(rho / scale)
    near = np.abs(z) < 1e-5
    ratio = np.divide(z, x, out=np.ones_like(z), where=~near)
    ratio[near] = 1 - rho * z[near] / 2 + (2 - 3 * rho**2) * z[near]**2 / 12
    return ratio


def _hagan_black_std(forward, strike, a, b, nu, r, expiry):
    """Equation (2.17a), as Black total standard deviation."""
    log_fk = np.log(forward / strike)
    power = (forward * strike) ** ((1 - b) / 2)
    z = nu * power * log_fk / a
    q = ((1 - b) * log_fk)**2
    base = a * _z_over_x(z, r) / (power * (1 + q / 24 + q*q / 1920))
    correction = (1 - b)**2 * (a / power)**2 / 24 + r * b * nu * a / (4 * power) + (2 - 3*r*r)*nu**2/24
    std = base * (1 + expiry * correction) * np.sqrt(expiry)
    if np.any(std <= 0) or not np.isfinite(std).all():
        raise ValueError("Hagan expansion gives an invalid volatility at these strikes/expiries.")
    return log_fk, std


def hagan_prices(params, maturities, strikes):
    """Undiscounted SABR calls (gamma=1) using Hagan et al. (2002).

    Use shifted Black (2.17a) for beta>0 and the normal expansion for beta=0.
    """
    if params.gamma != 1:
        raise ValueError("Hagan requires gamma=1; pass a separate SABR benchmark.")
    if abs(params.rho) == 1 and params.nu > 0:
        raise ValueError("The Hagan expansion requires |rho|<1 for nonzero vol-of-vol.")
    t, k = _axes(maturities, strikes)
    f, a, b, nu, r = params.f0, params.alpha0, params.beta, params.nu, params.rho
    intrinsic = np.maximum(f - k, 0)
    calls = np.broadcast_to(intrinsic, (t.size, k.size)).copy()
    rows = t > 0
    expiry = t[rows, None]
    corr = (2 - 3 * r*r) * nu**2 / 24
    if b == 0:
        z = nu * (f - k) / a
        vol = a * _z_over_x(z, r) * (1 + expiry * corr)
        if np.any(vol <= 0) or not np.isfinite(vol).all():
            raise ValueError("Hagan approximation produced an invalid normal volatility.")
        calls[rows] += _normal_time_value(np.abs(f - k), vol * np.sqrt(expiry))
        return calls

    forward = f + params.shift
    cols = k + params.shift > 0
    strike = k[cols] + params.shift
    log_fk, std = _hagan_black_std(forward, strike, a, b, nu, r, expiry)
    d1 = log_fk / std + std / 2
    d2 = d1 - std
    call = forward * ndtr(d1) - strike * ndtr(d2)
    put = strike * ndtr(-d2) - forward * ndtr(-d1)
    calls[np.ix_(rows, cols)] += np.where(strike >= forward, call, put)
    return calls


def _hagan_log_time_value(f0, alpha0, nu, rho, beta, shift, T, strikes):
    """Hagan (2.17a), evaluated as the OTM Black call/put before adding intrinsic."""
    k = np.atleast_1d(np.asarray(strikes, dtype=float))
    if beta == 0:
        v = alpha0 * _z_over_x(nu * (f0-k)/alpha0, rho)
        std = v * (1 + T*(2-3*rho*rho)*nu*nu/24) * np.sqrt(T)
        if np.any(std <= 0):
            raise ValueError("Nonpositive Hagan normal volatility.")
        z = np.abs(f0-k) / std
        return np.log(std) - 0.5*z*z - _LOG_SQRT_2PI + np.log(_normal_tail_factor(z)/2)
    f, ks = f0 + shift, k + shift
    if f <= 0 or np.any(ks <= 0):
        raise ValueError("Positive beta requires positive shifted forwards and strikes.")
    m, std = _hagan_black_std(f, ks, alpha0, beta, nu, rho, T)
    d1, d2 = m/std + std/2, m/std - std/2
    call = k >= f0
    log_a = np.where(call, np.log(f)+log_ndtr(d1), np.log(ks)+log_ndtr(-d2))
    log_b = np.where(call, np.log(ks)+log_ndtr(d2), np.log(f)+log_ndtr(-d1))
    return log_a + np.log(-np.expm1(log_b-log_a))


def hagan_gamma(f0, alpha0, nu, rho, beta, shift, T, q):
    """Five-point C_KK, holding the parameters fixed and repricing the smile."""
    k = np.atleast_1d(np.asarray(q, dtype=float))
    h = np.full_like(k, 2e-5)  # 0.2 bp; all stencils stay inside shifted support.
    if beta > 0:
        h = np.minimum(h, (k+shift)/5)
    shifts = np.arange(-2, 3)[:, None] * h
    bumped = k + shifts
    log_tv = _hagan_log_time_value(f0,alpha0,nu,rho,beta,shift,T,bumped.ravel())
    # Subtract an affine function before taking differences in the deep ITM wing.
    kink = np.where(k<f0, np.maximum(bumped-f0,0), np.maximum(f0-bumped,0))
    val = np.exp(log_tv.reshape(bumped.shape)) + kink
    return (-(val[0]-val[2]) + 16*(val[1]-val[2]) +
            16*(val[3]-val[2]) - (val[4]-val[2])) / (12*h*h)
