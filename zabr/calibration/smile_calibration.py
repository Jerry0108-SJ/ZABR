import numpy as np
from scipy.optimize import brentq, least_squares

from ..analytics.bachelier import market_gamma
from ..analytics.hagan_sabr import _hagan_log_time_value, hagan_prices
from ..analytics.zabr_analytics import _ode_time_value, solve_ode
from ..model.zabr_model import ODEParams, ZABR
from ..utilities.numerics import _LOG_SQRT_2PI, _normal_tail_factor


def calibration_iv_bp(method, f0, alpha0, nu, rho, beta, shift, T, q, *, spline=None, coords=None):
    """Annualized normal IV in bp, inverted from OTM time value."""
    k = np.atleast_1d(np.asarray(q, dtype=float))
    if method.lower()=="hagan":
        log_tv = _hagan_log_time_value(f0,alpha0,nu,rho,beta,shift,T,k)
    else:
        tv = _ode_time_value(spline, coords, f0, T, k)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_tv = np.log(tv)
    result = np.full_like(k,np.nan)
    good = np.isfinite(log_tv)
    dist, target = np.abs(f0-k[good]), log_tv[good]
    # Bachelier time value = std * phi(d) * [1-d Phi(-d)/phi(d)].
    lo = np.zeros_like(dist)
    hi = np.sqrt(2*np.pi) * (dist+np.exp(target))
    for _ in range(55):
        std = (lo+hi)/2
        z = dist/std
        log_value = np.log(std) - 0.5*z*z - _LOG_SQRT_2PI + np.log(_normal_tail_factor(z)/2)
        low = log_value < target
        lo, hi = np.where(low,std,lo), np.where(low,hi,std)
    result[good] = (lo+hi)/2 * (1e4/np.sqrt(T))
    return result


def calibrate_smile(method, f0, T, strikes, market_vol_bp, atm_index,
                    beta, shift, start, n_knots=201, *, market_weights=None, gamma=1.0):
    """Fit nu and rho to normal-IV errors (bp), weighted by fixed market curvature.

    Each trial solves for alpha0 at the ATM quote. gamma is fixed (1 for Hagan).
    """
    method = method.upper()
    if not np.isfinite(gamma) or gamma < 0 or (method == "HAGAN" and gamma != 1):
        raise ValueError("ODE requires finite gamma >= 0; Hagan requires gamma=1.")
    k = np.asarray(strikes, dtype=float)
    market = np.asarray(market_vol_bp, dtype=float)
    if method not in ("HAGAN", "ODE") or k.ndim != 1 or k.shape != market.shape:
        raise ValueError("Expect HAGAN or ODE and matching 1D market strike and vol arrays.")
    if (len(k) < 3 or not np.isfinite(market).all() or np.any(market <= 0)
            or not np.isfinite(k).all() or np.any(np.diff(k) <= 0) or T <= 0
            or not 0 <= atm_index < len(k) or not np.isclose(k[atm_index], f0, rtol=0, atol=1e-12)):
        raise ValueError("Need a sorted market smile with an ATM quote and at least two wing quotes.")
    if (not np.isfinite([T, f0, shift, *start]).all() or len(start) != 2
            or not (0 <= beta <= 1 and 0 <= start[0] and abs(start[1]) < 1)):
        raise ValueError("Require beta in [0,1], initial nu >= 0 and |initial rho| < 1.")
    if beta > 0 and min(f0, k[0]) + shift <= 0:
        raise ValueError("For positive beta every shifted market strike and forward must be positive.")
    weights = (market_gamma(f0, T, k, market) if market_weights is None
               else np.array(market_weights, dtype=float, copy=True))
    if weights.shape != k.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Each quoted strike needs a finite nonnegative market gamma.")
    if np.count_nonzero(np.delete(weights, atm_index) > 0) < 2:
        raise ValueError("Fitting nu and rho needs positive market weights at two or more non-ATM strikes.")
    sqrt_weights = np.sqrt(weights)
    target = market[atm_index] * 1e-4 * np.sqrt(T / (2*np.pi))
    atm_scale = (f0 + shift)**beta if beta else 1.
    alpha_guess = market[atm_index]*1e-4 / atm_scale
    # Guard points keep the outer quotes inside the spline and carry no residual.
    pad = .05 * np.ptp(k)
    left = max(k[0]-pad, (k[0]-shift)/2) if beta else k[0]-pad
    ode_grid = np.r_[left, k, k[-1]+pad]
    bounds = (-shift, max(1.5, ode_grid[-1], f0 + atm_scale * alpha_guess * np.sqrt(T))) if beta else None
    wing_width = np.max(np.abs(k-f0)) / (market[atm_index]*1e-4*np.sqrt(T))
    # At |z| standard deviations, the local Gaussian tail scale is about 1/|z|.
    # A uniform transformed-coordinate mesh spanning the wings needs O(z^2) nodes.
    mesh_size = max(n_knots, int(np.ceil(4*wing_width**2)) + 1)

    def model(alpha, nu, rho):
        if method == "ODE":
            params = ODEParams(f0, alpha, nu, rho, lambda s: (s + shift)**beta if beta else 1., gamma=gamma)
            surface = solve_ode(params, [T], ode_grid, n_knots=mesh_size, strike_bounds=bounds)
            return surface.prices[0, 1:-1], surface.splines[0], surface.coordinates[0]
        params = ZABR(f0=f0, alpha0=alpha, nu=nu, rho=rho, beta=beta, shift=shift)
        return hagan_prices(params, [T], k)[0], None, None

    def at(nu, rho):
        def atm_error(alpha):
            return model(alpha, nu, rho)[0][atm_index] - target

        lo = hi = alpha_guess
        fl = fh = atm_error(alpha_guess)
        for _ in range(24):
            if fl <= 0 <= fh:
                break
            if fl > 0:
                lo *= 0.5
                fl = atm_error(lo)
            else:
                hi *= 2
                fh = atm_error(hi)
        else:
            raise ValueError("No positive alpha0 root brackets the market ATM call.")
        alpha = (lo if fl == 0 else hi if fh == 0 else
                 brentq(atm_error, lo, hi, xtol=1e-14, rtol=2e-13))
        _, spline, coords = model(alpha, nu, rho)

        def vol_curve(q):
            return calibration_iv_bp(method, f0, alpha, nu, rho, beta, shift, T, q,
                                     spline=spline, coords=coords)

        iv = vol_curve(k)
        if not np.isfinite(iv).all() or abs(iv[atm_index] - market[atm_index]) > 1e-6:
            raise ValueError("Trial has undefined market-node IV or misses its exact ATM anchor.")
        return dict(params=dict(alpha0=alpha, nu=nu, rho=rho), vol_bp=iv,
                    curve=vol_curve, residual=sqrt_weights*(iv-market))

    initial = at(*start)
    rejection = 1e4 * max(1., np.linalg.norm(initial["residual"]))
    rejected = 0

    def residual(x):
        nonlocal rejected
        try:
            return at(*x)["residual"]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            # A finite trust-region rejection vector costs more than the feasible start.
            rejected += 1
            return np.full(k.size, rejection)

    rho_max = np.nextafter(1., 0.)
    sol = least_squares(residual, start, bounds=([0., -rho_max], [np.inf, rho_max]),
                        x_scale="jac", diff_step=1e-5, ftol=1e-10, xtol=1e-10, gtol=1e-9)
    if not sol.success:
        raise RuntimeError(f"{method} optimizer failed: {sol.message}")
    final = at(*sol.x)
    sse = float(final["residual"] @ final["residual"])
    return dict(method=method, params=final["params"], initial_params=initial["params"],
                initial_vol_bp=initial["vol_bp"], final_vol_bp=final["vol_bp"],
                weights=weights, initial_weights=weights,
                initial_curve=initial["curve"], iv_curve=final["curve"], solver=sol,
                weighted_sse=sse, atm_error_bp=final["vol_bp"][atm_index]-market[atm_index],
                rejected_trials=rejected, n_knots=mesh_size if method=="ODE" else None)
