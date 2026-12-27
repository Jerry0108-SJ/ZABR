"""Supplemental checks for interview Q07. From the project root run
python -m report_prep.check_refit in the fe-course environment.

The market refits and fixed-weight control are additional experiments.
The synthetic case reproduces the 20Y × 10Y run in the last calibration cell.
"""
from dataclasses import replace
import numpy as np
from scipy.optimize import brentq, least_squares
from zabr import (ODEParams, ZABR, calibrate_smile, hagan_gamma, hagan_prices,
                  load_market, market_gamma, normal_iv, solve_ode)
from zabr.data import SOFR_WORKBOOK


def describe(label, k, atm, errors, weights, curvature):
    print(label)
    print("  Hagan minus ODE normal IV (bp), left / ATM / right:",
          np.round(errors[[0, atm, -1]], 5))
    print("  Unweighted RMSE (bp):", round(np.mean(errors**2)**0.5, 6))
    print("  Weighted RMSE (bp):", round(np.sqrt(np.average(errors**2, weights=weights)), 6))
    print("  Zero-weight strikes (%):", 100*k[weights == 0])
    print("  Negative Hagan curvature at strikes (%):", 100*k[curvature < 0])


def market_refit(expiry):
    t, f, k, vols, atm = load_market(SOFR_WORKBOOK, expiry, "10Y")
    settings = dict(f0=f, T=t, strikes=k, atm_index=atm, beta=0.5,
                    shift=0.03, start=(0.30, -0.35), n_knots=201)
    ode = calibrate_smile("ODE", gamma=0.8, market_vol_bp=vols, **settings)
    target = ode["final_vol_bp"]
    # Each step uses fixed curvature weights derived from its own target.
    hagan = calibrate_smile("HAGAN", market_vol_bp=target, **settings)
    ckk = hagan_gamma(f, **hagan["params"], beta=0.5, shift=0.03, T=t, q=k)
    print("  ODE fitted parameters:", ode["params"])
    describe(f"{expiry} x 10Y market -> ODE -> Hagan", k, atm,
             hagan["final_vol_bp"] - target, hagan["weights"], ckk)


def reference_alpha0():
    """Carry only the 10Y scenario's initial volatility into the 20Y test."""
    t, f, k, market, atm = load_market(SOFR_WORKBOOK, "10Y", "10Y")
    pad = 0.05 * np.ptp(k)
    guards = [max(k[0]-pad, (k[0]-0.03)/2), 0.2+pad]

    def gap(a):
        spline = solve_ode(model(f, a), [t], guards, n_knots=220, strike_bounds=(-0.03, 1.5)).splines[0]
        return spline(f) - market[atm]*1e-4*np.sqrt(t/(2*np.pi))

    guess = market[atm]*1e-4 / np.sqrt(f + 0.03)
    lo, hi = 0.99*guess, 1.01*guess
    for _ in range(26):
        if gap(lo) > 0:
            lo *= 0.5
        elif gap(hi) < 0:
            hi *= 2
        else:
            return brentq(gap, lo, hi, xtol=1e-14, rtol=2e-13)
    raise ValueError("Cannot bracket the 10Y reference alpha.")


def model(forward, a):
    return ODEParams(forward, a, 0.7, 0.35, lambda s: (s + 0.03)**0.5, gamma=0.8)


def synthetic_refit():
    alpha = reference_alpha0()
    t, f, k, _, atm = load_market(SOFR_WORKBOOK, "20Y", "10Y")
    surface = solve_ode(model(f, alpha), [t], k, x_padding=2.0,
                        n_knots=220, strike_bounds=(-0.03, 1.5))
    iv = normal_iv(surface.prices[0], f, [t], k)
    template = ZABR(f0=f, alpha0=alpha, nu=0.3, rho=0.35, beta=0.5, shift=0.03)
    target_weights = market_gamma(f, t, k, iv*1e4)

    def evaluate(params, dynamic):
        p = replace(template, alpha0=params[0], nu=params[1], rho=params[2])
        fit = normal_iv(hagan_prices(p, [t], k)[0], f, [t], k)
        curvature = hagan_gamma(f, *params, 0.5, 0.03, t, k)
        w = np.maximum(curvature, 0) if dynamic else target_weights
        if not np.isfinite(fit).all() or not np.isfinite(w).all() or w.sum() == 0:
            raise ValueError("Invalid trial")
        return fit - iv, w/w.sum(), curvature

    def residual(params, dynamic):
        try:
            err, w, _ = evaluate(params, dynamic)
            return err*np.sqrt(w)
        except (ValueError, FloatingPointError):
            return np.full_like(iv, 1e3)

    for dynamic in (True, False):
        solution = least_squares(residual, [alpha, 0.3, 0.35], args=(dynamic,),
                                 bounds=([1e-12, 0, -1+1e-10], [np.inf, np.inf, 1-1e-10]),
                                 max_nfev=200, diff_step=1e-3)
        if not solution.success:
            raise RuntimeError(solution.message)
        err, weights, ckk = evaluate(solution.x, dynamic)
        describe(f"{t:g}Y × 10Y synthetic, " + ("dynamic weights" if dynamic else "fixed weights"),
                 k, atm, 1e4*err, weights, ckk)


if __name__ == "__main__":
    synthetic_refit()
    for expiry in ("20Y", "10Y"):
        market_refit(expiry)
