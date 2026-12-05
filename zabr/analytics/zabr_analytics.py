from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import PPoly
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from ..model.zabr_model import ODEParams, ZABR, _sigma_value
from ..utilities.numerics import _axes, _normal_tail_factor


@dataclass(frozen=True)
class ODECoordinates:
    y: np.ndarray
    J: np.ndarray
    x: np.ndarray
    equivalent_vol: np.ndarray
    theta_squared: np.ndarray


def _ode_y(p, k):
    """Quadrature of 1/sigma from K to F0. A regular natural floor can be at infinite distance."""
    if k == p.f0:
        return 0.0
    width = p.f0 - k
    at_edge = _sigma_value(p, k) == 0

    def integrand(u):
        value = _sigma_value(p, u)
        if value == 0:
            if at_edge and u == k:
                raise ArithmeticError("Quadrature reached the zero-volatility endpoint.")
            raise ValueError(f"sigma vanishes inside the integration interval at {u:g}.")
        return 1 / value

    try:
        out = quad(integrand, k, p.f0, epsabs=1e-13, epsrel=2e-10, limit=160, full_output=True)
    except ArithmeticError:
        if not at_edge:
            raise
        out = ()
    if len(out) == 3 and math.isfinite(out[0]):
        return out[0] / p.alpha0 if p.gamma == 1 else out[0] * p.alpha0**(p.gamma-2)
    if at_edge:
        # The distance diverges if sigma vanishes at least linearly near k.
        u1, u2 = k + width * 1e-5, k + width * 1e-6
        if u1 != k and u2 != k:
            s1, s2 = _sigma_value(p, u1), _sigma_value(p, u2)
            if s1 > 0 and 0 < s2 / s1 <= 0.101:
                return math.copysign(math.inf, width)
    raise ValueError(f"Integral of 1/sigma did not converge between K={k:.17g} and F0. "
                     "Near a singular endpoint, use representable interior strike bounds.")


def _sabr_x(p, y):
    w = p.nu * y
    scale = math.sqrt((1 - p.rho) * (1 + p.rho))
    x = (np.arcsinh((w - p.rho) / scale) + np.arctanh(p.rho)) / p.nu
    # Near ATM the two inverse-hyperbolic terms cancel.
    small = np.abs(w) < 1e-5
    w0 = w[small]
    x[small] = y[small] * (1 + p.rho * w0 / 2 + (3 * p.rho**2 - 1) * w0**2 / 6)
    return x


def _wing_slopes(p, y, f):
    """Positive root of A h² + B f h + C f² = 1 and its scaled discriminant."""
    decorrelation = (1 - p.rho) * (1 + p.rho)
    offset = p.rho + (p.gamma - 2) * p.nu * y
    A = offset**2 + decorrelation
    v = (1 - p.gamma) * p.nu * f
    disc = 1 - decorrelation * v**2 / A
    # Trial stages may overshoot the branch boundary before the solver locates it.
    root = np.sqrt(A * np.maximum(disc, 0.))
    dot = offset * v
    # Rationalize the positive root when subtracting root - dot loses digits.
    denom = np.where(dot > 0, root + dot, 1.)
    h = np.where(dot > 0, (1-v)*(1+v) / denom, (root-dot)/A)
    return h, disc


def _integrate_transform(p, queries, *, inverse=False):
    """Integrate df/dy=h or dy/df=1/h from zero on each wing."""
    def slope_at(t, state):
        y, f = (state[0], t) if inverse else (t, state[0])
        return _wing_slopes(p, y, f)

    def rhs(t, state):
        h, _ = slope_at(t, state)
        if inverse:
            # Extend only rejected trial stages through a zero slope for event location.
            return [1 / (h if h > 0 else np.finfo(float).eps)]
        return [h]

    def end_of_branch(t, state):
        h, disc = slope_at(t, state)
        return min(h, disc)

    end_of_branch.terminal = True
    result = np.zeros_like(queries)
    for side in (-1, 1):
        mask = side * queries > 0
        if not mask.any():
            continue
        end = side * np.max(side * queries[mask])
        sol = solve_ivp(rhs, (0., end), [0.], method="DOP853", dense_output=True,
                        rtol=2e-12, atol=1e-13, events=end_of_branch)
        if sol.status != 0:
            raise ValueError("ZABR coordinate sweep could not reach the requested wing "
                             "on the real increasing branch. Check gamma, nu, rho and strike bounds.")
        result[mask] = sol.sol(queries[mask])[0]
    return result


def _ode_x_j(p, y):
    """x = z^(1-gamma) f(y) and J = 1/f'(y), including the SABR limit."""
    y = np.asarray(y, dtype=float)
    z = p.alpha0
    if p.nu == 0:
        return z**(1-p.gamma) * y, np.ones_like(y)
    if p.gamma == 1:
        return _sabr_x(p, y), np.hypot(p.nu*y-p.rho, math.sqrt((1-p.rho)*(1+p.rho)))

    scale = z**(1-p.gamma)
    finite = np.isfinite(y)
    if np.isnan(y).any():
        raise ValueError("Undefined ZABR distance.")
    # For gamma>1 a natural boundary at infinite y can have finite x.
    # Check the branch up to the change of sign of rho+(gamma-2)*nu*y.
    probes = []
    for sign in np.unique(np.sign(y[~finite])):
        if p.gamma < 2:
            probes.append(sign * (1 + abs(p.rho)/(2-p.gamma)) / p.nu)
        elif p.gamma > 2 or sign*p.rho >= 0:
            raise ValueError("The increasing ZABR branch has no regular limit on this infinite wing.")
    targets = np.r_[y[finite], probes]
    f = _integrate_transform(p, targets)
    h, disc = _wing_slopes(p, targets, f)
    if not np.isfinite(h).all() or np.any(h <= 0) or np.any(disc <= 0):
        raise ValueError("ZABR coordinates require a real, strictly increasing branch.")
    x, J = np.empty_like(y), np.empty_like(y)
    count = np.count_nonzero(finite)
    x[finite], J[finite] = scale*f[:count], 1/h[:count]
    x[~finite] = (y[~finite] if p.gamma < 1 else
                  np.sign(y[~finite]) * scale / ((p.gamma-1)*p.nu))
    J[~finite] = np.inf
    return x, J


def _ode_inverse_y(p, x):
    if p.nu == 0:
        return x * p.alpha0**(p.gamma-1)
    if p.gamma == 1:
        w = p.nu * x
        return ((1-p.rho)*np.expm1(w) - (1+p.rho)*np.expm1(-w)) / (2*p.nu)
    f = x * p.alpha0**(p.gamma-1)
    y = _integrate_transform(p, f, inverse=True)
    h, disc = _wing_slopes(p, y, f)
    if not np.isfinite(y).all() or not np.isfinite(h).all() or np.any(h <= 0) or np.any(disc <= 0):
        raise ValueError("Cannot invert ZABR x outside the real increasing branch.")
    return y


def ode_coordinates(params, strikes, maturity):
    """Andreasen–Huge, with the analytic SABR map for gamma=1.

    At a regular natural boundary, y or x can be infinite even when theta_squared is zero.
    """
    k = np.asarray(strikes, dtype=float)
    if not np.all(np.isfinite(k)) or not math.isfinite(maturity) or maturity <= 0:
        raise ValueError("Require finite strikes and a positive maturity for ODE coordinates.")
    y = np.array([_ode_y(params, float(s)) for s in k.ravel()])
    x, J = _ode_x_j(params, y)
    local = np.array([_sigma_value(params, s) for s in k.ravel()])
    # For 1<gamma<2, a regular linear zero of sigma gives sigma*J -> 0.
    if params.nu and params.gamma > 1:
        for edge in k.ravel()[~np.isfinite(y)]:
            d = (params.f0 - edge) * 1e-5
            ratio = _sigma_value(params, edge+d/10) / _sigma_value(params, edge+d)
            if params.gamma >= 2 or not np.isclose(ratio, .1, rtol=1e-3):
                raise ValueError("Use finite interior strike bounds for this singular ZABR endpoint.")
    equiv = np.multiply(params.alpha0 * local, J, out=np.zeros_like(y), where=local > 0)
    theta2 = equiv**2 * _normal_tail_factor(np.abs(x) / math.sqrt(maturity))
    if not np.isfinite(theta2).all():
        raise ValueError("Nonfinite theta squared. Check the volatility scale and strike range.")
    return ODECoordinates(*(a.reshape(k.shape) for a in (y, J, x, equiv, theta2)))


def _spline_knots(params, maturity, strikes, strike_bounds, n_knots, x_padding=None):
    """Map a uniform x grid to strikes, appending any requested endpoint at infinite x."""
    k = np.asarray(strikes, dtype=float)
    if k.ndim != 1 or not len(k) or not np.isfinite(k).all():
        raise ValueError("Supply a nonempty finite 1D strike grid.")
    if isinstance(n_knots, bool) or not isinstance(n_knots, (int, np.integer)) or n_knots < 4:
        raise ValueError("n_knots must be an integer of at least 4.")
    if not math.isfinite(maturity) or maturity <= 0:
        raise ValueError("A spline mesh requires a positive maturity.")
    f = params.f0
    root_t = math.sqrt(maturity)
    if strike_bounds is None:
        atm_std = params.alpha0 * _sigma_value(params, f) * root_t
        lo, hi = min(k.min(), f - 4 * atm_std), max(k.max(), f + 5 * atm_std)
    else:
        bounds = np.asarray(strike_bounds, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all():
            raise ValueError("strike_bounds must contain two finite numbers.")
        lo, hi = bounds
    if not lo < f < hi or k.min() < lo or k.max() > hi:
        raise ValueError("strike_bounds must straddle F0 and include all requested strikes.")

    known = {f: 0.0}

    def y_at(s):
        if s not in known:
            known[s] = _ode_y(params, s)
        return known[s]

    # For gamma>1, x can saturate as y diverges. Move unquoted bounds inward
    # so neighboring strikes remain distinct.
    if params.gamma > 1 and params.nu > 0:
        resolution = np.sqrt(np.finfo(float).eps)
        if k.min() > lo and not np.isfinite(y_at(lo)):
            lo += min((k.min()-lo)/2, resolution * max(abs(lo), f-lo))
        if k.max() < hi and not np.isfinite(y_at(hi)):
            hi -= min((hi-k.max())/2, resolution * max(abs(hi), hi-f))
    edge_y = np.array([y_at(hi), y_at(lo)])
    quote_edges = np.unique([k.min(), k.max()])
    # Interior finite neighbors must still fit if the outer quote is at infinite x.
    if k.min() == lo and not np.isfinite(edge_y[1]) and np.any(k > lo):
        quote_edges = np.r_[quote_edges, k[k > lo].min()]
    if k.max() == hi and not np.isfinite(edge_y[0]) and np.any(k < hi):
        quote_edges = np.r_[quote_edges, k[k < hi].max()]
    quote_y = np.array([y_at(s) for s in quote_edges])
    coordinates, _ = _ode_x_j(params, np.r_[edge_y, quote_y])
    edge_x, quote_x = coordinates[:2], coordinates[2:]
    finite = quote_x[np.isfinite(quote_y)]
    first, last = np.min(finite, initial=0.), np.max(finite, initial=0.)
    if x_padding is None:
        left, right = min(-5*root_t, first), max(4*root_t, last)
    else:
        if not math.isfinite(x_padding) or x_padding < 0:
            raise ValueError("x_padding must be finite and nonnegative.")
        left, right = first - x_padding*root_t, last + x_padding*root_t
    if k.max() == hi and np.isfinite(edge_x[0]):
        left = edge_x[0]
    if k.min() == lo and np.isfinite(edge_x[1]):
        right = edge_x[1]
    grid_x = np.linspace(max(edge_x[0], left), min(edge_x[1], right), n_knots)

    # Exact anchors avoid roundoff in the x -> y -> K inversion.
    anchors = {0.0: f, edge_x[0]: hi, edge_x[1]: lo}
    anchors.update(zip(quote_x, quote_edges))
    grid = np.empty(len(grid_x))
    interior = np.array([x not in anchors for x in grid_x])
    grid_y = np.zeros_like(grid_x)
    grid_y[interior] = _ode_inverse_y(params, grid_x[interior])
    for i, (x, target) in enumerate(zip(grid_x, grid_y)):
        if x in anchors:
            grid[i] = anchors[x]
        else:
            grid[i] = brentq(
                lambda s: y_at(s) - target,
                lo,
                hi,
                xtol=np.finfo(float).tiny,
                rtol=8 * np.finfo(float).eps,
            )
    mesh = grid[::-1]
    if k.min() == lo and not np.isfinite(edge_x[1]):
        mesh = np.r_[lo, mesh]
    if k.max() == hi and not np.isfinite(edge_x[0]):
        mesh = np.r_[mesh, hi]
    if np.any(np.diff(mesh) <= 0) or mesh[0] > k.min() or mesh[-1] < k.max():
        raise ValueError("Strike mesh is degenerate; check the scale of sigma and bounds.")
    return mesh


def solve_price_spline(knots, theta_squared, f0, maturity):
    """Solve Lo Presti (2.11), (3.5)–(3.13) by cubic spline collocation.

    At each knot, C_i = (f0-K_i)^+ + g_i M_i, where M_i = C''(K_i)
    and g_i = T theta_i^2 / 2. PPoly.c[:,i] is in descending powers of K-K_i.
    """
    k = np.asarray(knots, dtype=float)
    theta2 = np.asarray(theta_squared, dtype=float)
    if k.ndim != 1 or k.size < 4 or theta2.shape != k.shape:
        raise ValueError("Supply at least four knots and one theta squared per knot.")
    if not np.isfinite(k).all() or np.any(np.diff(k) <= 0):
        raise ValueError("Spline strikes must be finite and strictly increasing.")
    if not np.isfinite(theta2).all() or np.any(theta2 < 0):
        raise ValueError("Theta squared must be finite and nonnegative.")
    if not np.isfinite(f0) or not np.isfinite(maturity) or maturity <= 0:
        raise ValueError("Require a finite forward and a positive finite maturity.")

    h = np.diff(k)
    left, right = h[:-1], h[1:]
    g = 0.5 * maturity * theta2
    # Exact intrinsic secants, including an interval that straddles f0.
    intrinsic_slope = -np.clip((f0 - k[:-1]) / h, 0.0, 1.0)

    # Matching slopes gives hL*Mprev/6 + (hL+hR)*M_i/3 + hR*Mnext/6 = slopeR - slopeL.
    lower = left / 6 - g[:-2] / left
    diag = (left + right) / 3 + g[1:-1] * (1/left + 1/right)
    upper = right / 6 - g[2:] / right
    scale = np.maximum.reduce((abs(lower), diag, abs(upper)))
    bands = np.zeros((5, k.size))
    bands[3, :-2] = lower / scale
    bands[2, 1:-1] = diag / scale
    bands[1, 2:] = upper / scale
    rhs = np.zeros_like(k)
    rhs[1:-1] = np.diff(intrinsic_slope) / scale

    # Not-a-knot at k[1] and k[-2]: (M[i+1]-M[i])/h[i] is continuous.
    bands[2, 0], bands[1, 1], bands[0, 2] = -h[1]/(h[0]+h[1]), 1., -h[0]/(h[0]+h[1])
    bands[4, -3], bands[3, -2], bands[2, -1] = -h[-1]/(h[-2]+h[-1]), 1., -h[-2]/(h[-2]+h[-1])
    m = solve_banded((2, 2), bands, rhs)

    time_value = g * m
    c0 = np.maximum(f0 - k[:-1], 0) + time_value[:-1]
    c1 = intrinsic_slope + np.diff(time_value)/h - h*(2*m[:-1] + m[1:])/6
    c2 = m[:-1] / 2
    c3 = np.diff(m) / (6*h)
    return PPoly(np.stack((c3, c2, c1, c0)), k, extrapolate=False)


@dataclass
class ODESurface:
    """Splines and coordinates follow maturity order. At T=0 both entries are
    None and density is NaN because the terminal law is a point mass at f0.
    """
    prices: np.ndarray
    density: np.ndarray
    splines: tuple
    coordinates: tuple


def solve_ode(params, maturities, strikes, *, n_knots=101, strike_bounds=None, x_padding=None):
    """Price each maturity on a spline mesh within strike_bounds.

    The default x range covers the quotes and [-5, 4]*sqrt(T) within the domain.
    When supplied, x_padding extends each quoted wing by x_padding*sqrt(T).
    """
    t, k = _axes(maturities, strikes)
    if not isinstance(params, ODEParams):
        raise TypeError("Use ODEParams(f0, alpha0, nu, rho, sigma, gamma=...) for solve_ode.")
    if isinstance(n_knots, bool) or not isinstance(n_knots, Integral) or n_knots < 4:
        raise ValueError("n_knots must be an integer of at least four.")
    prices = np.tile(np.maximum(params.f0 - k, 0.), (len(t), 1))
    density = np.full_like(prices, np.nan)
    splines, coordinates = [], []
    for i, maturity in enumerate(t):
        if maturity == 0:
            splines.append(None)
            coordinates.append(None)
            continue
        knots = _spline_knots(params, maturity, k, strike_bounds, n_knots, x_padding)
        state = ode_coordinates(params, knots, maturity)
        spline = solve_price_spline(knots, state.theta_squared, params.f0, maturity)
        prices[i] = spline(k)
        density[i] = spline(k, 2)
        if not np.isfinite(prices[i]).all() or not np.isfinite(density[i]).all():
            raise ValueError("The ODE spline did not produce finite values at every requested strike.")
        splines.append(spline)
        coordinates.append(state)
    return ODESurface(prices, density, tuple(splines), tuple(coordinates))


def ode_prices(params, maturities, strikes, *, n_knots=101, strike_bounds=None, grid_size=None):
    """Return C(T,K) for ODEParams or shifted-CEV ZABR. grid_size is an alias for n_knots."""
    if isinstance(params, ZABR):
        p = params
        def cev(s):
            if p.beta and s < -p.shift:
                raise ValueError("The shifted CEV state function requires S + shift >= 0.")
            return (s + p.shift)**p.beta if p.beta else 1.0
        if strike_bounds is None and p.beta:
            t, k = _axes(maturities, strikes)
            upper = max(p.f0, k[-1]) + max(p.alpha0 * cev(p.f0) * np.sqrt(max(t[-1], 1.)), p.f0+p.shift)
            strike_bounds = (-p.shift, upper)
        params = ODEParams(p.f0, p.alpha0, p.nu, p.rho, cev, gamma=p.gamma)
    if grid_size is not None:
        n_knots = grid_size
    return solve_ode(params, maturities, strikes, n_knots=n_knots, strike_bounds=strike_bounds).prices


def _ode_time_value(spline, coords, f0, T, strikes):
    """Evaluate spline price minus intrinsic without cancelling small wing premiums."""
    k = np.atleast_1d(np.asarray(strikes, dtype=float))
    knots = spline.x
    if np.any((k<knots[0]) | (k>knots[-1])):
        raise ValueError("Strike outside the calibrated ODE spline.")
    curvature = spline(knots, 2)
    theta2 = coords.theta_squared
    premium = T*theta2*curvature/2  # Exact knot equation C_i - intrinsic_i = g_i M_i
    h = np.diff(knots)
    slopes = np.diff(premium)/h - h*(2*curvature[:-1]+curvature[1:])/6
    i = np.clip(np.searchsorted(knots,k,side="right")-1,0,len(h)-1)
    u = k-knots[i]
    smooth_premium = ((spline.c[0,i]*u + curvature[i]/2)*u + slopes[i])*u + premium[i]
    # The polynomial above subtracts the chord of the intrinsic payoff. When F0
    # falls inside a cell, this chord exceeds the actual payoff by a triangle.
    atm_fraction = np.clip((f0-knots[i]) / h[i], 0., 1.)
    chord_gap = np.minimum(u * (1-atm_fraction), (knots[i+1]-k) * atm_fraction)
    return smooth_premium + chord_gap
