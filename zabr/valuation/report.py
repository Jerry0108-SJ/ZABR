from dataclasses import dataclass

import numpy as np

from ..analytics.bachelier import normal_iv, terminal_density
from ..analytics.hagan_sabr import hagan_prices
from ..analytics.zabr_analytics import ODESurface, solve_ode
from ..utilities.numerics import _axes
from .monte_carlo import MonteCarloResult, simulate_mc


@dataclass
class ComparisonResult:
    prices: dict
    ivs: dict
    densities: dict
    mc: MonteCarloResult | None
    ode: ODESurface | None
    figure: object


def run_comparison(maturities, strikes, *, methods, expiry, mc_params=None, mc_options=None,
                   ode_params=None, ode_options=None, hagan_params=None):
    """Compare MC, ODE and Hagan surfaces and plot the selected expiry.

    Densities use interior strikes, with spline curvature for ODE and finite
    differences for MC and Hagan.
    """
    import matplotlib.pyplot as plt

    t, k = _axes(maturities, strikes)
    names = [methods] if isinstance(methods, str) else list(methods)
    names = [str(name).upper() for name in names]
    names = ["ODE" if name == "ZABR" else name for name in names]
    params = {"MC": mc_params, "ODE": ode_params, "HAGAN": hagan_params}
    if not names or len(names) != len(set(names)) or any(n not in params for n in names):
        raise ValueError("Choose one, two or three distinct methods from MC, ODE and Hagan.")
    if any(params[n] is None for n in names):
        raise ValueError("Each selected method needs its own parameter object.")
    rows = np.flatnonzero(np.isclose(t, expiry, atol=1e-12, rtol=1e-12))
    if rows.size != 1 or t[rows[0]] == 0 or len(k) < 3:
        raise ValueError("Choose a positive expiry on the maturity grid and at least three strikes.")
    i = rows.item()

    prices, ivs, densities = {}, {}, {}
    mc = ode = None
    for name in names:
        if name == "MC":
            mc = simulate_mc(mc_params, t, k, **(mc_options or {}))
            call = mc.prices
        elif name == "ODE":
            ode = solve_ode(ode_params, t, k, **(ode_options or {}))
            call = ode.prices
        else:
            call = hagan_prices(hagan_params, t, k)
        prices[name] = call
        ivs[name] = normal_iv(call, params[name].f0, t, k)
        densities[name] = ode.density[:, 1:-1] if name == "ODE" else terminal_density(call, k)

    styles = {"MC": ("Monte Carlo", "#0072B2", "-"),
              "ODE": ("ZABR ODE", "#D55E00", "--"),
              "HAGAN": ("Hagan SABR", "#008468", "-.")}
    fig, (ax_d, ax_v) = plt.subplots(1, 2, figsize=(11.4, 4), layout="constrained")
    for name in names:
        label, color, line = styles[name]
        d, v = densities[name][i], ivs[name][i]
        if name == "MC":
            # A sampled zero time value yields no usable estimate of wing IV.
            usable = prices[name][i] > np.maximum(params[name].f0 - k, 0.)
            v = np.where(usable, v, np.nan)
        interior = k[:-2] >= -params[name].shift if name != "ODE" and params[name].beta > 0 else slice(None)
        d_plot = d[interior]
        tol = 1e-9 * max(1., np.max(np.abs(d_plot), initial=0.))
        density_label = f"{label} (negative curvature)" if np.any(d_plot < -tol) else label
        ax_d.plot(100*k[1:-1][interior], d_plot/100, line, color=color, label=density_label, linewidth=1.8)
        ax_v.plot(100*k, 10_000*v, line, color=color, label=label, linewidth=1.8)
    ax_d.set(title="Terminal density", xlabel="Terminal forward (%)", ylabel="Density per percentage point")
    ax_v.set(title="Bachelier implied volatility", xlabel="Strike (%)", ylabel="Normal IV (bp / √year)")
    ax_d.axhline(0, linewidth=.6, color="0.55")
    for ax in (ax_d, ax_v):
        if len({params[n].f0 for n in names}) == 1:
            ax.axvline(100*params[names[0]].f0, color="0.55", ls=":", lw=.8)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle(f"Expiry {t[i]:g}Y", weight="semibold")
    if mc is not None and mc.boundary_mass[i] > 0:
        ax_d.set_title(f"Terminal density  ·  MC boundary mass {mc.boundary_mass[i]:.2%}")
    return ComparisonResult(prices, ivs, densities, mc, ode, fig)


def _fit_panels(strikes, market, title):
    import matplotlib.pyplot as plt
    fig, (smile, error) = plt.subplots(1, 2, figsize=(11.6, 3.9), layout="constrained")
    smile.scatter(100 * strikes, market, s=26, facecolor="white", edgecolor="#242a30",
                  linewidth=1.15, zorder=4, label="Market A")
    error.axhline(0, color="0.5", linewidth=0.9)
    smile.set(title="Normal volatility smile", ylabel="Annualized normal IV (bp)")
    error.set(title="Deviations at quoted strikes", ylabel="Model − market (bp)")
    for ax in (smile, error):
        ax.set_xlabel("Strike (%)")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(title, fontweight="semibold")
    grid = np.unique(np.r_[np.linspace(strikes[0], strikes[-1], 241), strikes])
    return fig, smile, error, grid


def _fit_line(smile, error, grid, strikes, market, curve, quotes, label, color, style):
    vol = np.ma.masked_invalid(np.asarray(curve(grid), dtype=float).reshape(-1))
    smile.plot(100 * grid, vol, color=color, linestyle=style, linewidth=1.8, label=label)
    error.plot(100 * strikes, np.asarray(quotes).reshape(-1) - market, color=color,
               linestyle=style, marker="o", markersize=3.2, linewidth=1.25, label=label)


def show_fit(label, fit, strikes, market_vol_bp, tag):
    import pandas as pd
    from IPython.display import display
    strikes, market = np.asarray(strikes, float), np.asarray(market_vol_bp, float)
    rows = pd.DataFrame([fit["initial_params"], fit["params"]], index=["ATM-matched start", "Calibrated"])
    rows.index.name = label
    if "initial_weights" in fit:
        e0 = np.asarray(fit["initial_vol_bp"]).reshape(-1) - market
        rows.loc["ATM-matched start", "SSE (market Γ weights)"] = np.dot(fit["initial_weights"], e0**2)
    rows.loc["Calibrated", "SSE (market Γ weights)"] = fit["weighted_sse"]
    display(rows.style.format("{:.7g}", na_rep="—"))
    print(f'ATM error {fit["atm_error_bp"]:+.3g} bp, {fit["solver"].nfev} function evaluations')

    fig, smile, error, grid = _fit_panels(strikes, market, f"{tag}  |  {label}")
    color = "#D55E00" if fit.get("method", label).upper().endswith("ODE") else "#0072B2"
    _fit_line(smile, error, grid, strikes, market, fit["iv_curve"], fit["final_vol_bp"],
              "Calibrated", color, "-")
    for ax in (smile, error):
        ax.legend(frameon=False)
    return fig


def compare_fits(hagan, ode, strikes, market_vol_bp, tag):
    import pandas as pd
    from IPython.display import display
    strikes, market = np.asarray(strikes, float), np.asarray(market_vol_bp, float)
    if not np.array_equal(hagan["weights"], ode["weights"]):
        raise ValueError("Both fits must use the same market gamma weights for comparison.")
    fig, smile, error, grid = _fit_panels(strikes, market, f"{tag}  |  Hagan and ODE vs market")
    metrics = {}
    for label, fit, color, style in (
        ("B · Hagan", hagan, "#0072B2", "--"), ("C · ODE", ode, "#D55E00", "-"),
    ):
        quoted = np.asarray(fit["final_vol_bp"]).reshape(-1)
        diff = quoted - market
        metrics[label] = (np.sqrt(np.mean(diff**2)), np.mean(abs(diff)), np.max(abs(diff)),
                          fit["weighted_sse"])
        _fit_line(smile, error, grid, strikes, market, fit["iv_curve"], quoted, label, color, style)
    for ax in (smile, error):
        ax.legend(frameon=False)

    scores = pd.DataFrame.from_dict(metrics, orient="index",
                                    columns=["RMSE (bp)", "MAE (bp)", "Max |error| (bp)", "SSE (market Γ weights)"])
    scores.index.name = "Model"
    display(scores.style.format("{:.4f}"))
    return fig
