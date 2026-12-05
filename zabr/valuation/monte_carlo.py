from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from ..utilities.numerics import _axes


@dataclass
class MonteCarloResult:
    """Prices and boundary mass use the requested maturities. Paths use the full time grid."""
    prices: np.ndarray
    times: np.ndarray
    forwards: np.ndarray
    volatilities: np.ndarray
    boundary_mass: np.ndarray


def _mc_time_grid(maturities, steps_per_year):
    counts = np.ceil(np.diff(maturities, prepend=0.0) * steps_per_year).astype(int)
    pieces = [np.array([0.0])]
    start = 0.0
    for end, count in zip(maturities, counts):
        if count:
            pieces.append(np.linspace(start, end, count + 1)[1:])
        start = end
    return np.concatenate(pieces), counts.cumsum()


def _mc_vol_step(alpha, noise, dt, p):
    if p.nu == 0:
        return alpha
    if p.gamma == 1:
        return alpha * torch.exp(p.nu * noise - 0.5 * p.nu**2 * dt)
    if p.gamma < 1:
        if p.gamma == 0:
            return (alpha + p.nu * noise).clamp_min_(1e-12)
        return (alpha + p.nu * alpha.pow(p.gamma) * noise).clamp_min_(0)

    # Drift-implicit Lamperti step for Y=alpha**(1-gamma).
    # Its positive quadratic root also avoids explosive Euler overshoots.
    g = p.gamma - 1
    rate = p.nu * alpha.pow(g)
    u = -g * rate * noise
    c = 0.5 * p.gamma * g * rate.square() * dt
    q = 1 + u
    root = torch.hypot(q, 2 * c.sqrt())
    large = 0.5 * (root + q.abs())
    ratio = torch.where(q >= 0, large, c / large)
    # (ratio-1)=(u+c)/(1+c/ratio) retains precision as gamma approaches 1.
    log_ratio = torch.where(ratio > 0.5, torch.log1p((u + c) / (1 + c / ratio)),
                            torch.log(ratio))
    return alpha * torch.exp(-log_ratio / g)


@torch.inference_mode()
def simulate_mc(params, maturities, strikes, *, n_paths=50_000, steps_per_year=128,
                seed=2026, device="cpu", n_keep=None, batch_size=16_384, dtype=None,
                antithetic=True):
    """Average (F_T - K)⁺ over all paths and keep the first n_keep paths.

    The forward uses a log step for beta=1 and absorbs at -shift for 0<beta<1.
    Volatility updates have a 1e-12 floor for gamma=0 and absorb at zero for 0<gamma<1.
    Seeded paths depend on the device, dtype, batch size and antithetic setting.
    """
    maturities, strikes = _axes(maturities, strikes)
    if n_keep is None and isinstance(n_paths, Integral):
        n_keep = min(16, n_paths)
    for name, value, minimum in (("n_paths", n_paths, 1), ("n_keep", n_keep, 0),
                                 ("batch_size", batch_size, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if n_keep > n_paths:
        raise ValueError("n_keep cannot exceed n_paths")
    if not np.isfinite(steps_per_year) or steps_per_year <= 0:
        raise ValueError("steps_per_year must be finite and positive")
    if not isinstance(antithetic, (bool, np.bool_)):
        raise ValueError("antithetic must be True or False")
    device = torch.device(device)
    if dtype is None:
        dtype = torch.float32 if device.type == "mps" else torch.float64
    if dtype not in (torch.float32, torch.float64) or (device.type == "mps" and dtype != torch.float32):
        raise ValueError("Use torch.float32 or torch.float64 (MPS supports float32)")
    rng = torch.Generator(device=device)
    if seed is None:
        rng.seed()
    else:
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("seed must be an integer or None")
        rng.manual_seed(int(seed))

    times, maturity_steps = _mc_time_grid(maturities, steps_per_year)
    deltas = np.diff(times)
    widths = np.sqrt(deltas)
    p = params
    orthogonal = np.sqrt((1 - p.rho) * (1 + p.rho))
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64
    strike_t = torch.as_tensor(strikes, dtype=acc_dtype, device=device)
    prices = torch.zeros((len(maturities), len(strikes)), dtype=acc_dtype, device=device)
    atoms = torch.zeros(len(maturities), dtype=torch.int64, device=device)
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    forwards = np.empty((n_keep, len(times)), dtype=np_dtype)
    volatilities = np.empty_like(forwards)
    for first in range(0, n_paths, batch_size):
        size = min(batch_size, n_paths - first)
        keep = min(size, max(0, n_keep - first))
        draws = (size + 1) // 2 if antithetic else size
        initial = p.f0 if p.beta == 0 else p.f0 + p.shift
        x = torch.full((size,), initial, dtype=dtype, device=device)
        alpha = torch.full_like(x, p.alpha0)
        saved_x = torch.empty((len(times), keep), dtype=dtype, device=device)
        saved_alpha = torch.empty_like(saved_x)
        row = 0
        for step in range(len(times)):
            if keep:
                saved_x[step] = x[:keep] if p.beta == 0 else x[:keep] - p.shift
                saved_alpha[step] = alpha[:keep]
            if row < len(maturities) and step == maturity_steps[row]:
                valid = torch.isfinite(x) & torch.isfinite(alpha)
                if p.beta == 1:
                    valid &= x > 0
                if p.gamma >= 1 and p.alpha0 > 0:
                    valid &= alpha > 0
                if not bool(valid.all()):
                    raise FloatingPointError("ZABR state overflow or underflow; check dtype and time step")
                # Each suffix sum serves every strike lying between two draws.
                terminal = x.to(acc_dtype)
                if p.beta > 0:
                    terminal = terminal - p.shift
                terminal = terminal.sort().values
                index = torch.searchsorted(terminal, strike_t, right=True)
                suffix = torch.cat((terminal.flip((0,)).cumsum(0).flip((0,)), terminal.new_zeros(1)))
                prices[row] += suffix[index] - (size - index) * strike_t
                if p.beta > 0:
                    atoms[row] += (x == 0).sum()
                row += 1
            if step == len(deltas):
                break
            shocks = torch.randn((2, draws), dtype=dtype, device=device, generator=rng)
            shocks *= widths[step]
            if antithetic:
                shocks = torch.stack((shocks, -shocks), dim=-1).reshape(2, -1)[:, :size]
            dw, independent = shocks.unbind()
            dz = p.rho * dw + orthogonal * independent
            if p.beta == 1:
                x = x * torch.exp(alpha * dw - 0.5 * alpha.square() * deltas[step])
            elif p.beta == 0:
                x = x + alpha * dw
            else:
                x = (x + alpha * x.pow(p.beta) * dw).clamp_min_(0)
            alpha = _mc_vol_step(alpha, dz, deltas[step], p)
        if keep:
            forwards[first:first + keep] = saved_x.T.cpu().numpy()
            volatilities[first:first + keep] = saved_alpha.T.cpu().numpy()
    values = prices.cpu().numpy().astype(float) / n_paths
    if maturities[0] == 0:
        values[0] = np.maximum(p.f0 - strikes, 0)
    return MonteCarloResult(values, times, forwards, volatilities,
                            atoms.cpu().numpy() / n_paths)
