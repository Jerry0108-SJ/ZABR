from collections.abc import Callable
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ZABR:
    """dF = a (F+shift)^beta dW, da = nu a^gamma dZ, corr(dW,dZ) = rho.

    F is unrestricted for beta=0 and has a floor at -shift for beta>0.
    nu is in the units of the SDE. gamma=1 gives lognormal volatility.
    """

    f0: float
    alpha0: float
    beta: float
    nu: float
    rho: float
    gamma: float = 1.0
    shift: float = 0.0

    def __post_init__(self):
        values = (self.f0, self.alpha0, self.beta, self.nu, self.rho,
                  self.gamma, self.shift)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("All model parameters must be finite.")
        if not (0 <= self.beta <= 1 and self.alpha0 > 0 and self.nu >= 0
                and self.gamma >= 0 and -1 <= self.rho <= 1):
            raise ValueError("Require beta in [0,1], alpha0>0, nu>=0, gamma>=0, |rho|<=1.")
        if self.beta > 0 and self.f0 + self.shift <= 0:
            raise ValueError("A positive beta requires f0 + shift > 0.")


@dataclass(frozen=True)
class ODEParams:
    """ZABR: dS=z*sigma(S)*dW, dz=nu*z**gamma*dZ, z(0)=alpha0.

    sigma receives the unshifted forward and includes any shift. Keep alpha0
    separate. sigma must be positive inside the strike domain but may vanish at an endpoint.
    """

    f0: float
    alpha0: float
    nu: float
    rho: float
    sigma: Callable[[float], float]
    gamma: float = 1.0

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for v in (self.f0, self.alpha0, self.nu, self.rho, self.gamma))
            or self.gamma < 0
            or self.alpha0 <= 0
            or self.nu < 0
            or abs(self.rho) > 1
            or (self.nu > 0 and abs(self.rho) == 1)
        ):
            raise ValueError("Require finite F0, alpha0>0, nu>=0, gamma>=0 and |rho|<1 for nu>0.")
        if not callable(self.sigma) or _sigma_value(self, self.f0) == 0:
            raise ValueError("Supply a scalar sigma(S) with sigma(F0)>0.")


def _sigma_value(p, s):
    try:
        value = float(p.sigma(float(s)))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"sigma({s:g}) must be a finite real scalar; check strike_bounds."
        ) from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"sigma({s:g}) must be finite and nonnegative on the strike domain.")
    return value
