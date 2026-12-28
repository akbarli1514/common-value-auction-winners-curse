"""Common-value models for an NPL portfolio or distressed-debt pool.

The analytical benchmark is the Wilson / Milgrom-Weber uniform-signal model:
the true recovery rate V is uniform on [v_low, v_high], and each bidder sees a
conditionally independent credit-valuation signal

    s_i | V ~ Uniform[V - delta, V + delta].

Values and bids are recovery rates (fractions of face value). Multiplying by
100 converts a rate into cents on the dollar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_array(x: float | np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float)


@dataclass(frozen=True)
class UniformCommonValueModel:
    """Uniform prior and uniform credit-valuation signals.

    Parameters
    ----------
    v_low, v_high:
        Support of the true recovery rate V.
    delta:
        Half-width of the uniform signal noise. Larger delta means a noisier
        due-diligence signal.
    n_bidders:
        Number of symmetric bidders.
    """

    v_low: float = 0.20
    v_high: float = 0.80
    delta: float = 0.10
    n_bidders: int = 5

    def __post_init__(self) -> None:
        if not (self.v_high > self.v_low):
            raise ValueError("v_high must exceed v_low")
        if self.delta <= 0:
            raise ValueError("delta must be positive")
        if self.delta >= 0.5 * (self.v_high - self.v_low):
            raise ValueError("delta must be smaller than half the prior range")
        if self.n_bidders < 2:
            raise ValueError("n_bidders must be at least 2")

    @property
    def signal_low(self) -> float:
        return self.v_low - self.delta

    @property
    def signal_high(self) -> float:
        return self.v_high + self.delta

    @property
    def interior_low(self) -> float:
        return self.v_low + self.delta

    @property
    def interior_high(self) -> float:
        return self.v_high - self.delta

    def draw(
        self,
        n_sims: int,
        rng: np.random.Generator,
        n_bidders: int | None = None,
        delta: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw true recoveries and private signals.

        Returns
        -------
        values : shape (n_sims,)
        signals : shape (n_sims, n_bidders)
        """
        n = self.n_bidders if n_bidders is None else n_bidders
        d = self.delta if delta is None else delta
        values = rng.uniform(self.v_low, self.v_high, size=n_sims)
        noise = rng.uniform(-d, d, size=(n_sims, n))
        signals = values[:, None] + noise
        return values, signals

    def posterior_bounds(
        self, signal: float | np.ndarray, delta: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Posterior support of V given one uniform signal."""
        d = self.delta if delta is None else delta
        s = _as_array(signal)
        lo = np.maximum(self.v_low, s - d)
        hi = np.minimum(self.v_high, s + d)
        return lo, hi

    def posterior_mean(
        self, signal: float | np.ndarray, delta: float | None = None
    ) -> np.ndarray:
        """E[V | S_i = s] under the uniform prior and uniform signal.

        In the interior, s in [v_low + delta, v_high - delta], this equals s.
        Near the prior bounds the posterior is truncated and the mean is the
        midpoint of the truncated support.
        """
        lo, hi = self.posterior_bounds(signal, delta=delta)
        return 0.5 * (lo + hi)

    def region(self, signal: float | np.ndarray) -> np.ndarray:
        """Signal region: 1 lower bound, 2 interior, 3 upper bound."""
        s = _as_array(signal)
        out = np.full(s.shape, 2, dtype=int)
        out[s < self.interior_low] = 1
        out[s > self.interior_high] = 3
        return out


@dataclass(frozen=True)
class NPLAuctionModel(UniformCommonValueModel):
    """NPL portfolio sale with recovery rates quoted against face value.

    ``face_value`` is the unpaid principal balance. Simulation results are
    stored as recovery rates; ``to_currency`` converts a rate into currency.
    """

    face_value: float = 100_000_000.0
    label: str = "NPL portfolio"

    def to_currency(self, recovery_rate: float | np.ndarray) -> np.ndarray:
        return self.face_value * _as_array(recovery_rate)

    def cents_on_the_dollar(self, recovery_rate: float | np.ndarray) -> np.ndarray:
        return 100.0 * _as_array(recovery_rate)


def normal_posterior_mean(
    signal: float | np.ndarray,
    prior_mean: float,
    prior_sd: float,
    signal_sd: float,
) -> np.ndarray:
    """Conjugate posterior mean when V ~ Normal and s = V + Normal noise.

    This is the Gaussian counterpart of the uniform credit-valuation model.
    The auction analysis itself uses the uniform benchmark, where the
    Bayes-Nash bid has a closed form.
    """
    if prior_sd <= 0 or signal_sd <= 0:
        raise ValueError("standard deviations must be positive")
    s = _as_array(signal)
    prior_prec = 1.0 / prior_sd**2
    signal_prec = 1.0 / signal_sd**2
    return (prior_prec * prior_mean + signal_prec * s) / (prior_prec + signal_prec)


def lognormal_posterior_mean(
    signal: float | np.ndarray,
    mu: float,
    sigma: float,
    signal_sd: float,
    n_grid: int = 401,
) -> np.ndarray:
    """Posterior mean of a lognormal recovery factor given additive noise.

    V = exp(Z) with Z ~ Normal(mu, sigma^2), and s = V + Normal(0, signal_sd^2)
    truncated only by the numerical quadrature. Used as a robustness prior,
    not as the closed-form auction benchmark.
    """
    if sigma <= 0 or signal_sd <= 0:
        raise ValueError("sigma and signal_sd must be positive")
    s = np.atleast_1d(_as_array(signal))
    # Grid on the log-value scale, wide enough for the prior mass.
    z = np.linspace(mu - 8.0 * sigma, mu + 8.0 * sigma, n_grid)
    v = np.exp(z)
    # Trapezoid weights times lognormal density (in z, the normal density).
    dz = z[1] - z[0]
    prior = np.exp(-0.5 * ((z - mu) / sigma) ** 2)
    means = np.empty_like(s)
    for i, si in enumerate(s):
        like = np.exp(-0.5 * ((si - v) / signal_sd) ** 2)
        w = prior * like
        mass = np.trapezoid(w, dx=dz)
        means[i] = np.trapezoid(w * v, dx=dz) / mass
    return means
