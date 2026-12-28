"""Naive bids, Bayes-Nash equilibrium, auction formats, and Monte Carlo.

Symmetric first-price and second-price bids use the Kagel-Levin closed forms
on the lower-bound and interior signal regions, and a closed-form
characterisation of the tied-signal value on the upper-bound region. The
upper-bound first-price bid solves the Milgrom-Weber differential equation
with that closed-form hazard. English auction payments use the
Milgrom-Weber dropout rule, which collapses to a min/max sufficient
statistic under uniform signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp

from winners_curse.model import UniformCommonValueModel


def _broadcast_model(
    model: UniformCommonValueModel | None,
    v_low: float,
    v_high: float,
    delta: float,
    n_bidders: int,
) -> UniformCommonValueModel:
    if model is not None:
        return model
    return UniformCommonValueModel(
        v_low=v_low, v_high=v_high, delta=delta, n_bidders=n_bidders
    )


def bid_naive(
    signal: float | np.ndarray,
    model: UniformCommonValueModel | None = None,
    *,
    v_low: float = 0.20,
    v_high: float = 0.80,
    delta: float = 0.10,
) -> np.ndarray:
    """Naive bid b(s) = E[V | S_i = s], ignoring the news in winning."""
    m = _broadcast_model(model, v_low, v_high, delta, 2)
    d = model.delta if model is not None else delta
    return m.posterior_mean(signal, delta=d)


def _u_upper(signal: np.ndarray, v_high: float, delta: float) -> np.ndarray:
    """Normalised distance of an upper-region signal from the top of the support."""
    return (signal - v_high + delta) / (2.0 * delta)


def bid_bne_second_price(
    signal: float | np.ndarray,
    n_bidders: int,
    model: UniformCommonValueModel | None = None,
    *,
    v_low: float = 0.20,
    v_high: float = 0.80,
    delta: float = 0.10,
) -> np.ndarray:
    """Symmetric second-price BNE: b(s) = E[V | S_i = s, max_{j!=i} S_j = s].

    Closed forms
    ------------
    Lower region, s <= v_low + delta:
        v_low + (s + delta - v_low) / n
    Interior, v_low + delta < s < v_high - delta:
        s - delta * (n - 2) / n
    Upper region:
        s + delta - 2 * delta * ((n - 1) / n) * (1 - u^n) / (1 - u^(n-1))
        with u = (s - v_high + delta) / (2 * delta)
    """
    if n_bidders < 2:
        raise ValueError("n_bidders must be at least 2")
    m = _broadcast_model(model, v_low, v_high, delta, n_bidders)
    d = m.delta if model is not None else delta
    if model is not None:
        n_bidders = model.n_bidders
        v_low, v_high, d = model.v_low, model.v_high, model.delta
    s = np.asarray(signal, dtype=float)
    scalar = s.ndim == 0
    s = np.atleast_1d(s)
    out = np.empty_like(s)

    lower = s <= v_low + d
    upper = s >= v_high - d
    interior = ~(lower | upper)

    out[lower] = v_low + (s[lower] + d - v_low) / n_bidders
    out[interior] = s[interior] - d * (n_bidders - 2) / n_bidders

    if np.any(upper):
        su = s[upper]
        u = np.clip(_u_upper(su, v_high, d), 0.0, 1.0)
        # Limit u -> 1: (1 - u^n) / (1 - u^(n-1)) -> n / (n - 1)
        ratio = np.empty_like(u)
        near_one = u >= 1.0 - 1e-12
        near_zero = u <= 1e-14
        mid = ~(near_one | near_zero)
        ratio[near_one] = n_bidders / (n_bidders - 1)
        ratio[near_zero] = 1.0
        uu = u[mid]
        ratio[mid] = (1.0 - uu**n_bidders) / (1.0 - uu ** (n_bidders - 1))
        out[upper] = su + d - 2.0 * d * ((n_bidders - 1) / n_bidders) * ratio
        # Exact top signal reveals V = v_high.
        out[upper] = np.where(su >= v_high + d - 1e-15, v_high, out[upper])

    return out[0] if scalar else out


def _first_price_closed(
    signal: np.ndarray,
    n_bidders: int,
    v_low: float,
    v_high: float,
    delta: float,
) -> np.ndarray:
    """First-price BNE on the lower and interior regions."""
    s = np.asarray(signal, dtype=float)
    out = np.empty_like(s)
    lower = s < v_low + delta
    # Interior formula is also the published approximation above the interior;
    # callers overwrite the upper region with the ODE solution.
    rest = ~lower
    out[lower] = v_low + (s[lower] + delta - v_low) / (n_bidders + 1)
    if np.any(rest):
        sr = s[rest]
        y = (2.0 * delta / (n_bidders + 1)) * np.exp(
            -(n_bidders / (2.0 * delta)) * (sr - (v_low + delta))
        )
        out[rest] = sr - delta + y
    return out


def _upper_hazard(
    signal: np.ndarray, n_bidders: int, v_high: float, delta: float
) -> np.ndarray:
    """g(s|s) / G(s|s) on the upper signal region, in closed form."""
    u = np.clip(_u_upper(signal, v_high, delta), 0.0, 1.0 - 1e-14)
    # hazard = (n / (2 delta)) * (1 - u^(n-1)) / (1 - u^n)
    # u -> 1 limit: (n - 1) / (2 delta)
    num = 1.0 - u ** (n_bidders - 1)
    den = 1.0 - u**n_bidders
    haz = (n_bidders / (2.0 * delta)) * num / den
    return haz


@lru_cache(maxsize=128)
def _upper_first_price_table(
    n_bidders: int,
    v_low: float,
    v_high: float,
    delta: float,
    n_grid: int = 501,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the first-price ODE on the upper signal region."""
    x0 = v_high - delta
    x1 = v_high + delta
    b0 = float(
        _first_price_closed(np.array([x0]), n_bidders, v_low, v_high, delta)[0]
    )

    def rhs(x: float, b: np.ndarray) -> list[float]:
        xx = np.array([x], dtype=float)
        haz = float(_upper_hazard(xx, n_bidders, v_high, delta)[0])
        vt = float(
            np.asarray(
                bid_bne_second_price(
                    xx, n_bidders, v_low=v_low, v_high=v_high, delta=delta
                )
            ).reshape(-1)[0]
        )
        return [haz * (vt - float(b[0]))]

    sol = solve_ivp(
        rhs,
        (x0, x1 - 1e-10),
        [b0],
        rtol=1e-7,
        atol=1e-9,
        dense_output=True,
        max_step=delta / 80.0,
    )
    if not sol.success:
        raise RuntimeError(f"first-price ODE failed: {sol.message}")
    grid = np.linspace(x0, x1 - 1e-10, n_grid)
    bids = np.asarray(sol.sol(grid)[0], dtype=float)
    # The highest signal reveals V = v_high; the bid approaches that value
    # only in the limit of the continuous solution, so pin the endpoint by
    # the tied-value logic only as an upper cap.
    bids = np.minimum(bids, v_high)
    return grid, bids


def bid_bne_first_price(
    signal: float | np.ndarray,
    n_bidders: int,
    model: UniformCommonValueModel | None = None,
    *,
    v_low: float = 0.20,
    v_high: float = 0.80,
    delta: float = 0.10,
) -> np.ndarray:
    """Symmetric first-price Bayes-Nash bid.

    Lower region (Wilson / Kagel-Levin):
        b(s) = v_low + (s + delta - v_low) / (n + 1)
    Interior:
        b(s) = s - delta + (2 delta / (n + 1))
               * exp( -(n / (2 delta)) * (s - (v_low + delta)) )
    Upper region:
        numerical solution of b'(s) = hazard(s) * (v(s, s) - b(s)),
        started from the interior bid at s = v_high - delta.
    """
    if n_bidders < 2:
        raise ValueError("n_bidders must be at least 2")
    if model is not None:
        n_bidders = model.n_bidders
        v_low, v_high, delta = model.v_low, model.v_high, model.delta
    s = np.asarray(signal, dtype=float)
    scalar = s.ndim == 0
    s = np.atleast_1d(s)
    out = _first_price_closed(s, n_bidders, v_low, v_high, delta)
    upper = s > v_high - delta
    if np.any(upper):
        grid, bids = _upper_first_price_table(
            n_bidders, float(v_low), float(v_high), float(delta)
        )
        out[upper] = np.interp(s[upper], grid, bids)
    # Keep bids inside a sane recovery band.
    out = np.clip(out, v_low, v_high)
    return out[0] if scalar else out


def english_payment(
    signals: np.ndarray,
    delta: float,
    v_low: float,
    v_high: float,
) -> np.ndarray:
    """English auction price under the symmetric Milgrom-Weber equilibrium.

    With uniform signals the posterior mean depends on the lowest and highest
    signals and on the prior bounds. After the lowest signal is revealed by
    the first dropout, the price at which the second-highest signal drops is

        0.5 * (max(v_low, s_(n-1) - delta) + min(v_high, s_(1) + delta)).

    For two bidders this coincides with the second-price payment.
    """
    order = np.sort(signals, axis=1)
    s_min = order[:, 0]
    s_second = order[:, -2]
    lo = np.maximum(v_low, s_second - delta)
    hi = np.minimum(v_high, s_min + delta)
    return 0.5 * (lo + hi)


def interior_naive_winner_profit(n_bidders: int, delta: float) -> float:
    """E[V - s | winner's signal interior] for a naive first-price bidder.

    Equals -delta * (n - 1) / (n + 1).
    """
    return -delta * (n_bidders - 1) / (n_bidders + 1)


def interior_first_price_shade_approx(n_bidders: int, delta: float) -> float:
    """Interior first-price shade relative to the signal, ignoring the vanishing exponential.

    The exact interior bid is s - delta + h(s), so the shade relative to the
    naive interior bid s is delta - h(s), which lies in
    [delta - 2 delta / (n + 1), delta].
    """
    return delta * (1.0 - 2.0 / (n_bidders + 1))


@dataclass
class AuctionResult:
    """Monte Carlo summary for one symmetric auction configuration."""

    n_bidders: int
    delta: float
    auction_format: str
    strategy: str
    n_sims: int
    seed: int
    mean_value: float
    mean_seller_revenue: float
    mean_winner_profit: float
    se_winner_profit: float
    money_losing_win_rate: float
    mean_bid_shade: float
    analytical_naive_winner_profit_interior: float
    mc_naive_winner_profit_interior: float


def _winner_stats(values: np.ndarray, payments: np.ndarray) -> tuple[float, float, float]:
    profit = values - payments
    mean = float(profit.mean())
    se = float(profit.std(ddof=1) / np.sqrt(profit.size))
    loss_rate = float(np.mean(profit < 0.0))
    return mean, se, loss_rate


def simulate_symmetric_auction(
    n_bidders: int,
    delta: float,
    *,
    n_sims: int = 50_000,
    seed: int = 20261228,
    auction_format: str = "first_price",
    strategy: str = "bne",
    v_low: float = 0.20,
    v_high: float = 0.80,
    values: np.ndarray | None = None,
    signals: np.ndarray | None = None,
) -> AuctionResult:
    """Simulate symmetric NPL auctions and summarise winner profit and revenue.

    Parameters
    ----------
    auction_format:
        ``first_price``, ``second_price``, or ``english``.
    strategy:
        ``naive`` or ``bne``. English auctions always use the BNE dropout rule;
        a naive English benchmark drops at the bidder's posterior mean and does
        not update on rivals' exits.
    """
    model = UniformCommonValueModel(
        v_low=v_low, v_high=v_high, delta=delta, n_bidders=n_bidders
    )
    if values is None or signals is None:
        rng = np.random.default_rng(seed)
        values, signals = model.draw(n_sims, rng)
    else:
        n_sims = int(values.shape[0])

    naive = bid_naive(signals, v_low=v_low, v_high=v_high, delta=delta)
    fmt = auction_format.lower()
    strat = strategy.lower()

    if fmt == "first_price":
        if strat == "naive":
            bids = naive
        elif strat == "bne":
            bids = bid_bne_first_price(
                signals, n_bidders, v_low=v_low, v_high=v_high, delta=delta
            )
        else:
            raise ValueError(f"unknown strategy {strategy}")
        winner = np.argmax(bids, axis=1)
        payments = bids[np.arange(n_sims), winner]
        winning_signal = signals[np.arange(n_sims), winner]
    elif fmt == "second_price":
        if strat == "naive":
            bids = naive
        elif strat == "bne":
            bids = bid_bne_second_price(
                signals, n_bidders, v_low=v_low, v_high=v_high, delta=delta
            )
        else:
            raise ValueError(f"unknown strategy {strategy}")
        order = np.argsort(bids, axis=1)
        winner = order[:, -1]
        payments = bids[np.arange(n_sims), order[:, -2]]
        winning_signal = signals[np.arange(n_sims), winner]
    elif fmt == "english":
        if strat == "naive":
            # No dropout inference: each bidder exits at E[V | own signal].
            # The price is the second-highest exit level.
            order = np.argsort(naive, axis=1)
            winner = order[:, -1]
            payments = naive[np.arange(n_sims), order[:, -2]]
            winning_signal = signals[np.arange(n_sims), winner]
        elif strat == "bne":
            payments = english_payment(signals, delta, v_low, v_high)
            winner = np.argmax(signals, axis=1)
            winning_signal = signals[np.arange(n_sims), winner]
            bids = bid_bne_second_price(
                signals, n_bidders, v_low=v_low, v_high=v_high, delta=delta
            )
        else:
            raise ValueError(f"unknown strategy {strategy}")
    else:
        raise ValueError(f"unknown auction format {auction_format}")

    mean_profit, se_profit, loss_rate = _winner_stats(values, payments)
    shade = float(np.mean(naive - bids))

    interior = (winning_signal >= v_low + delta) & (winning_signal <= v_high - delta)
    if strat == "naive" and fmt == "first_price" and np.any(interior):
        # Naive interior bid equals the signal, so winner profit is V - s_win.
        mc_interior = float((values[interior] - winning_signal[interior]).mean())
    else:
        mc_interior = float("nan")

    return AuctionResult(
        n_bidders=n_bidders,
        delta=delta,
        auction_format=fmt,
        strategy=strat,
        n_sims=n_sims,
        seed=seed,
        mean_value=float(values.mean()),
        mean_seller_revenue=float(payments.mean()),
        mean_winner_profit=mean_profit,
        se_winner_profit=se_profit,
        money_losing_win_rate=loss_rate,
        mean_bid_shade=shade,
        analytical_naive_winner_profit_interior=interior_naive_winner_profit(
            n_bidders, delta
        ),
        mc_naive_winner_profit_interior=mc_interior,
    )


def mean_bid_shade(
    n_bidders: int,
    delta: float,
    auction_format: str,
    *,
    n_sims: int = 20_000,
    seed: int = 20261228,
    v_low: float = 0.20,
    v_high: float = 0.80,
) -> float:
    """Average naive bid minus BNE bid, in recovery-rate units."""
    model = UniformCommonValueModel(
        v_low=v_low, v_high=v_high, delta=delta, n_bidders=n_bidders
    )
    rng = np.random.default_rng(seed)
    _, signals = model.draw(n_sims, rng, n_bidders=1)
    s = signals[:, 0]
    naive = bid_naive(s, v_low=v_low, v_high=v_high, delta=delta)
    if auction_format == "first_price":
        bne = bid_bne_first_price(
            s, n_bidders, v_low=v_low, v_high=v_high, delta=delta
        )
    elif auction_format == "second_price":
        bne = bid_bne_second_price(
            s, n_bidders, v_low=v_low, v_high=v_high, delta=delta
        )
    else:
        raise ValueError("shade is defined for first_price and second_price")
    return float(np.mean(naive - bne))


@dataclass
class AsymmetricResult:
    """Incumbent bank versus outside distressed-debt buyers."""

    delta_incumbent: float
    delta_outsider: float
    n_outsiders: int
    n_sims: int
    seed: int
    strategy: str
    seller_revenue: float
    incumbent_winner_profit: float
    outsider_winner_profit: float
    incumbent_win_rate: float
    outsider_money_losing_win_rate: float
    incumbent_mean_shade: float
    outsider_mean_shade: float


def _posterior_mean_vec(
    signal: np.ndarray, delta: float, v_low: float, v_high: float
) -> np.ndarray:
    lo = np.maximum(v_low, signal - delta)
    hi = np.minimum(v_high, signal + delta)
    return 0.5 * (lo + hi)


def _best_response_shade(
    own_signal: np.ndarray,
    opponent_max_bid: np.ndarray,
    values: np.ndarray,
    delta: float,
    v_low: float,
    v_high: float,
    grid: np.ndarray,
) -> np.ndarray:
    """Shade relative to the posterior mean, by simulated best response."""
    shades = np.empty_like(grid)
    bandwidth = 0.40 * delta + 1e-6
    for i, g in enumerate(grid):
        weights = np.exp(-0.5 * ((own_signal - g) / bandwidth) ** 2)
        pm = float(_posterior_mean_vec(np.array([g]), delta, v_low, v_high)[0])
        candidates = np.linspace(max(v_low - 0.05, pm - 0.28), pm, 36)
        best_bid = candidates[0]
        best_u = -1e18
        wsum = float(weights.sum())
        for cand in candidates:
            win = cand > opponent_max_bid
            util = float(np.sum(weights * win * (values - cand)) / wsum)
            if util > best_u:
                best_u = util
                best_bid = cand
        shades[i] = max(pm - best_bid, 0.0)
    # Keep the shade from oscillating wildly across neighbouring signals.
    kernel = np.array([0.25, 0.50, 0.25])
    padded = np.pad(shades, 1, mode="edge")
    smooth = np.convolve(padded, kernel, mode="valid")
    return np.maximum(smooth, 0.0)


def _monotone_bids(signals: np.ndarray, bids: np.ndarray) -> np.ndarray:
    """Project a bid schedule onto a nondecreasing function of the signal."""
    order = np.argsort(signals)
    sorted_bids = bids[order]
    sorted_bids = np.maximum.accumulate(sorted_bids)
    out = np.empty_like(bids)
    out[order] = sorted_bids
    return out


def simulate_asymmetric_npl(
    delta_incumbent: float,
    delta_outsider: float,
    *,
    n_outsiders: int = 4,
    n_sims: int = 50_000,
    seed: int = 20261228,
    strategy: str = "bne",
    v_low: float = 0.20,
    v_high: float = 0.80,
    n_iter: int = 5,
) -> AsymmetricResult:
    """First-price NPL sale with one informed incumbent and noisier outsiders.

    Naive bidders bid E[V | own signal] using their own precision. The rational
    benchmark is a numerically iterated best response: each type shades its
    posterior mean by an amount estimated from simulated opponents. The
    symmetric closed form is not available once precisions differ.
    """
    if delta_outsider < delta_incumbent:
        raise ValueError("outsiders are the less precise bidders in this extension")
    rng = np.random.default_rng(seed)
    values = rng.uniform(v_low, v_high, size=n_sims)
    s_inc = values + rng.uniform(-delta_incumbent, delta_incumbent, size=n_sims)
    s_out = values[:, None] + rng.uniform(
        -delta_outsider, delta_outsider, size=(n_sims, n_outsiders)
    )

    naive_inc = _posterior_mean_vec(s_inc, delta_incumbent, v_low, v_high)
    naive_out = _posterior_mean_vec(s_out, delta_outsider, v_low, v_high)

    if strategy == "naive":
        bid_inc = naive_inc
        bid_out = naive_out
    elif strategy == "bne":
        grid_inc = np.linspace(v_low - delta_incumbent, v_high + delta_incumbent, 21)
        grid_out = np.linspace(v_low - delta_outsider, v_high + delta_outsider, 21)
        shade_inc = np.zeros_like(grid_inc)
        shade_out = np.zeros_like(grid_out)
        bid_inc = naive_inc.copy()
        bid_out = naive_out.copy()
        for _ in range(n_iter):
            shade_inc_new = _best_response_shade(
                s_inc,
                bid_out.max(axis=1),
                values,
                delta_incumbent,
                v_low,
                v_high,
                grid_inc,
            )
            # Representative outsider: opponents are the incumbent and the other outsiders.
            if n_outsiders > 1:
                other_out = bid_out[:, 1:].max(axis=1)
            else:
                other_out = np.full(n_sims, -np.inf)
            opp_for_out = np.maximum(bid_inc, other_out)
            shade_out_new = _best_response_shade(
                s_out[:, 0],
                opp_for_out,
                values,
                delta_outsider,
                v_low,
                v_high,
                grid_out,
            )
            shade_inc = 0.4 * shade_inc + 0.6 * shade_inc_new
            shade_out = 0.4 * shade_out + 0.6 * shade_out_new
            bid_inc = naive_inc - np.interp(s_inc, grid_inc, shade_inc)
            bid_out = naive_out - np.interp(s_out, grid_out, shade_out)
            bid_inc = _monotone_bids(s_inc, bid_inc)
            # Monotonise each outsider against a pooled signal-bid cloud.
            flat_s = s_out.ravel()
            flat_b = bid_out.ravel()
            flat_b = _monotone_bids(flat_s, flat_b)
            bid_out = flat_b.reshape(s_out.shape)
    else:
        raise ValueError(f"unknown strategy {strategy}")

    bids = np.concatenate([bid_inc[:, None], bid_out], axis=1)
    winner = np.argmax(bids, axis=1)
    payments = bids[np.arange(n_sims), winner]
    profit = values - payments
    inc_win = winner == 0
    out_win = ~inc_win

    return AsymmetricResult(
        delta_incumbent=delta_incumbent,
        delta_outsider=delta_outsider,
        n_outsiders=n_outsiders,
        n_sims=n_sims,
        seed=seed,
        strategy=strategy,
        seller_revenue=float(payments.mean()),
        incumbent_winner_profit=float(profit[inc_win].mean()) if np.any(inc_win) else float("nan"),
        outsider_winner_profit=float(profit[out_win].mean()) if np.any(out_win) else float("nan"),
        incumbent_win_rate=float(inc_win.mean()),
        outsider_money_losing_win_rate=(
            float(np.mean(profit[out_win] < 0.0)) if np.any(out_win) else float("nan")
        ),
        incumbent_mean_shade=float(np.mean(naive_inc - bid_inc)),
        outsider_mean_shade=float(np.mean(naive_out - bid_out)),
    )
