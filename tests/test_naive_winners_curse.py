"""Naive bidding loses money, and the loss deepens with N and noise."""

import numpy as np

from winners_curse.equilibrium import (
    interior_naive_winner_profit,
    simulate_symmetric_auction,
)


N_GRID = (3, 5, 8, 12)
DELTA_GRID = (0.06, 0.10, 0.14)


def test_naive_winner_profit_negative_for_n_at_least_3():
    for n in N_GRID:
        result = simulate_symmetric_auction(
            n,
            0.10,
            n_sims=12_000,
            seed=11,
            auction_format="first_price",
            strategy="naive",
        )
        assert result.mean_winner_profit < 0.0
        # Several standard errors below zero.
        assert result.mean_winner_profit < -5.0 * result.se_winner_profit


def test_naive_winner_profit_worsens_with_n():
    profits = []
    for n in (2, 3, 5, 8, 12):
        result = simulate_symmetric_auction(
            n,
            0.10,
            n_sims=15_000,
            seed=21,
            auction_format="first_price",
            strategy="naive",
        )
        profits.append(result.mean_winner_profit)
    diffs = np.diff(profits)
    assert np.all(diffs < 0.0)


def test_naive_winner_profit_worsens_with_delta():
    profits = []
    for delta in DELTA_GRID:
        result = simulate_symmetric_auction(
            5,
            delta,
            n_sims=15_000,
            seed=31,
            auction_format="first_price",
            strategy="naive",
        )
        profits.append(result.mean_winner_profit)
        assert result.mean_winner_profit < 0.0
    assert np.all(np.diff(profits) < 0.0)


def test_interior_naive_profit_matches_closed_form():
    for n in (3, 5, 8):
        result = simulate_symmetric_auction(
            n,
            0.10,
            n_sims=40_000,
            seed=41,
            auction_format="first_price",
            strategy="naive",
        )
        predicted = interior_naive_winner_profit(n, 0.10)
        assert abs(result.mc_naive_winner_profit_interior - predicted) < 0.004
        assert abs(result.analytical_naive_winner_profit_interior - predicted) < 1e-15
