"""Symmetric BNE bids earn non-negative expected profit and match Monte Carlo."""

import numpy as np

from winners_curse.equilibrium import (
    bid_bne_first_price,
    bid_bne_second_price,
    bid_naive,
    simulate_symmetric_auction,
)
from winners_curse.model import UniformCommonValueModel


def test_closed_form_first_price_regions():
    n, delta = 5, 0.10
    v_low, v_high = 0.20, 0.80
    # Lower region
    s = v_low - 0.5 * delta
    expected = v_low + (s + delta - v_low) / (n + 1)
    got = float(bid_bne_first_price(s, n, v_low=v_low, v_high=v_high, delta=delta))
    assert abs(got - expected) < 1e-12
    # Interior
    s = 0.50
    h = (2.0 * delta / (n + 1)) * np.exp(-(n / (2.0 * delta)) * (s - (v_low + delta)))
    expected = s - delta + h
    got = float(bid_bne_first_price(s, n, v_low=v_low, v_high=v_high, delta=delta))
    assert abs(got - expected) < 1e-10


def test_closed_form_second_price_interior_and_bounds():
    n, delta = 5, 0.10
    s = 0.50
    expected = s - delta * (n - 2) / n
    got = float(bid_bne_second_price(s, n, delta=delta))
    assert abs(got - expected) < 1e-12
    # Two-bidder interior second-price bid equals the signal.
    assert abs(float(bid_bne_second_price(0.50, 2, delta=delta)) - 0.50) < 1e-12
    # Lowest signal reveals V = v_low, so the tied value is v_low.
    assert abs(float(bid_bne_second_price(0.10, 5, delta=0.10)) - 0.20) < 1e-12


def test_bne_bids_are_increasing_and_below_naive():
    model = UniformCommonValueModel(delta=0.10, n_bidders=5)
    grid = np.linspace(model.signal_low + 1e-4, model.signal_high - 1e-4, 80)
    naive = bid_naive(grid, model)
    fp = bid_bne_first_price(grid, 5, model)
    sp = bid_bne_second_price(grid, 5, model)
    assert np.all(np.diff(fp) > 0.0)
    assert np.all(np.diff(sp) > 0.0)
    assert np.all(fp <= naive + 1e-10)
    assert np.all(sp <= naive + 1e-10)


def test_bne_expected_profit_nonnegative_and_stable():
    for n in (3, 5, 8):
        a = simulate_symmetric_auction(
            n, 0.10, n_sims=20_000, seed=7, strategy="bne", auction_format="first_price"
        )
        b = simulate_symmetric_auction(
            n, 0.10, n_sims=20_000, seed=7, strategy="bne", auction_format="first_price"
        )
        assert a.mean_winner_profit > -1e-12
        assert a.mean_winner_profit > 3.0 * a.se_winner_profit
        # Same seed reproduces the Monte Carlo mean exactly.
        assert a.mean_winner_profit == b.mean_winner_profit
        # A second seed stays within a tight statistical band of the first.
        c = simulate_symmetric_auction(
            n, 0.10, n_sims=20_000, seed=99, strategy="bne", auction_format="first_price"
        )
        band = 5.0 * np.hypot(a.se_winner_profit, c.se_winner_profit)
        assert abs(a.mean_winner_profit - c.mean_winner_profit) < band


def test_bne_beats_naive_winner_profit():
    naive = simulate_symmetric_auction(
        5, 0.10, n_sims=12_000, seed=5, strategy="naive"
    )
    bne = simulate_symmetric_auction(
        5, 0.10, n_sims=12_000, seed=5, strategy="bne"
    )
    assert bne.mean_winner_profit > 0.0
    assert naive.mean_winner_profit < 0.0
    assert bne.mean_winner_profit > naive.mean_winner_profit
