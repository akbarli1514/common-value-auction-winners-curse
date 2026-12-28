"""Optimal BNE shading rises with the number of bidders and with signal noise."""

import numpy as np

from winners_curse.equilibrium import mean_bid_shade


def test_first_price_shade_increases_with_n_and_delta():
    ns = (2, 3, 5, 8, 12)
    deltas = (0.06, 0.10, 0.14)
    for delta in deltas:
        shades = [
            mean_bid_shade(n, delta, "first_price", n_sims=8_000, seed=3) for n in ns
        ]
        assert np.all(np.diff(shades) > 0.0)
    for n in ns:
        shades = [
            mean_bid_shade(n, delta, "first_price", n_sims=8_000, seed=4)
            for delta in deltas
        ]
        assert np.all(np.diff(shades) > 0.0)


def test_second_price_shade_increases_with_n_and_delta():
    ns = (2, 3, 5, 8, 12)
    deltas = (0.06, 0.10, 0.14)
    for delta in deltas:
        shades = [
            mean_bid_shade(n, delta, "second_price", n_sims=8_000, seed=5) for n in ns
        ]
        # Two-bidder second-price shade is about zero in the interior, then rises.
        assert shades[0] < 0.01
        assert np.all(np.diff(shades) > 0.0)
    for n in (3, 5, 8, 12):
        shades = [
            mean_bid_shade(n, delta, "second_price", n_sims=8_000, seed=6)
            for delta in deltas
        ]
        assert np.all(np.diff(shades) > 0.0)


def test_first_price_shades_more_than_second_price():
    fp = mean_bid_shade(5, 0.10, "first_price", n_sims=8_000, seed=8)
    sp = mean_bid_shade(5, 0.10, "second_price", n_sims=8_000, seed=8)
    assert fp > sp > 0.0
