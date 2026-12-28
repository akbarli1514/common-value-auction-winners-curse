"""Prior, signals, and posterior means."""

import numpy as np

from winners_curse.model import (
    NPLAuctionModel,
    UniformCommonValueModel,
    lognormal_posterior_mean,
    normal_posterior_mean,
)


def test_interior_posterior_mean_equals_signal():
    model = UniformCommonValueModel(v_low=0.20, v_high=0.80, delta=0.10)
    signals = np.array([0.35, 0.50, 0.65])
    means = model.posterior_mean(signals)
    assert np.allclose(means, signals)


def test_boundary_posterior_mean_is_truncated_midpoint():
    model = UniformCommonValueModel(v_low=0.20, v_high=0.80, delta=0.10)
    # Signal below the interior: V lies in [0.20, s + delta].
    s = 0.22
    assert abs(float(model.posterior_mean(s)) - 0.5 * (0.20 + 0.32)) < 1e-12


def test_draws_respect_signal_support():
    model = NPLAuctionModel(delta=0.08, n_bidders=4)
    rng = np.random.default_rng(0)
    values, signals = model.draw(500, rng)
    assert values.min() >= model.v_low
    assert values.max() <= model.v_high
    assert np.all(np.abs(signals - values[:, None]) <= model.delta + 1e-12)
    assert model.cents_on_the_dollar(0.42) == 42.0


def test_normal_posterior_mean_moves_toward_signal():
    mean = float(normal_posterior_mean(0.70, prior_mean=0.40, prior_sd=0.10, signal_sd=0.05))
    assert 0.40 < mean < 0.70


def test_lognormal_posterior_mean_is_positive():
    mean = float(lognormal_posterior_mean(0.45, mu=-0.8, sigma=0.25, signal_sd=0.05)[0])
    assert mean > 0.0
