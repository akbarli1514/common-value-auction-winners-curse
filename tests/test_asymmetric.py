"""Asymmetric precision widens the outsider's curse and lowers seller recovery."""

from winners_curse.equilibrium import simulate_asymmetric_npl


def test_outsider_naive_curse_widens_with_noise():
    tight = simulate_asymmetric_npl(
        0.04, 0.06, n_sims=8_000, seed=12, strategy="naive"
    )
    loose = simulate_asymmetric_npl(
        0.04, 0.14, n_sims=8_000, seed=12, strategy="naive"
    )
    assert loose.outsider_winner_profit < tight.outsider_winner_profit
    assert loose.outsider_winner_profit < loose.incumbent_winner_profit


def test_rational_asymmetry_lowers_seller_recovery():
    tight = simulate_asymmetric_npl(
        0.04, 0.05, n_sims=6_000, seed=15, strategy="bne", n_iter=4
    )
    loose = simulate_asymmetric_npl(
        0.04, 0.15, n_sims=6_000, seed=15, strategy="bne", n_iter=4
    )
    assert loose.seller_revenue < tight.seller_revenue
    assert loose.outsider_mean_shade > tight.outsider_mean_shade
