"""Linkage principle: English revenue >= second-price >= first-price."""

from winners_curse.equilibrium import simulate_symmetric_auction


def test_revenue_ordering_linkage_principle():
    # Monte Carlo tolerance in recovery-rate units. Differences in the
    # benchmark calibration are several times larger than this band.
    tol = 0.004
    for n in (2, 3, 5, 8, 12):
        revenues = {}
        for fmt in ("first_price", "second_price", "english"):
            result = simulate_symmetric_auction(
                n,
                0.10,
                n_sims=25_000,
                seed=2026,
                auction_format=fmt,
                strategy="bne",
            )
            revenues[fmt] = result.mean_seller_revenue
            assert result.mean_winner_profit > -0.002
        assert revenues["english"] + tol >= revenues["second_price"]
        assert revenues["second_price"] + tol >= revenues["first_price"]
        if n == 2:
            assert abs(revenues["english"] - revenues["second_price"]) < 1e-12
        else:
            assert revenues["english"] > revenues["second_price"] - tol
            assert revenues["second_price"] > revenues["first_price"] - tol
