#!/usr/bin/env python3
"""Reproducible tables and charts for the NPL winner's-curse model.

Run from the repository root:

    python run_analysis.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from winners_curse.equilibrium import (  # noqa: E402
    mean_bid_shade,
    simulate_asymmetric_npl,
    simulate_symmetric_auction,
)
from winners_curse.model import NPLAuctionModel  # noqa: E402

N_GRID = (2, 3, 5, 8, 12)
N_CHART = tuple(range(2, 13))
DELTA_GRID = (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16)
DELTA_ASYM = (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#222222",
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "lines.linewidth": 2.0,
        }
    )


def build_bidder_table(
    model: NPLAuctionModel, n_sims: int, seed: int
) -> pd.DataFrame:
    rows = []
    for n in N_GRID:
        naive = simulate_symmetric_auction(
            n,
            model.delta,
            n_sims=n_sims,
            seed=seed,
            auction_format="first_price",
            strategy="naive",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        bne = simulate_symmetric_auction(
            n,
            model.delta,
            n_sims=n_sims,
            seed=seed,
            auction_format="first_price",
            strategy="bne",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        rows.append(
            {
                "n_bidders": n,
                "delta": model.delta,
                "n_sims": n_sims,
                "seed": seed,
                "naive_winner_profit": naive.mean_winner_profit,
                "naive_winner_profit_cents": 100.0 * naive.mean_winner_profit,
                "naive_money_losing_win_rate": naive.money_losing_win_rate,
                "naive_seller_revenue": naive.mean_seller_revenue,
                "bne_winner_profit": bne.mean_winner_profit,
                "bne_winner_profit_cents": 100.0 * bne.mean_winner_profit,
                "bne_money_losing_win_rate": bne.money_losing_win_rate,
                "bne_seller_revenue": bne.mean_seller_revenue,
                "bne_bid_shade_cents": 100.0 * bne.mean_bid_shade,
                "analytical_naive_winner_profit_interior": (
                    naive.analytical_naive_winner_profit_interior
                ),
                "mc_naive_winner_profit_interior": naive.mc_naive_winner_profit_interior,
                "bne_profit_se": bne.se_winner_profit,
            }
        )
    return pd.DataFrame(rows)


def build_noise_table(
    model: NPLAuctionModel, n_sims: int, seed: int, n_bidders: int = 5
) -> pd.DataFrame:
    rows = []
    for delta in DELTA_GRID:
        naive = simulate_symmetric_auction(
            n_bidders,
            delta,
            n_sims=n_sims,
            seed=seed + int(round(delta * 1000)),
            auction_format="first_price",
            strategy="naive",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        bne = simulate_symmetric_auction(
            n_bidders,
            delta,
            n_sims=n_sims,
            seed=seed + int(round(delta * 1000)),
            auction_format="first_price",
            strategy="bne",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        shade_fp = mean_bid_shade(
            n_bidders,
            delta,
            "first_price",
            n_sims=max(n_sims // 2, 2000),
            seed=seed,
            v_low=model.v_low,
            v_high=model.v_high,
        )
        shade_sp = mean_bid_shade(
            n_bidders,
            delta,
            "second_price",
            n_sims=max(n_sims // 2, 2000),
            seed=seed,
            v_low=model.v_low,
            v_high=model.v_high,
        )
        rows.append(
            {
                "n_bidders": n_bidders,
                "delta": delta,
                "delta_cents": 100.0 * delta,
                "n_sims": n_sims,
                "naive_winner_profit": naive.mean_winner_profit,
                "naive_winner_profit_cents": 100.0 * naive.mean_winner_profit,
                "naive_money_losing_win_rate": naive.money_losing_win_rate,
                "bne_winner_profit": bne.mean_winner_profit,
                "bne_winner_profit_cents": 100.0 * bne.mean_winner_profit,
                "bne_money_losing_win_rate": bne.money_losing_win_rate,
                "first_price_bid_shade_cents": 100.0 * shade_fp,
                "second_price_bid_shade_cents": 100.0 * shade_sp,
                "analytical_naive_winner_profit_interior": (
                    naive.analytical_naive_winner_profit_interior
                ),
                "mc_naive_winner_profit_interior": naive.mc_naive_winner_profit_interior,
            }
        )
    return pd.DataFrame(rows)


def build_format_table(
    model: NPLAuctionModel, n_sims: int, seed: int
) -> pd.DataFrame:
    rows = []
    for n in N_GRID:
        for fmt in ("first_price", "second_price", "english"):
            bne = simulate_symmetric_auction(
                n,
                model.delta,
                n_sims=n_sims,
                seed=seed,
                auction_format=fmt,
                strategy="bne",
                v_low=model.v_low,
                v_high=model.v_high,
            )
            rows.append(
                {
                    "n_bidders": n,
                    "delta": model.delta,
                    "auction_format": fmt,
                    "n_sims": n_sims,
                    "seed": seed,
                    "mean_value": bne.mean_value,
                    "seller_revenue": bne.mean_seller_revenue,
                    "seller_revenue_cents": 100.0 * bne.mean_seller_revenue,
                    "winner_profit": bne.mean_winner_profit,
                    "winner_profit_cents": 100.0 * bne.mean_winner_profit,
                    "money_losing_win_rate": bne.money_losing_win_rate,
                }
            )
    return pd.DataFrame(rows)


def chart_winners_curse(
    model: NPLAuctionModel, n_sims: int, seed: int, path: Path
) -> None:
    ns = list(N_CHART)
    naive_profit = []
    bne_profit = []
    naive_loss = []
    bne_loss = []
    for n in ns:
        naive = simulate_symmetric_auction(
            n,
            model.delta,
            n_sims=n_sims,
            seed=seed,
            auction_format="first_price",
            strategy="naive",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        bne = simulate_symmetric_auction(
            n,
            model.delta,
            n_sims=n_sims,
            seed=seed,
            auction_format="first_price",
            strategy="bne",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        naive_profit.append(100.0 * naive.mean_winner_profit)
        bne_profit.append(100.0 * bne.mean_winner_profit)
        naive_loss.append(100.0 * naive.money_losing_win_rate)
        bne_loss.append(100.0 * bne.money_losing_win_rate)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), constrained_layout=True)
    axes[0].axhline(0.0, color="#666666", linewidth=1.0, linestyle="--")
    axes[0].plot(ns, naive_profit, marker="o", color="#b23a48", label="Naive bidder")
    axes[0].plot(ns, bne_profit, marker="o", color="#1f4e79", label="Bayes-Nash bidder")
    axes[0].set_xlabel("Competing bidders N")
    axes[0].set_ylabel("Expected winner profit (cents on the dollar)")
    axes[0].set_title("Winner profit in a first-price NPL sale")
    axes[0].legend(frameon=False)

    axes[1].plot(ns, naive_loss, marker="o", color="#b23a48", label="Naive bidder")
    axes[1].plot(ns, bne_loss, marker="o", color="#1f4e79", label="Bayes-Nash bidder")
    axes[1].set_xlabel("Competing bidders N")
    axes[1].set_ylabel("Money-losing wins (percent)")
    axes[1].set_title("How often the winner overpays")
    axes[1].legend(frameon=False)
    fig.suptitle(
        f"Winner's curse, delta = {100 * model.delta:.0f} cents, "
        f"V uniform on [{model.v_low:.2f}, {model.v_high:.2f}]",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_bid_shading(
    model: NPLAuctionModel, n_sims: int, seed: int, path: Path
) -> None:
    deltas = np.array(DELTA_GRID)
    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    for n, ls in ((3, "--"), (5, "-"), (8, ":")):
        shade_fp = [
            100.0
            * mean_bid_shade(
                n,
                float(d),
                "first_price",
                n_sims=max(n_sims // 2, 2000),
                seed=seed,
                v_low=model.v_low,
                v_high=model.v_high,
            )
            for d in deltas
        ]
        shade_sp = [
            100.0
            * mean_bid_shade(
                n,
                float(d),
                "second_price",
                n_sims=max(n_sims // 2, 2000),
                seed=seed,
                v_low=model.v_low,
                v_high=model.v_high,
            )
            for d in deltas
        ]
        ax.plot(
            100.0 * deltas,
            shade_fp,
            linestyle=ls,
            marker="o",
            color="#1f4e79",
            label=f"First-price, N={n}",
        )
        ax.plot(
            100.0 * deltas,
            shade_sp,
            linestyle=ls,
            marker="s",
            color="#c47b2b",
            label=f"Second-price, N={n}",
        )
    ax.set_xlabel("Credit-valuation noise delta (cents on the dollar)")
    ax.set_ylabel("Average BNE bid shade (cents on the dollar)")
    ax.set_title("Equilibrium shading rises with signal noise and competition")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_asymmetric(
    model: NPLAuctionModel, n_sims: int, seed: int, path: Path
) -> pd.DataFrame:
    delta_inc = 0.04
    rows = []
    # Asymmetric best response is heavier than the symmetric simulator.
    n_eval = n_sims
    for delta_out in DELTA_ASYM:
        naive = simulate_asymmetric_npl(
            delta_inc,
            delta_out,
            n_outsiders=4,
            n_sims=n_eval,
            seed=seed,
            strategy="naive",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        bne = simulate_asymmetric_npl(
            delta_inc,
            delta_out,
            n_outsiders=4,
            n_sims=n_eval,
            seed=seed + 17,
            strategy="bne",
            v_low=model.v_low,
            v_high=model.v_high,
        )
        rows.append(
            {
                "delta_incumbent": delta_inc,
                "delta_outsider": delta_out,
                "naive_seller_revenue": naive.seller_revenue,
                "naive_incumbent_winner_profit": naive.incumbent_winner_profit,
                "naive_outsider_winner_profit": naive.outsider_winner_profit,
                "naive_outsider_loss_rate": naive.outsider_money_losing_win_rate,
                "bne_seller_revenue": bne.seller_revenue,
                "bne_incumbent_winner_profit": bne.incumbent_winner_profit,
                "bne_outsider_winner_profit": bne.outsider_winner_profit,
                "bne_incumbent_win_rate": bne.incumbent_win_rate,
                "bne_incumbent_shade": bne.incumbent_mean_shade,
                "bne_outsider_shade": bne.outsider_mean_shade,
            }
        )
    table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), constrained_layout=True)
    x = 100.0 * table["delta_outsider"]
    axes[0].axhline(0.0, color="#666666", linewidth=1.0, linestyle="--")
    axes[0].plot(
        x,
        100.0 * table["naive_incumbent_winner_profit"],
        marker="o",
        color="#1f4e79",
        label="Incumbent, naive",
    )
    axes[0].plot(
        x,
        100.0 * table["naive_outsider_winner_profit"],
        marker="o",
        color="#b23a48",
        label="Outside buyer, naive",
    )
    axes[0].set_xlabel("Outsider signal noise (cents on the dollar)")
    axes[0].set_ylabel("Winner profit (cents on the dollar)")
    axes[0].set_title("Outsider winner's curse widens")
    axes[0].legend(frameon=False)

    axes[1].plot(
        x,
        100.0 * table["bne_seller_revenue"],
        marker="o",
        color="#2f6f4e",
        label="Seller recovery",
    )
    axes[1].set_xlabel("Outsider signal noise (cents on the dollar)")
    axes[1].set_ylabel("Seller recovery (cents on the dollar)", color="#2f6f4e")
    axes[1].set_title("Seller recovery falls as outsiders shade")
    profit_axis = axes[1].twinx()
    profit_axis.plot(
        x,
        100.0 * table["bne_incumbent_winner_profit"],
        marker="s",
        color="#1f4e79",
        label="Incumbent winner profit",
    )
    profit_axis.plot(
        x,
        100.0 * table["bne_outsider_winner_profit"],
        marker="s",
        color="#c47b2b",
        label="Outside buyer winner profit",
    )
    profit_axis.set_ylabel("Winner profit (cents on the dollar)")
    profit_axis.spines["top"].set_visible(False)
    profit_axis.spines["right"].set_visible(True)
    profit_axis.grid(False)
    lines_left, labels_left = axes[1].get_legend_handles_labels()
    lines_right, labels_right = profit_axis.get_legend_handles_labels()
    axes[1].legend(
        lines_left + lines_right,
        labels_left + labels_right,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.18),
        ncol=3,
        fontsize=8,
    )
    fig.suptitle(
        "Incumbent bank (noise 4 cents) versus outside buyers, N = 5",
        fontsize=12,
    )
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--outdir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--delta", type=float, default=0.10)
    parser.add_argument("--v-low", type=float, default=0.20)
    parser.add_argument("--v-high", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _style()
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    model = NPLAuctionModel(
        v_low=args.v_low, v_high=args.v_high, delta=args.delta, n_bidders=5
    )

    bidders = build_bidder_table(model, args.n_sims, args.seed)
    noise = build_noise_table(model, args.n_sims, args.seed)
    formats = build_format_table(model, args.n_sims, args.seed)

    bidders.to_csv(outdir / "bidders_comparative_statics.csv", index=False)
    noise.to_csv(outdir / "signal_noise_comparative_statics.csv", index=False)
    formats.to_csv(outdir / "auction_format_comparison.csv", index=False)

    chart_winners_curse(
        model, args.n_sims, args.seed, outdir / "winners_curse_by_bidders.png"
    )
    chart_bid_shading(
        model, args.n_sims, args.seed, outdir / "bid_shading_and_noise.png"
    )
    asym = chart_asymmetric(
        model, args.n_sims, args.seed, outdir / "asymmetric_information_npl.png"
    )
    asym.to_csv(outdir / "asymmetric_information.csv", index=False)

    print(f"Wrote tables and charts to {outdir}")
    print(bidders.to_string(index=False))
    print(formats.to_string(index=False))


if __name__ == "__main__":
    main()
