# Common-value auctions and the winner's curse

I built this repository to work through a problem that shows up whenever a bank sells an NPL book, or when several lenders bid on the same syndicated corporate loan. The portfolio has one true recovery value. Nobody sees that value at the bid date. Each bidder sees a noisy credit file, a sample of collateral, or a workout model, and then submits a price. The bidder who wins is usually the one whose file was most optimistic. If that bidder treats the private estimate as the value, the winning bid is too high on average. That selection effect is the winner's curse.

The code is a standalone Python model of that auction. The core case is symmetric and risk-neutral, with a closed-form Bayes-Nash bid that I check against Monte Carlo. A second block lets one incumbent bank see a tighter signal than the outside distressed-debt buyers.

## Why the curse shows up in NPL sales and loan syndications

An NPL portfolio does not have a posted price. Recovery depends on collateral values, legal timelines, servicing costs, and which claims survive challenge. The selling bank has lived with the book. An outside buyer builds a recovery estimate from a data tape and a site sample. Those estimates are unbiased only before anyone conditions on winning.

In a first-price sale the highest bid wins and pays its own bid. With several buyers in the room, winning means "my recovery model was the highest one." The average of the highest of several noisy estimates sits above the true recovery. Bidding that estimate, or even bidding the unconditional posterior mean, loses money. The same logic applies on the other side of the market when banks bid for a piece of a syndicated loan: the lender who wins the allocation is often the one who marked the credit too generously.

Two comparative statics matter in practice.

- More bidders make the winner's signal more selected. The curse gets worse as the auction gets more crowded.
- Noisier due diligence widens the gap between the winning signal and the true recovery. A thin data tape is more dangerous than a careful one.

A rational bidder does not bid `E[V | own signal]`. The bidder bids the expected recovery conditional on the adverse news contained in winning, and then shades further because the auction is first-price. That correction is what the equilibrium block computes.

## Model

Face value is normalised to 1, so a recovery rate of 0.47 is 47 cents on the dollar. The benchmark prior is

```text
V ~ Uniform[v_low, v_high] = Uniform[0.20, 0.80].
```

Each bidder `i = 1, ..., N` receives a conditionally independent credit-valuation signal

```text
s_i | V ~ Uniform[V - delta, V + delta].
```

This is the Wilson / Milgrom-Weber uniform-signal model used in the common-value auction literature. The baseline noise is `delta = 0.10`, ten cents on the dollar. Signals can fall outside `[v_low, v_high]`. The posterior of `V` given one signal is uniform on the truncated interval

```text
[max(v_low, s - delta), min(v_high, s + delta)].
```

The naive bid is the posterior mean

```text
b_naive(s) = E[V | S_i = s].
```

In the interior, `v_low + delta <= s <= v_high - delta`, this equals `s`. A naive first-price bidder who wins with an interior signal earns

```text
E[V - s | s is the highest signal, s interior] = - delta * (N - 1) / (N + 1).
```

That loss grows in both `N` and `delta`.

### Second-price equilibrium

In a second-price sealed-bid auction the symmetric risk-neutral bid is the expected recovery conditional on tying with the strongest rival:

```text
b_II(s) = E[V | S_i = s, max_{j != i} S_j = s].
```

On the interior this has the closed form

```text
b_II(s) = s - delta * (N - 2) / N.
```

With two bidders the interior second-price bid equals the signal. With more bidders the bid falls, because a tie for the highest signal is worse news when several other files are also high. The code also uses closed forms on the lower and upper signal regions, where the prior bounds truncate the posterior.

### First-price equilibrium

The first-price bid solves the Milgrom-Weber differential equation. On the lower signal region the bid is

```text
b_I(s) = v_low + (s + delta - v_low) / (N + 1).
```

On the interior it is

```text
b_I(s) = s - delta + (2 * delta / (N + 1))
         * exp( -(N / (2 * delta)) * (s - (v_low + delta)) ).
```

The exponential term dies out quickly as the signal moves above `v_low + delta`, so interior bids sit close to `s - delta`. On the upper signal region the prior ceiling binds, and I integrate the same differential equation forward from the interior boundary. The hazard and the tied-signal value on that region are closed form; only the bid path itself is numerical.

### English auction

The English auction is the irrevocable-exit clock. Bidders watch rivals drop out and infer the dropped signals. Under uniform signals the posterior mean depends on the lowest signal, the highest signal, and the prior bounds. After the first dropout reveals the lowest signal, the price is

```text
0.5 * (max(v_low, s_(N-1) - delta) + min(v_high, s_(1) + delta)).
```

With two bidders this payment equals the second-price payment. With more bidders the extra dropout information raises expected seller revenue. That is the linkage ranking in Milgrom and Weber (1982): English revenue is at least second-price revenue, which is at least first-price revenue, in expectation.

### Asymmetric precision

The extension keeps one incumbent bank at `delta = 0.04` and gives four outside buyers a common noise `delta_out` between 0.04 and 0.16. Naive outsiders bid their own posterior mean. Their winner's curse widens as their due diligence gets noisier. The rational asymmetric bids are not available in closed form, so I compute them by iterated best response on the simulated auction. Under those shaded bids, seller recovery falls as the outsiders become less precise: they retreat, the incumbent wins more often, and the seller collects less.

The package also contains a normal conjugate posterior and a lognormal quadrature posterior. Those are alternative credit priors. The auction tables and charts use the uniform benchmark, because that is the case with a verifiable closed-form bid.

## Numerical results

The tables and charts below come from `python run_analysis.py` with 50,000 auctions per configuration and seed `20261228`. Recovery is reported in cents on the dollar. The prior mean recovery is 50 cents.

Naive first-price winner profit, `delta = 10` cents:

| N | Naive winner profit | Naive money-losing wins | BNE winner profit | BNE bid shade |
|---|---:|---:|---:|---:|
| 2 | -2.78 cents | 72.5% | +4.93 cents | 7.35 cents |
| 3 | -4.17 cents | 83.4% | +4.03 cents | 7.90 cents |
| 5 | -5.57 cents | 92.5% | +2.89 cents | 8.33 cents |
| 8 | -6.49 cents | 96.0% | +2.02 cents | 8.56 cents |
| 12 | -7.06 cents | 97.4% | +1.44 cents | 8.67 cents |

The interior closed form for a naive winner is `-delta * (N - 1) / (N + 1)`. At `N = 5` and `delta = 0.10` that prediction is -6.667 cents. The Monte Carlo average on interior winning signals is -6.676 cents. The same comparison stays within a few hundredths of a cent at the other bidder counts in `outputs/bidders_comparative_statics.csv`.

Noise comparative statics at `N = 5`:

| delta | Naive winner profit | First-price shade | Second-price shade |
|---|---:|---:|---:|
| 4 cents | -2.49 cents | 3.73 cents | 2.27 cents |
| 10 cents | -5.54 cents | 8.34 cents | 5.19 cents |
| 16 cents | -7.83 cents | 11.76 cents | 7.52 cents |

Bayes-Nash winner profit stays positive in every row of that table. The shade rises with noise in both sealed-bid formats, and first-price shading is larger than second-price shading.

Auction-format revenue at `delta = 10` cents, same 50,000 draws within each `N`:

| N | First-price | Second-price | English |
|---|---:|---:|---:|
| 2 | 45.07 cents | 47.22 cents | 47.22 cents |
| 5 | 47.10 cents | 47.65 cents | 48.50 cents |
| 12 | 48.55 cents | 48.67 cents | 49.26 cents |

English revenue is highest, then second-price, then first-price. The gap narrows as `N` grows, because competition already pushes every format toward the true recovery. Winner profit moves the other way: the English winner earns less because the seller extracts more of the surplus.

Asymmetric case, one incumbent at 4 cents of noise and four outsiders, 50,000 auctions:

- If every bidder is naive and outsider noise rises from 4 cents to 16 cents, the outsider's winner profit falls from -2.50 cents to -8.53 cents. The incumbent's naive winner profit moves from -2.49 cents to -0.81 cents. The curse concentrates on the less informed buyer.
- If bidders best-respond, seller recovery falls from 48.15 cents to 44.98 cents over the same range. The incumbent's winner profit rises from 1.83 cents to 6.32 cents. The outside buyer still earns a positive winner profit after shading, but the seller gives up recovery because the less informed bidders no longer compete as hard.

One distinction is worth keeping straight. Naive noisy outsiders can raise the seller's proceeds, because they overbid. The recovery decline above is an equilibrium statement: once outsiders shade against the winner's curse, information asymmetry lowers what the seller collects.

![Naive versus Bayes-Nash winner profit and money-losing win rates](outputs/winners_curse_by_bidders.png)

![Equilibrium bid shading against credit-valuation noise](outputs/bid_shading_and_noise.png)

![Incumbent versus outside buyer under asymmetric due diligence](outputs/asymmetric_information_npl.png)

## Layout

```text
src/winners_curse/model.py         prior, signals, posterior means
src/winners_curse/equilibrium.py   naive bids, BNE bids, formats, Monte Carlo
run_analysis.py                    tables and charts
tests/                             pytest suite
outputs/                           CSV tables and PNG charts from the last run
```

## Usage

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python run_analysis.py
python -m pytest
```

`run_analysis.py` writes

- `outputs/bidders_comparative_statics.csv`
- `outputs/signal_noise_comparative_statics.csv`
- `outputs/auction_format_comparison.csv`
- `outputs/winners_curse_by_bidders.png`
- `outputs/bid_shading_and_noise.png`
- `outputs/asymmetric_information_npl.png`

Useful flags are `--n-sims`, `--seed`, `--delta`, `--v-low`, `--v-high`, and `--outdir`. The default is 50,000 auctions and seed 20261228.

A short symmetric calculation:

```python
from winners_curse.equilibrium import simulate_symmetric_auction

naive = simulate_symmetric_auction(5, 0.10, strategy="naive")
bne = simulate_symmetric_auction(5, 0.10, strategy="bne")
print(naive.mean_winner_profit, bne.mean_winner_profit)
```

## References

- Capen, E. C., R. V. Clapp, and W. M. Campbell. 1971. "Competitive Bidding in High-Risk Situations." *Journal of Petroleum Technology* 23: 641-653.
- Wilson, R. 1977. "A Bidding Model of Perfect Competition." *Review of Economic Studies* 44: 511-518.
- Milgrom, P. R., and R. J. Weber. 1982. "A Theory of Auctions and Competitive Bidding." *Econometrica* 50: 1089-1122.
- Klemperer, P. 2004. *Auctions: Theory and Practice*. Princeton University Press.

The interior bid formulae follow the uniform-signal benchmark in Wilson (1977) and the experimental implementation in Kagel and Levin. I use those formulae here as a credit-auction benchmark, not as a claim that NPL buyers bid exactly that way.

## Limitations

The core model has symmetric, risk-neutral bidders. Real NPL buyers differ in funding costs, servicing platforms, and legal capacity, and some of them are risk-averse or capital-constrained.

The signal is uniform on `[V - delta, V + delta]`. That choice is what makes the equilibrium bid closed form and checkable. A normal or lognormal credit model is closer to some recovery engines, but it does not give the same analytical bid.

There is no reserve price, no bid deposit, and no financing constraint. A seller who sets a reserve, or a buyer who cannot fund a winning bid, changes both revenue and the winner's curse.

The asymmetric equilibrium is a numerical best response, not a closed form. It is good enough to show the direction of the outsider's curse and the seller's recovery, and it should not be read as a solved multi-type auction with the same precision as the symmetric benchmark.

The Monte Carlo uses a fixed seed and 50,000 auctions. The symmetric comparisons are tight. The asymmetric best-response numbers move a little if the seed or the iteration count changes, which is why I treat that block as a comparative-static illustration.
