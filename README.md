# Markdown Price Optimisation for Seasonal Inventory

Learns how sensitive each product's demand is to price, then plans **week-by-week markdowns that clear seasonal stock at the highest margin**. It replaces the merchant rule of thumb ("30% off in week 6, 50% off in week 9").

## The problem

Apparel and seasonal retailers routinely buy more than they can sell at full price. Markdowns that come too late leave stock to be dumped at 15 cents on the dollar. Markdowns that come too early or too deep give away margin on items that would have sold anyway. Each SKU's best path depends on its inventory, how fast its season fades, and how price-sensitive its shoppers are, so one blanket rule is wrong for most SKUs.

## Approach

1. **Elasticity estimation**: a log-log demand model per SKU, `log(units) = a + b·log(price/full) + c·week`, fit on two past seasons of weekly sales with occasional promotions. Per-SKU slopes are noisy, so they are **shrunk toward the category estimate** (empirical-Bayes style). That cut elasticity error by 12% with two seasons of history and 16% with one.
2. **Dynamic programming optimiser** over (week, remaining inventory, current discount), with retail business rules:
   - discounts come from a fixed ladder (0–60% in 10% steps),
   - **prices never go back up** within the season,
   - sales are capped by stock on hand, and leftovers are salvaged at 15% of full price.
3. **Evaluation against the true demand curves** with Poisson noise (30 simulated seasons per SKU), comparing no markdown, the merchant rule, the optimised plan, and an oracle that knows the true elasticities.

## Results (60 SKUs, inventory 1.2–1.8× full-price demand)

| Policy | Season margin | Sell-through | Leftover units | vs. rule |
|---|---|---|---|---|
| No markdown | $1,074,620 | 70% | 8,981 | –13.5% |
| Merchant rule (30% wk 6, 50% wk 9) | $1,241,627 | 90% | 1,308 | – |
| **Optimised** | **$1,361,475** | 100% | 1,260 | **+9.7%** |
| Oracle (true elasticities) | $1,376,840 | 100% | 1,281 | +10.9% |

The optimiser captures **89% of the achievable gain** using only estimated elasticities: about **$120k extra margin on 60 SKUs in one season**. It marks down *earlier but shallower* than the rule: most SKUs need 10–20% off for longer, not 50% at the end.

Sample of `reports/markdown_plan.csv`:

| SKU | Category | Inventory | Wk1 | Wk3 | Wk5 | Wk8 | Wk10 | Wk12 |
|---|---|---|---|---|---|---|---|---|
| SKU000 | footwear | 1,129 | 10% | 20% | 20% | 20% | 20% | 20% |
| SKU002 | outerwear | 404 | 0% | 0% | 10% | 10% | 10% | 10% |
| SKU004 | knitwear | 396 | 20% | 20% | 20% | 20% | 30% | 30% |

## Run it

```bash
pip install -e ".[dev]"
markdown-price-optimization --skus 60 --sims 30
pytest -q
```

## In production

- Re-run weekly with actual sell-through (re-optimise from the current week and stock via `start_week`).
- Add cross-price effects within a category, store-level inventory, and a minimum-margin guardrail.
- Elasticities from promotional history are confounded by advertising. Flag SKUs where promo weeks coincided with flyers or holidays.

## Tech

Python · pandas · scikit-learn · dynamic programming (memoised Bellman recursion) · Monte Carlo evaluation · pytest · GitHub Actions
