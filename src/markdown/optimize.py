"""Elasticity estimation and markdown optimisation."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .data import LADDER, WEEKS


def estimate_elasticities(hist: pd.DataFrame, shrink: float = 5.0) -> pd.DataFrame:
    """Log-log demand model per SKU with week-of-season control:
        log(units) = a + b*log(price/full) + c*week
    Per-SKU slopes are noisy, so they are shrunk toward the category estimate
    (empirical-Bayes style, weight n / (n + shrink))."""
    h = hist[hist.units > 0].assign(lp=lambda d: np.log(d.price / d.full_price), lu=lambda d: np.log(d.units))
    cat_b = {c: LinearRegression().fit(g[["lp", "week"]], g.lu).coef_[0] for c, g in h.groupby("category")}
    rows = []
    for sku, g in h.groupby("sku"):
        m = LinearRegression().fit(g[["lp", "week"]], g.lu)
        n_var = (g.lp < 0).sum()  # weeks with a discount carry the price signal
        w = n_var / (n_var + shrink)
        cat = g.category.iloc[0]
        decay = -m.coef_[1]
        # base demand: intercept at full price, week 0 (bias-corrected for log-normal error)
        resid_var = np.var(g.lu - m.predict(g[["lp", "week"]]))
        rows.append({"sku": sku, "est_elasticity": w * m.coef_[0] + (1 - w) * cat_b[cat], "sku_only_elasticity": m.coef_[0],
                     "est_decay": decay, "est_base": np.exp(m.intercept_ + resid_var / 2)})
    return pd.DataFrame(rows)


def optimal_schedule(full_price: float, unit_cost: float, inventory: int, base: float, elasticity: float, decay: float,
                     salvage: float, start_week: int = 0, max_step_up: int = 0) -> tuple[list[float], float]:
    """Dynamic programming over (week, inventory, current discount level).
    Discounts may only go deeper (no price increases mid-season, a common retail rule).
    Sales are capped by inventory; leftovers are salvaged at the end."""
    inv_step = max(1, inventory // 200)          # discretise inventory for speed
    levels = len(LADDER)

    def demand(week, lvl):
        return base * np.exp(-decay * week) * (1 - LADDER[lvl]) ** elasticity

    @lru_cache(maxsize=None)
    def V(week, inv, lvl):
        if week == WEEKS or inv <= 0:
            return inv * salvage * full_price, ()
        best = (-np.inf, ())
        for nxt in range(lvl, levels):
            sold = min(inv, int(round(demand(week, nxt) / inv_step)) * inv_step)
            rev = sold * full_price * (1 - LADDER[nxt])
            fut, path = V(week + 1, inv - sold, nxt)
            if rev + fut > best[0]:
                best = (rev + fut, (LADDER[nxt],) + path)
        return best

    value, path = V(start_week, int(inventory), 0)
    return list(path) + [path[-1] if path else 0.0] * (WEEKS - start_week - len(path)), value - unit_cost * inventory


def simulate_season(sku: pd.Series, inventory: int, schedule: list[float], rng: np.random.Generator | None = None) -> dict:
    """Play a markdown schedule against the TRUE demand (with Poisson noise)."""
    inv, revenue, units, weeks_out = inventory, 0.0, 0, None
    for w, d in enumerate(schedule):
        mu = sku.base_demand * np.exp(-sku.decay * w) * (1 - d) ** sku.true_elasticity
        sold = min(inv, rng.poisson(mu) if rng is not None else mu)
        revenue += sold * sku.full_price * (1 - d)
        inv -= sold
        units += sold
        if inv <= 0 and weeks_out is None:
            weeks_out = w + 1
    salvage = inv * sku.salvage_rate * sku.full_price
    return {"revenue": revenue + salvage, "margin": revenue + salvage - inventory * sku.unit_cost,
            "sell_through": units / inventory, "leftover": inv}


def rule_based(week_trigger: int = 6, first: float = 0.3, second: float = 0.5, second_week: int = 9) -> list[float]:
    """Typical merchant rule: 30% off at week 6, 50% off at week 9."""
    return [0.0 if w < week_trigger else first if w < second_week else second for w in range(WEEKS)]
