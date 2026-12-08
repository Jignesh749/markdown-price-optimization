"""Synthetic seasonal apparel: two past seasons of weekly sales with occasional
promotions (the price variation elasticity is learned from), and a current
season where each SKU has fixed inventory to clear before the season ends.

Demand: units = base * season_curve(week) * (price / full_price) ** elasticity * noise.
Elasticity differs by category, and the season curve decays (winter coats sell
in October, not February)."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = {"outerwear": -2.6, "knitwear": -1.9, "accessories": -1.3, "footwear": -2.2}
WEEKS = 12
LADDER = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]   # allowed discount levels


def season_curve(week: np.ndarray, decay: float) -> np.ndarray:
    return np.exp(-decay * week)


def make_skus(n: int = 60, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cats = rng.choice(list(CATEGORIES), n)
    full = np.round(rng.uniform(30, 250, n), -0) - 0.01
    return pd.DataFrame({
        "sku": [f"SKU{i:03d}" for i in range(n)], "category": cats, "full_price": full,
        "unit_cost": np.round(full * rng.uniform(0.35, 0.5, n), 2),
        "true_elasticity": [CATEGORIES[c] + rng.normal(0, 0.25) for c in cats],
        "base_demand": rng.uniform(15, 80, n).round(1),
        "decay": rng.uniform(0.05, 0.2, n).round(3),
        "salvage_rate": 0.15,   # leftover units go to a jobber at 15% of full price
    })


def expected_demand(sku: pd.Series, week, discount) -> np.ndarray:
    price_ratio = 1 - np.asarray(discount)
    return sku.base_demand * season_curve(np.asarray(week), sku.decay) * price_ratio ** sku.true_elasticity


def history(skus: pd.DataFrame, seasons: int = 2, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _, s in skus.iterrows():
        for season in range(seasons):
            for w in range(WEEKS):
                disc = rng.choice(LADDER[:5], p=[0.55, 0.15, 0.15, 0.1, 0.05])
                mu = expected_demand(s, w, disc) * rng.lognormal(0, 0.05)
                rows.append({"sku": s.sku, "category": s.category, "season": season, "week": w,
                             "price": round(s.full_price * (1 - disc), 2), "full_price": s.full_price,
                             "units": int(rng.poisson(mu))})
    return pd.DataFrame(rows)
