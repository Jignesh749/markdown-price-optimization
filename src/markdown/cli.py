"""Estimate elasticities from history, optimise this season's markdowns, and
compare against no markdown and a merchant's rule of thumb."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import WEEKS, history, make_skus
from .optimize import estimate_elasticities, optimal_schedule, rule_based, simulate_season


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skus", type=int, default=60)
    ap.add_argument("--sims", type=int, default=30, help="demand-noise simulations per SKU")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    skus = make_skus(a.skus)
    hist = history(skus)
    est = estimate_elasticities(hist)
    skus = skus.merge(est, on="sku")
    rng = np.random.default_rng(0)
    # buyers over-bought: inventory is 1.2-1.8x what full-price demand would sell in a season
    full_price_season = skus.apply(lambda s: s.base_demand * np.exp(-s.decay * np.arange(WEEKS)).sum(), axis=1)
    skus["inventory"] = (full_price_season * rng.uniform(1.2, 1.8, len(skus))).round().astype(int)

    rows, plans = [], []
    for _, s in skus.iterrows():
        opt, _ = optimal_schedule(s.full_price, s.unit_cost, s.inventory, s.est_base, s.est_elasticity, s.est_decay, s.salvage_rate)
        oracle, _ = optimal_schedule(s.full_price, s.unit_cost, s.inventory, s.base_demand, s.true_elasticity, s.decay, s.salvage_rate)
        plans.append({"sku": s.sku, "category": s.category, "inventory": s.inventory,
                      **{f"wk{w + 1}": f"{d:.0%}" for w, d in enumerate(opt)}})
        for name, sched in {"no_markdown": [0.0] * WEEKS, "rule_30_50": rule_based(), "optimised": opt, "oracle": oracle}.items():
            sims = [simulate_season(s, s.inventory, sched, np.random.default_rng(i)) for i in range(a.sims)]
            rows.append({"sku": s.sku, "policy": name, **pd.DataFrame(sims).mean().to_dict()})

    res = pd.DataFrame(rows)
    summ = res.groupby("policy").agg(margin=("margin", "sum"), revenue=("revenue", "sum"),
                                     sell_through=("sell_through", "mean"), leftover_units=("leftover", "sum")).round(1)
    summ["margin_vs_rule"] = (summ.margin / summ.loc["rule_30_50", "margin"] - 1).map(lambda x: f"{x:+.1%}")
    summ = summ.loc[["no_markdown", "rule_30_50", "optimised", "oracle"]]
    err = (skus.est_elasticity - skus.true_elasticity).abs()
    err_raw = (skus.sku_only_elasticity - skus.true_elasticity).abs()
    report = {"skus": len(skus), "elasticity_mae_shrunk": round(err.mean(), 3), "elasticity_mae_sku_only": round(err_raw.mean(), 3),
              "policies": summ.reset_index().to_dict(orient="records")}
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    pd.DataFrame(plans).to_csv(out / "markdown_plan.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(summ.to_string())
    print(f"\nElasticity MAE: shrunk {report['elasticity_mae_shrunk']} vs per-SKU only {report['elasticity_mae_sku_only']}")
    print("\nSample plan:\n", pd.DataFrame(plans).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
