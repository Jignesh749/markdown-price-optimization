import numpy as np

from markdown.data import WEEKS, history, make_skus
from markdown.optimize import estimate_elasticities, optimal_schedule, rule_based, simulate_season


def test_elasticity_recovery():
    skus = make_skus(40)
    est = skus.merge(estimate_elasticities(history(skus)), on="sku")
    assert (est.est_elasticity - est.true_elasticity).abs().mean() < 0.35
    assert (est.est_elasticity < 0).all()


def test_schedule_only_deepens_and_has_full_length():
    s = make_skus(1).iloc[0]
    sched, _ = optimal_schedule(s.full_price, s.unit_cost, 500, s.base_demand, s.true_elasticity, s.decay, 0.15)
    assert len(sched) == WEEKS and all(b >= a for a, b in zip(sched, sched[1:]))


def test_no_markdown_when_inventory_is_scarce():
    s = make_skus(1).iloc[0]
    sched, _ = optimal_schedule(s.full_price, s.unit_cost, 5, s.base_demand, s.true_elasticity, s.decay, 0.15)
    assert sched[0] == 0.0


def test_optimised_beats_rule_on_true_demand():
    skus = make_skus(15)
    est = skus.merge(estimate_elasticities(history(skus)), on="sku")
    gain = 0
    for _, s in est.iterrows():
        inv = int(s.base_demand * 12)
        opt, _ = optimal_schedule(s.full_price, s.unit_cost, inv, s.est_base, s.est_elasticity, s.est_decay, 0.15)
        gain += simulate_season(s, inv, opt)["margin"] - simulate_season(s, inv, rule_based())["margin"]
    assert gain > 0
