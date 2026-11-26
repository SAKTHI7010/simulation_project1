import numpy as np
import pytest

from src.domain_model import MINERALS, SIZE_LABELS
from src.scenario import SimSettings
from src.simulator import run_simulation
from src.stockpile import COMPONENTS, PlugFlowStockpile, WellMixedStockpile, make_stockpile


def test_stockpile_reclaim_proportional_and_bounded():
    sp = WellMixedStockpile()
    sp.add("A", {"dry": 600, "water": 30, "Fe": 270})
    sp.add("B", {"dry": 400, "water": 20, "Fe": 140})
    out, short = sp.reclaim(500)
    assert short == 0
    assert out["A"]["dry"] == pytest.approx(300) and out["B"]["dry"] == pytest.approx(200)
    assert out["A"]["Fe"] / out["A"]["dry"] == pytest.approx(0.45)
    # reclaim beyond inventory is capped and reported
    out, short = sp.reclaim(10_000)
    assert sum(out[k]["dry"] for k in "AB") == pytest.approx(500)
    assert short == pytest.approx(9_500)
    assert sp.dry_total() == pytest.approx(0)
    assert all(v >= 0 for k in "AB" for v in sp.inv[k].values())


def test_plug_flow_fifo_ordering():
    sp = PlugFlowStockpile()
    sp.add_parcel({"A": {"dry": 100, "water": 5, "Fe": 45}, "B": {"dry": 0, "water": 0, "Fe": 0}})
    sp.add_parcel({"A": {"dry": 0, "water": 0, "Fe": 0}, "B": {"dry": 100, "water": 5, "Fe": 35}})
    out1, short1 = sp.reclaim(100)
    assert short1 == 0
    assert out1["A"]["dry"] == pytest.approx(100) and out1["B"]["dry"] == pytest.approx(0)
    out2, short2 = sp.reclaim(150)
    assert short2 == pytest.approx(50)
    assert out2["B"]["dry"] == pytest.approx(100)
    assert sp.dry_total() == pytest.approx(0)


def test_stockpile_rejects_negative_input():
    with pytest.raises(ValueError):
        WellMixedStockpile().add("A", {"dry": -1})
    with pytest.raises(ValueError):
        PlugFlowStockpile().add("A", {"dry": -1})
    with pytest.raises(ValueError):
        make_stockpile("invalid")


@pytest.mark.parametrize("mode", ["well_mixed", "plug_flow"])
def test_mass_balance_closes(domains, schedule, mode):
    s = SimSettings(stockpile_mode=mode)
    res = run_simulation(domains, schedule, s)
    for c in COMPONENTS:
        assert np.allclose(res.mass_balance[f"{c}_closure_t"], 0, atol=1e-6)
    assert (res.inventory[["inv_A_dry_t", "inv_B_dry_t"]] >= 0).all().all()
    assert (res.daily["feed_dry_t"] <= res.daily["reclaim_request_t"] + 1e-9).all()


def test_plug_flow_vs_well_mixed_differ(domains, schedule):
    wm = run_simulation(domains, schedule, SimSettings(stockpile_mode="well_mixed")).daily
    pf = run_simulation(domains, schedule, SimSettings(stockpile_mode="plug_flow")).daily
    # Day 1 sees initial inventory in both; subsequent days differ due to FIFO lag vs exponential mixing
    assert not np.allclose(wm["feed_frac_A"], pf["feed_frac_A"])


def test_feed_mass_equals_sum_of_size_classes(domains, schedule, settings):
    d = run_simulation(domains, schedule, settings).daily
    size_cols = [f"size_{s}_t" for s in SIZE_LABELS]
    assert np.allclose(d[size_cols].sum(axis=1), d["feed_dry_t"])


def test_liberation_fractions_sum_to_one(domains, schedule, settings):
    d = run_simulation(domains, schedule, settings).daily
    for m in MINERALS:
        cols = [c for c in d.columns if c.startswith(f"{m}_") and c.endswith("_frac") and "composite" not in c]
        assert len(cols) == 4
        assert np.allclose(d[cols].sum(axis=1), 1.0)
        assert np.allclose(d[f"{m}_composite_frac"], 1.0 - d[f"{m}_liberated_frac"])


def test_dry_wet_basis_consistent(domains, schedule, settings):
    d = run_simulation(domains, schedule, settings).daily
    assert np.allclose(d["feed_wet_t"], d["feed_dry_t"] / (1 - d["moisture_pct_wet"] / 100))


def test_reproducible_for_fixed_seed(domains, schedule, settings):
    a = run_simulation(domains, schedule, settings).daily
    b = run_simulation(domains, schedule, settings).daily
    assert a.equals(b)
    c = run_simulation(domains, schedule, SimSettings(seed=7)).daily
    assert not np.allclose(a["Fe_pct"], c["Fe_pct"])


def test_feed_grade_between_domain_bounds(domains, schedule, settings):
    d = run_simulation(domains, schedule, settings).daily
    lo = domains["B"].p["Fe_pct"] - 4 * domains["B"].p["Fe_sd_pct"]
    hi = domains["A"].p["Fe_pct"] + 4 * domains["A"].p["Fe_sd_pct"]
    assert d["Fe_pct"].between(lo, hi).all()


def test_shortfall_when_stockpile_runs_out(domains, schedule):
    s = schedule.copy()
    s["drawdown_tpd"] = 50_000
    res = run_simulation(domains, s, SimSettings(initial_inventory_A_t=1000, initial_inventory_B_t=1000))
    assert res.daily["shortfall_t"].sum() > 0
    assert res.warnings
    assert (res.inventory[["inv_A_dry_t", "inv_B_dry_t"]] >= -1e-9).all().all()
