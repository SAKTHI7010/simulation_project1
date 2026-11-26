import numpy as np
import pytest

from src.domain_model import default_domain_df, domains_from_df
from src.metrics import (LEVERS, confidence_checks, cv_pct, overall_confidence, perturb_schedule,
                         sensitivity_analysis)


def test_cv_definition():
    v = [40.0, 42.0, 44.0]
    assert cv_pct(v) == pytest.approx(np.std(v, ddof=1) / np.mean(v) * 100)
    assert np.isnan(cv_pct([5.0]))


def test_constant_feed_has_zero_cv(domains, schedule, settings):
    from src.simulator import run_simulation
    for k in domains:
        domains[k].p.update(Fe_sd_pct=0, SiO2_sd_pct=0, moisture_sd_pct=0)
    s = schedule.copy()
    s["blend_frac_A"] = 0.5
    s["rom_rate_dry_tpd"] = 20000
    s["drawdown_tpd"] = 0
    settings.initial_inventory_A_t = settings.initial_inventory_B_t = 30000
    d = run_simulation(domains, s, settings).daily
    assert cv_pct(d["Fe_pct"]) == pytest.approx(0, abs=1e-9)


def test_perturbation_clips_blend(schedule):
    s = perturb_schedule(schedule, "blend_frac_A", 2.0)
    assert s["blend_frac_A"].max() <= 1.0
    s0 = schedule.copy()
    s0["drawdown_tpd"] = 0.0
    s1 = perturb_schedule(s0, "drawdown_tpd", 1.2)
    assert (s1["drawdown_tpd"] > 0).all()   # additive fallback for a zero baseline


def test_sensitivity_ranking(domains, schedule, settings):
    runs, rank = sensitivity_analysis(domains, schedule, settings)
    assert len(runs) == 1 + 2 * len(LEVERS)
    assert set(rank["lever"]) == set(LEVERS)
    assert list(rank["rank_by_Fe_CV"]) == [1, 2, 3]
    assert rank["Fe_CV_pct_swing"].is_monotonic_decreasing
    # the run is deterministic -> ranking repeatable
    _, rank2 = sensitivity_analysis(domains, schedule, settings)
    assert rank.equals(rank2)


def test_confidence_ok_for_example_domains(domains, settings):
    checks = confidence_checks(domains, settings)
    level, _, reasons = overall_confidence(checks)
    assert level == "OK", reasons


def test_confidence_flags_out_of_range_domain(settings):
    df = default_domain_df()
    df.loc[df.parameter == "Fe_pct", "Domain B"] = 25.0
    checks = confidence_checks(domains_from_df(df), settings)
    level, _, reasons = overall_confidence(checks)
    assert level == "OUT_OF_RANGE"
    assert any("Fe head assay" in r for r in reasons)


def test_confidence_caution_band(settings):
    df = default_domain_df()
    df.loc[df.parameter == "Fe_pct", "Domain A"] = 49.0   # 47.8 max, within +10 %
    df.loc[df.parameter == "hematite_pct", "Domain A"] = 56.7
    df.loc[df.parameter == "other_gangue_pct", "Domain A"] = 1.8
    checks = confidence_checks(domains_from_df(df), settings)
    row = checks[(checks.domain.str.startswith("Domain A")) & (checks.check == "Fe head assay (%)")].iloc[0]
    assert row.status == "CAUTION"
