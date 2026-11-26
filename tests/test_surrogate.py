import numpy as np
import pytest

from src.surrogate import SURROGATE_TARGETS, train_gpr_surrogate


def test_gpr_surrogate_training_and_validation(domains, schedule, settings):
    gpr = train_gpr_surrogate(domains, schedule, settings, n_samples=35)
    assert set(gpr.validation["target_key"]) == set(SURROGATE_TARGETS)
    fe_r2 = gpr.validation.set_index("target_key").at["Fe_mean_pct", "holdout_R2"]
    assert fe_r2 > 0.80


def test_gpr_surrogate_in_range_vs_extrapolation(domains, schedule, settings):
    gpr = train_gpr_surrogate(domains, schedule, settings, n_samples=35)
    in_pt = gpr.predict(0.55, 500.0, 20000.0)
    assert in_pt["extrapolating"] is False
    assert in_pt["reasons"] == []
    assert 35.0 <= in_pt["targets"]["Fe_mean_pct"]["mean"] <= 46.0

    # Out-of-range blend and ROM rate should flag extrapolation and inflate uncertainty
    out_pt = gpr.predict(0.95, 500.0, 35000.0)
    assert out_pt["extrapolating"] is True
    assert len(out_pt["reasons"]) >= 2
    assert out_pt["targets"]["Fe_mean_pct"]["std"] > in_pt["targets"]["Fe_mean_pct"]["std"]


def test_gpr_sweep_blend(domains, schedule, settings):
    gpr = train_gpr_surrogate(domains, schedule, settings, n_samples=30)
    sw = gpr.sweep_blend(500.0, 20000.0)
    assert len(sw) == 37
    assert sw["extrapolating"].any()
    assert (~sw["extrapolating"]).any()
