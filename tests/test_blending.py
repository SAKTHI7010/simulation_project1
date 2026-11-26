import numpy as np
import pytest

from src.blending import blend_assay, blend_fractions, mineral_size_liberation_mass, normalise_rows, p80_mm
from src.domain_model import (DOMAIN_KEYS, MINERALS, N_SIZE, SIZE_UPPER_MM, breakage_density_matrix,
                              default_domain_df, domains_from_df, liberation_matrix, pbm_product_psd,
                              rr_class_fractions, selection_vector, validate_domain)


def test_two_domain_assay_blend_formula():
    # C_feed = (mA*CA + mB*CB) / (mA + mB)
    assert blend_assay([600, 400], [45.0, 35.0]) == pytest.approx((600 * 45 + 400 * 35) / 1000)
    out = blend_assay([1, 3], [[40, 30], [32, 48]])
    assert np.allclose(out, [34.0, 43.5])


def test_blend_fractions_sum_to_one(domains):
    psds = np.array([domains[k].psd() for k in DOMAIN_KEYS])
    for w in ([1, 0], [0.3, 0.7], [5, 5]):
        assert blend_fractions(w, psds).sum() == pytest.approx(1.0)


def test_pbm_selection_and_breakage_matrices(domains):
    s_a = domains["A"].selection_function()
    s_b = domains["B"].selection_function()
    assert s_a[0] == 0.0 and s_b[0] == 0.0
    assert np.all(np.diff(s_a) > 0) and np.all(np.diff(s_b) > 0)
    assert np.all(s_a[1:] > s_b[1:])  # Domain A (hematite-rich) breaks faster than Domain B

    b_a = domains["A"].breakage_matrix()
    assert b_a.shape == (N_SIZE, N_SIZE)
    assert np.allclose(np.tril(b_a), 0.0)  # strictly upper triangular
    assert np.allclose(b_a[:, 1:].sum(axis=0), 1.0)  # progeny columns conserve mass

    p = pbm_product_psd(domains["A"].rom_feed_psd(), s_a, b_a, tau=1.0)
    assert p.sum() == pytest.approx(1.0)
    assert (p >= 0).all()
    assert domains["A"].retained_pct_at(9.4) < domains["B"].retained_pct_at(9.4)
    # Both within the AGEO 1-4 9.4 mm retained envelope [22.5%, 84.6%]
    assert 22.5 <= domains["A"].retained_pct_at(9.4) <= 84.6
    assert 22.5 <= domains["B"].retained_pct_at(9.4) <= 84.6


def test_domain_psd_and_liberation_sum_to_one(domains):
    for k in DOMAIN_KEYS:
        assert domains[k].psd().sum() == pytest.approx(1.0)
        for m in MINERALS:
            lib = domains[k].liberation(m)
            assert np.allclose(lib.sum(axis=1), 1.0)
            assert (lib >= 0).all()
            # liberation decreases with size
            assert np.all(np.diff(lib[:, 0]) <= 1e-12)


def test_rr_and_liberation_edge_cases():
    assert rr_class_fractions(0.01, 1.0).sum() == pytest.approx(1.0)
    s = selection_vector(0.1, 0.5)
    b = breakage_density_matrix(0.5, 0.8, 2.5)
    f = rr_class_fractions(30.0, 0.9)
    assert np.allclose(pbm_product_psd(f, s, b, tau=0.0), f)
    m = liberation_matrix(np.array([0.001, 1, 1000]), 0.3, 1.5, 1.0, 1.0)
    assert np.allclose(m.sum(axis=1), 1.0)


def test_size_liberation_mass_conserves_mineral(domains):
    psds = np.array([domains[k].psd() for k in DOMAIN_KEYS])
    libs = np.array([domains[k].liberation("quartz") for k in DOMAIN_KEYS])
    mat = mineral_size_liberation_mass([300.0, 700.0], psds, libs)
    assert mat.sum() == pytest.approx(1000.0)
    assert np.allclose(normalise_rows(mat).sum(axis=1), 1.0)


def test_p80_monotone():
    fine = rr_class_fractions(2.0, 0.8)
    coarse = rr_class_fractions(20.0, 0.8)
    assert p80_mm(fine, SIZE_UPPER_MM) < p80_mm(coarse, SIZE_UPPER_MM)


def test_default_domains_valid_and_consistent(domains):
    for k in DOMAIN_KEYS:
        assert validate_domain(domains[k]) == []
        assert domains[k].mineralogy_sum() == pytest.approx(100.0)
    assert domains["A"].p["Fe_pct"] > domains["B"].p["Fe_pct"]          # hematite-rich vs quartz-rich
    assert domains["A"].p["SiO2_pct"] < domains["B"].p["SiO2_pct"]


def test_validation_catches_bad_input():
    df = default_domain_df()
    df.loc[df.parameter == "quartz_pct", "Domain A"] = 80.0
    errs = validate_domain(domains_from_df(df)["A"])
    assert any("mineralogy" in e for e in errs)
