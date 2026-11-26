import numpy as np
import pytest

from src import paths
from src.data_loader import (LIB_CLASSES, paper_tables, parse_composition_by_size, parse_liberation,
                             parse_liberation_association, parse_psd, qemscan_size_by_liberation,
                             read_qemscan_raw, verify_paper_tables)

needs_xlsx = pytest.mark.skipif(not paths.QEMSCAN_XLSX.exists(), reason="QEMSCAN workbook not in data/raw")
needs_pdf = pytest.mark.skipif(not paths.PAPER_PDF.exists(), reason="paper PDF not in data/raw")


def test_paper_tables_values_and_provenance():
    t = paper_tables()
    t3 = t["paper_table3_rom_assay"].set_index("sample")
    assert t3.at["AGEO 2", "Fe_pct"] == 34.8 and t3.at["AGEO 2", "SiO2_pct"] == 48.1
    assert t["paper_table6_quartz_liberation"].set_index("sample").at["AGEO 2", "quartz_liberation_MLA_pct"] == 74.1
    assert list(t["paper_sieve_9p4mm"]["mass_retained_9p4mm_pct"]) == [22.5, 84.6, 56.1, 60.0]
    for df in t.values():
        assert (df["provenance"] == "PUBLISHED_MEASURED").all()
        assert {"source_table", "journal_page", "pdf_page"} <= set(df.columns)
        # AGEO samples are never relabelled as Domain A / B
        assert set(df["sample"]) == {"AGEO 1", "AGEO 2", "AGEO 3", "AGEO 4"}


def test_mineralogy_tables_sum_to_100():
    t = paper_tables()
    t4 = t["paper_table4_optical_mineralogy"]
    t5 = t["paper_table5_mla_mineralogy"]
    assert np.allclose(t4.iloc[:, 1:5].sum(axis=1), 100, atol=0.2)
    assert np.allclose(t5.iloc[:, 1:3].sum(axis=1), 100, atol=0.2)


@needs_pdf
def test_paper_values_found_in_pdf_text():
    v = verify_paper_tables()
    assert len(v) == 64 and v["found_in_pdf_text"].all()


@needs_xlsx
def test_qemscan_parsing():
    raw = read_qemscan_raw()
    psd = parse_psd(raw)
    assert len(psd) == 17
    assert np.allclose(psd.iloc[:, 1:6].sum(axis=1), 100, atol=0.1)
    comp = parse_composition_by_size(raw)
    assert comp["size_bin"].nunique() == 5
    lib = parse_liberation(raw)
    assert set(lib["mineral"]) == {"Clays", "Pyrite", "Quartz"}
    assert np.allclose(lib[LIB_CLASSES].sum(axis=1), 100, atol=1.5)
    assoc = parse_liberation_association(raw)
    assert set(assoc["composite_mineral"]) == {"Clay", "Pyrite", "Quartz"}
    for df in (psd, comp, lib, assoc):
        assert (df["provenance"] == "QEMSCAN_REFERENCE").all()


@needs_xlsx
def test_qemscan_size_by_liberation_matrix_sums_to_100():
    raw = read_qemscan_raw()
    mat = qemscan_size_by_liberation(parse_composition_by_size(raw), parse_liberation(raw), "Br-Dsulf", "Quartz")
    assert mat.shape == (5, 4)
    assert mat.to_numpy().sum() == pytest.approx(100.0)
