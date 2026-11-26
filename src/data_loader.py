"""Data extraction.

* Published iron-ore tables (Rodrigues & Brandao 2022) -> clean CSVs with source table/page metadata.
  Values are transcribed from the paper and automatically cross-checked against the PDF text.
* QEMSCAN five-sheet workbook -> parsed CSVs, labelled QEMSCAN_REFERENCE (coal-based, structure only).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .provenance import PUBLISHED_MEASURED, QEMSCAN_REFERENCE

# ---------------------------------------------------------------------------------------------
# Published iron-ore reference data
# ---------------------------------------------------------------------------------------------
PAPER_CITATION = (
    "Rodrigues, R.S. & Brandao, P.R.G. (2022). MLA and optical microscopy as complementary techniques "
    "to the iron ore geometallurgical studies. REM - International Engineering Journal 75(1), 45-54. "
    "DOI 10.1590/0370-44672020750137"
)
PAPER_SAMPLES = ["AGEO 1", "AGEO 2", "AGEO 3", "AGEO 4"]

# Table 3 - Chemical composition of the ROM (%): Fe, SiO2, Al2O3, P, MnO2, LoI (journal p.50, PDF p.6)
TABLE3_ROM_ASSAY = {
    "AGEO 1": (47.8, 27.3, 0.19, 0.020, 0.10, 2.99),
    "AGEO 2": (34.8, 48.1, 0.04, 0.013, 0.02, 2.00),
    "AGEO 3": (38.5, 41.1, 0.24, 0.045, 0.02, 3.49),
    "AGEO 4": (40.5, 39.9, 0.12, 0.030, 0.10, 0.81),
}
# Table 4 - Optical microscopy modal composition of iron-bearing minerals (%): SH, PH, G, MA (p.50 / PDF p.6)
TABLE4_OPTICAL = {
    "AGEO 1": (19.5, 32.1, 44.0, 4.4),
    "AGEO 2": (2.7, 41.1, 44.3, 11.9),
    "AGEO 3": (6.8, 30.2, 59.1, 4.0),
    "AGEO 4": (51.6, 28.2, 15.0, 5.2),
}
# Table 5 - MLA mineral composition (%): hematites + magnetite, goethite (p.51 / PDF p.7)
TABLE5_MLA = {
    "AGEO 1": (53.9, 46.1),
    "AGEO 2": (59.8, 40.2),
    "AGEO 3": (50.2, 49.8),
    "AGEO 4": (77.8, 22.2),
}
# Table 6 - Degree of quartz liberation (%): OM, MLA, relative error (p.52 / PDF p.8)
TABLE6_QTZ_LIB = {
    "AGEO 1": (90.5, 91.2, -0.8),
    "AGEO 2": (78.6, 74.1, 6.1),
    "AGEO 3": (89.0, 90.4, -1.5),
    "AGEO 4": (88.6, 90.4, -2.0),
}
# Size analysis paragraph - mass % retained on the 9.4 mm screen (p.49 / PDF p.5)
SIEVE_9P4_RETAINED = {"AGEO 1": 22.5, "AGEO 2": 84.6, "AGEO 3": 56.1, "AGEO 4": 60.0}

META_COLS = ["source_file", "source_table", "journal_page", "pdf_page", "provenance", "note"]


def _meta(df: pd.DataFrame, table: str, journal_page: int, pdf_page: int, note: str) -> pd.DataFrame:
    df = df.copy()
    df["source_file"] = paths.PAPER_PDF_NAME
    df["source_table"] = table
    df["journal_page"] = journal_page
    df["pdf_page"] = pdf_page
    df["provenance"] = PUBLISHED_MEASURED
    df["note"] = note
    return df


def paper_tables() -> dict[str, pd.DataFrame]:
    """Return the published iron-ore reference tables as clean DataFrames."""
    t3 = pd.DataFrame(
        [(s, *v) for s, v in TABLE3_ROM_ASSAY.items()],
        columns=["sample", "Fe_pct", "SiO2_pct", "Al2O3_pct", "P_pct", "MnO2_pct", "LOI_pct"],
    )
    t4 = pd.DataFrame(
        [(s, *v) for s, v in TABLE4_OPTICAL.items()],
        columns=["sample", "specular_hematite_pct", "porous_hematite_pct", "goethite_pct", "magnetite_pct"],
    )
    t5 = pd.DataFrame(
        [(s, *v) for s, v in TABLE5_MLA.items()],
        columns=["sample", "hematites_plus_magnetite_pct", "goethite_pct"],
    )
    t6 = pd.DataFrame(
        [(s, *v) for s, v in TABLE6_QTZ_LIB.items()],
        columns=["sample", "quartz_liberation_OM_pct", "quartz_liberation_MLA_pct", "relative_error_pct"],
    )
    sv = pd.DataFrame(
        [(s, v) for s, v in SIEVE_9P4_RETAINED.items()], columns=["sample", "mass_retained_9p4mm_pct"]
    )
    return {
        "paper_table3_rom_assay": _meta(
            t3, "Table 3 - Chemical composition of the ROM", 50, 6,
            "ROM head assay, % dry. LoI is reported as PPC in the paper text."),
        "paper_table4_optical_mineralogy": _meta(
            t4, "Table 4 - Mineral composition by optical microscopy", 50, 6,
            "Modal % of iron-bearing minerals only (quartz/gangue excluded); ROM desliming sample."),
        "paper_table5_mla_mineralogy": _meta(
            t5, "Table 5 - Mineral composition by MLA", 51, 7,
            "MLA modal % of iron-bearing minerals; kept separate from Table 4 (different technique)."),
        "paper_table6_quartz_liberation": _meta(
            t6, "Table 6 - Degree of quartz liberation (OM and MLA)", 52, 8,
            "Overall degree of quartz liberation of ROM desliming samples (after grinding)."),
        "paper_sieve_9p4mm": _meta(
            sv, "Section 3.1 size analysis - mass retained on 9.4 mm screen", 49, 5,
            "Single sieve indicator only - NOT a complete particle-size distribution."),
    }


def verify_paper_tables(pdf_path: Path | None = None) -> pd.DataFrame:
    """Cross-check every transcribed number against the text layer of the PDF."""
    pdf_path = Path(pdf_path or paths.PAPER_PDF)
    cols = ["table", "sample", "field", "value", "found_in_pdf_text"]
    try:
        import PyPDF2  # optional dependency
    except ImportError:  # pragma: no cover
        return pd.DataFrame(columns=cols)
    if not pdf_path.exists():
        return pd.DataFrame(columns=cols)
    reader = PyPDF2.PdfReader(str(pdf_path))
    text = "\n".join((p.extract_text() or "") for p in reader.pages).replace(",", ".")
    rows = []
    for name, df in paper_tables().items():
        value_cols = [c for c in df.columns if c not in META_COLS + ["sample"]]
        for _, r in df.iterrows():
            for c in value_cols:
                v = float(r[c])
                cands = {f"{v}", f"{v:.1f}", f"{v:.2f}", f"{v:.3f}"}
                found = any(re.search(r"(?<![\d.])" + re.escape(s) + r"(?!\d)", text) for s in cands)
                rows.append((name, r["sample"], c, v, bool(found)))
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------------------------
# QEMSCAN workbook (coal-based - structure reference only)
# ---------------------------------------------------------------------------------------------
QEMSCAN_SHEETS = [
    "ECD-based PSD",
    "Composition by size",
    "Liberation",
    "Liberation conf limits",
    "Liberation & association",
]
LIB_CLASSES = ["Liberated", "Moderately liberated", "Mostly encapsulated", "Fully encapsulated"]
_LIB_FIX = {"Moderatly liberated": "Moderately liberated"}  # typo in source workbook


def _blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return isinstance(v, str) and not v.strip()


def read_qemscan_raw(path: Path | None = None) -> dict[str, pd.DataFrame]:
    return pd.read_excel(Path(path or paths.QEMSCAN_XLSX), sheet_name=None, header=None)


def parse_psd(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = raw["ECD-based PSD"]
    hdr = df.iloc[1]
    uppers = [float(str(hdr[c]).strip().lstrip("<")) for c in range(2, 7)]
    edges = [0.0] + uppers
    labels = [f"{edges[i]:g}-{edges[i + 1]:g}um" for i in range(len(uppers))]
    rows = []
    for i in range(2, len(df)):
        s = df.iat[i, 0]
        if _blank(s):
            continue
        rows.append([str(s).strip(), *[float(df.iat[i, c]) for c in range(2, 7)], float(df.iat[i, 13])])
    out = pd.DataFrame(rows, columns=["sample", *labels, "mean_ecd_um"])
    out["provenance"] = QEMSCAN_REFERENCE
    out["source_sheet"] = "ECD-based PSD"
    return out


def parse_composition_by_size(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = raw["Composition by size"]
    recs = []
    i = 0
    while i < len(df):
        title = df.iat[i, 1]
        if isinstance(title, str) and "Composition distribution" in title:
            upper = float(re.findall(r"[\d.]+", title)[0])
            hdr = df.iloc[i + 1]
            samples = {c: str(hdr[c]).strip() for c in range(1, df.shape[1]) if not _blank(hdr[c])}
            j = i + 2
            while j < len(df) and not _blank(df.iat[j, 0]):
                label = str(df.iat[j, 0]).strip()
                for c, s in samples.items():
                    recs.append((upper, label, s, float(df.iat[j, c])))
                j += 1
            i = j
        else:
            i += 1
    out = pd.DataFrame(recs, columns=["upper_um", "row_label", "sample", "value_pct_of_sample"])
    uppers = sorted(out["upper_um"].unique())
    lower = {u: (uppers[k - 1] if k else 0.0) for k, u in enumerate(uppers)}
    out["size_bin"] = out["upper_um"].map(lambda u: f"{lower[u]:g}-{u:g}um")

    def comp(lbl: str) -> str:
        if lbl == "Total Mass":
            return "Total"
        if lbl.startswith("Mass %"):
            return "Classified"
        return lbl.replace("Mass ", "", 1)

    out["component"] = out["row_label"].map(comp)
    out["provenance"] = QEMSCAN_REFERENCE
    out["source_sheet"] = "Composition by size"
    return out[["size_bin", "upper_um", "sample", "component", "value_pct_of_sample", "row_label",
                "provenance", "source_sheet"]]


def parse_liberation(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = raw["Liberation"]
    recs = []
    for i in range(len(df) - 1):
        t = df.iat[i, 0]
        if not (isinstance(t, str) and t.strip().lower().endswith("liberation")):
            continue
        mineral = t.strip().split()[0]
        hdr = df.iloc[i + 1]
        left = [_LIB_FIX.get(str(hdr[c]).strip(), str(hdr[c]).strip()) for c in range(1, 5)]
        right = [_LIB_FIX.get(str(hdr[c]).strip(), str(hdr[c]).strip()) for c in range(8, 12)]
        assert left == LIB_CLASSES and right == LIB_CLASSES, f"Unexpected liberation header in {mineral}"
        j = i + 2
        while j < len(df) and not _blank(df.iat[j, 0]):
            rec = {"mineral": mineral, "sample": str(df.iat[j, 0]).strip()}
            for k, cls in enumerate(LIB_CLASSES):
                rec[cls] = float(df.iat[j, 1 + k])
            rec["normalised_sum"] = float(df.iat[j, 5])
            rec["mineral_in_sample_combined_pct"] = float(df.iat[j, 7])
            for k, cls in enumerate(LIB_CLASSES):
                rec[f"mis_{cls}"] = float(df.iat[j, 8 + k])
            recs.append(rec)
            j += 1
    out = pd.DataFrame(recs)
    out["provenance"] = QEMSCAN_REFERENCE
    out["source_sheet"] = "Liberation"
    return out


def parse_liberation_association(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = raw["Liberation & association"]
    recs, header = [], None
    i = 0
    while i < len(df):
        t = df.iat[i, 1]
        if isinstance(t, str) and t.startswith("Liberation & association matrix"):
            m = re.search(r":\s*(\w+)\s+composites", t)
            comp = m.group(1) if m else t
            j = i + 1
            if str(df.iat[j, 0]).strip() == "Sample":
                header = [str(x).strip() for x in df.iloc[j]]
                j += 1
            while j < len(df) and not _blank(df.iat[j, 0]):
                row = df.iloc[j]
                rec = {"composite_mineral": comp, "sample": str(row.iloc[0]).strip()}
                for c in range(2, len(header)):
                    rec[header[c]] = float(row.iloc[c])
                recs.append(rec)
                j += 1
            i = j
        else:
            i += 1
    out = pd.DataFrame(recs)
    out["provenance"] = QEMSCAN_REFERENCE
    out["source_sheet"] = "Liberation & association"
    return out


def qemscan_size_by_liberation(comp_long: pd.DataFrame, lib_wide: pd.DataFrame,
                               sample: str, mineral: str) -> pd.DataFrame:
    """Size-by-liberation matrix (% of the selected mineral's mass) for a QEMSCAN sample.

    The workbook provides mineral mass per size bin ('Composition by size') and the overall
    liberation-class split per mineral ('Liberation'), but no size-resolved liberation. The matrix is
    therefore reproduced under the transparent assumption that the liberation split is the same in every
    size bin. Values sum to 100 % of the mineral.
    """
    sub = comp_long[(comp_long["sample"] == sample) & (comp_long["component"] == mineral)]
    sub = sub.sort_values("upper_um")
    mass = sub["value_pct_of_sample"].to_numpy(float)
    lib = lib_wide[(lib_wide["sample"] == sample) & (lib_wide["mineral"] == mineral)]
    if sub.empty or lib.empty or mass.sum() <= 0:
        return pd.DataFrame(columns=LIB_CLASSES)
    split = lib[LIB_CLASSES].iloc[0].to_numpy(float)
    split = split / split.sum()
    mat = np.outer(mass / mass.sum(), split) * 100.0
    return pd.DataFrame(mat, index=sub["size_bin"].tolist(), columns=LIB_CLASSES)


def qemscan_minerals_with_liberation(comp_long: pd.DataFrame, lib_wide: pd.DataFrame) -> list[str]:
    return sorted(set(comp_long["component"]) & set(lib_wide["mineral"]))


# ---------------------------------------------------------------------------------------------
# Processing / loading
# ---------------------------------------------------------------------------------------------
QEM_PROCESSED = {
    "qemscan_psd": parse_psd,
    "qemscan_composition_by_size": parse_composition_by_size,
    "qemscan_liberation": parse_liberation,
    "qemscan_liberation_association": parse_liberation_association,
}


def process_all(write: bool = True) -> dict[str, pd.DataFrame]:
    """Extract every source table to data/processed/*.csv."""
    paths.ensure_dirs()
    out: dict[str, pd.DataFrame] = dict(paper_tables())
    out["paper_verification"] = verify_paper_tables()
    raw = read_qemscan_raw()
    for name, fn in QEM_PROCESSED.items():
        out[name] = fn(raw)
    if write:
        for name, df in out.items():
            df.to_csv(paths.DATA_PROCESSED / f"{name}.csv", index=False)
        for sheet, df in raw.items():
            safe = re.sub(r"[^A-Za-z0-9]+", "_", sheet).strip("_").lower()
            df.to_csv(paths.DATA_PROCESSED / f"qemscan_raw_{safe}.csv", index=False, header=False)
    return out


def load_processed() -> dict[str, pd.DataFrame]:
    names = list(paper_tables()) + ["paper_verification"] + list(QEM_PROCESSED)
    files = {n: paths.DATA_PROCESSED / f"{n}.csv" for n in names}
    if not all(f.exists() for f in files.values()):
        return process_all(write=True)
    return {n: pd.read_csv(f) for n, f in files.items()}
