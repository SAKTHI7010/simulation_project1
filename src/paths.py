"""Central location of project folders and source files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_PROCESSED = DATA / "processed"
DATA_SYNTHETIC = DATA / "synthetic"
OUTPUTS = ROOT / "outputs"

PAPER_PDF_NAME = "download.pdf"
QEMSCAN_XLSX_NAME = "Project1_QEMSCAN_Five_Sheets.xlsx"
GUIDE_PDF_NAME = "Project1_Antigravity_Simple_Build_Guide.pdf"

PAPER_PDF = DATA_RAW / PAPER_PDF_NAME
QEMSCAN_XLSX = DATA_RAW / QEMSCAN_XLSX_NAME
GUIDE_PDF = DATA_RAW / GUIDE_PDF_NAME

DOMAINS_CSV = DATA_SYNTHETIC / "domains.csv"
SCHEDULE_CSV = DATA_SYNTHETIC / "schedule_30day.csv"
SETTINGS_JSON = DATA_SYNTHETIC / "scenario_settings.json"
PROVENANCE_CSV = DATA / "provenance_register.csv"


def ensure_dirs() -> None:
    for p in (DATA_RAW, DATA_PROCESSED, DATA_SYNTHETIC, OUTPUTS):
        p.mkdir(parents=True, exist_ok=True)
