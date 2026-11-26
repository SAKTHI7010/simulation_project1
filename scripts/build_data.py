"""Build all project data and the baseline simulation output.

Usage:  python scripts/build_data.py [--reset] [--source-dir PATH]

1. Copies the supplied source files into data/raw/ (if not already there).
2. Extracts the published iron-ore tables + QEMSCAN worksheets to data/processed/*.csv.
3. Writes the ILLUSTRATIVE / SYNTHETIC domain configuration, 30-day schedule and settings.
4. Runs the baseline 30-day simulation, sensitivity analysis and confidence check -> outputs/.
5. Writes the provenance register (data/provenance_register.csv).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import paths  # noqa: E402
from src.data_loader import process_all, qemscan_size_by_liberation  # noqa: E402
from src.domain_model import DOMAIN_KEYS, LIB_CLASSES, MINERALS, SIZE_LABELS, domains_from_df, validate_domain  # noqa: E402
from src.metrics import confidence_checks, overall_confidence, sensitivity_analysis, summarize  # noqa: E402
from src.provenance import (MODEL_OUTPUT, PUBLISHED_MEASURED, QEMSCAN_REFERENCE,  # noqa: E402
                            SYNTHETIC_ASSUMPTION)
from src.scenario import SCHEDULE_UNITS, load_schedule, load_settings, write_synthetic_inputs  # noqa: E402
from src.simulator import run_simulation  # noqa: E402
from src.surrogate import train_gpr_surrogate  # noqa: E402


def copy_raw(source_dir: Path) -> None:
    paths.ensure_dirs()
    for name in (paths.PAPER_PDF_NAME, paths.QEMSCAN_XLSX_NAME, paths.GUIDE_PDF_NAME):
        src, dst = source_dir / name, paths.DATA_RAW / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
        print(f"  raw: {name:48s} {'OK' if dst.exists() else 'MISSING'}")


def provenance_register(domains_df: pd.DataFrame, processed: dict) -> pd.DataFrame:
    rows = []
    for name, df in processed.items():
        if not name.startswith("paper_table") and name != "paper_sieve_9p4mm":
            continue
        for c in df.columns:
            if c in ("sample", "source_file", "source_table", "journal_page", "pdf_page", "provenance", "note"):
                continue
            rows.append((f"{name}.{c}", paths.PAPER_PDF_NAME,
                         f"{df['source_table'].iloc[0]} (journal p.{df['journal_page'].iloc[0]}, "
                         f"PDF p.{df['pdf_page'].iloc[0]})", PUBLISHED_MEASURED, df["note"].iloc[0]))
    for name in ("qemscan_psd", "qemscan_composition_by_size", "qemscan_liberation",
                 "qemscan_liberation_association"):
        rows.append((name, paths.QEMSCAN_XLSX_NAME, processed[name]["source_sheet"].iloc[0], QEMSCAN_REFERENCE,
                     "Coal-based workbook - structure/workflow reference only, never used as iron-ore values"))
    for _, r in domains_df.iterrows():
        rows.append((f"domain.{r['parameter']}", "data/synthetic/domains.csv", r["description"],
                     r["provenance"], f"A = {r['Domain A']}, B = {r['Domain B']} [{r['unit']}]"))
    for c, u in SCHEDULE_UNITS.items():
        rows.append((f"schedule.{c}", "data/synthetic/schedule_30day.csv", u, SYNTHETIC_ASSUMPTION,
                     "ILLUSTRATIVE / SYNTHETIC 30-day schedule"))
    for k in ("stockpile_mode", "initial_inventory_A_t", "initial_inventory_B_t",
              "moisture_range_min_pct", "moisture_range_max_pct", "ref_liberation_size_mm"):
        rows.append((f"settings.{k}", "data/synthetic/scenario_settings.json", k, SYNTHETIC_ASSUMPTION, ""))
    for c in ("simulation_daily.csv", "inventory.csv", "sensitivity_runs.csv", "sensitivity_ranking.csv",
              "confidence_checks.csv", "surrogate_validation.csv"):
        rows.append((f"outputs.{c}", f"outputs/{c}", "Simulator output", MODEL_OUTPUT, "Prototype - not plant-validated"))
    return pd.DataFrame(rows, columns=["field", "source_file", "source_location", "provenance", "note"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="overwrite synthetic inputs with the example scenario")
    ap.add_argument("--source-dir", default=str(ROOT.parent), help="folder holding the supplied files")
    a = ap.parse_args()

    print("[1/5] Raw source files")
    copy_raw(Path(a.source_dir))

    print("[2/5] Extracting published tables and QEMSCAN worksheets")
    processed = process_all(write=True)
    ver = processed["paper_verification"]
    print(f"  paper values verified against PDF text: {int(ver['found_in_pdf_text'].sum())}/{len(ver)}")
    for name, df in processed.items():
        print(f"  data/processed/{name}.csv  {df.shape}")
    comp, lib = processed["qemscan_composition_by_size"], processed["qemscan_liberation"]
    mat = qemscan_size_by_liberation(comp, lib, "Br-Dsulf", "Quartz")
    mat.to_csv(paths.DATA_PROCESSED / "qemscan_size_by_liberation_example_BrDsulf_quartz.csv")

    print("[3/5] Synthetic inputs (ILLUSTRATIVE / SYNTHETIC)")
    write_synthetic_inputs(overwrite=a.reset)
    domains_df = pd.read_csv(paths.DOMAINS_CSV)
    schedule = load_schedule()
    settings = load_settings()
    domains = domains_from_df(domains_df)
    errs = [e for k in DOMAIN_KEYS for e in validate_domain(domains[k])]
    if errs:
        raise SystemExit("Domain validation failed: " + "; ".join(errs))

    print("[4/5] Baseline 30-day simulation")
    res = run_simulation(domains, schedule, settings)
    paths.ensure_dirs()
    res.daily.to_csv(paths.OUTPUTS / "simulation_daily.csv", index=False)
    res.inventory.to_csv(paths.OUTPUTS / "inventory.csv", index=False)
    res.mass_balance.to_csv(paths.OUTPUTS / "mass_balance.csv", index=False)
    for m in MINERALS:
        tot = res.lib_mass[m].sum(axis=0)
        pd.DataFrame(tot / tot.sum() * 100, index=SIZE_LABELS, columns=LIB_CLASSES).to_csv(
            paths.OUTPUTS / f"size_by_liberation_30day_{m}_pct.csv")
    runs, ranking = sensitivity_analysis(domains, schedule, settings)
    runs.to_csv(paths.OUTPUTS / "sensitivity_runs.csv", index=False)
    ranking.to_csv(paths.OUTPUTS / "sensitivity_ranking.csv", index=False)
    checks = confidence_checks(domains, settings)
    checks.to_csv(paths.OUTPUTS / "confidence_checks.csv", index=False)
    gpr = train_gpr_surrogate(domains, schedule, settings, n_samples=40)
    gpr.validation.to_csv(paths.OUTPUTS / "surrogate_validation.csv", index=False)
    level, headline, reasons = overall_confidence(checks)
    summary = {**summarize(res.daily), "largest_driver_Fe_CV": ranking.iloc[0]["lever_label"],
               "confidence_level": level, "confidence_headline": headline, "confidence_reasons": reasons,
               "warnings": res.warnings, "label": "MODEL_OUTPUT - prototype, not plant-validated"}
    (paths.OUTPUTS / "run_summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        if not isinstance(v, list):
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    print("[5/5] Provenance register")
    provenance_register(domains_df, processed).to_csv(paths.PROVENANCE_CSV, index=False)
    print(f"  {paths.PROVENANCE_CSV.relative_to(ROOT)}")
    print("Done.")


if __name__ == "__main__":
    main()
