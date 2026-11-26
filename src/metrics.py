"""Variability metrics, sensitivity analysis and the transparent model-confidence range check."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import paper_tables
from .domain_model import DOMAIN_KEYS, OreDomain
from .provenance import PUBLISHED_MEASURED, SYNTHETIC_ASSUMPTION
from .scenario import SimSettings
from .simulator import run_simulation

COMPOSITE_DEFINITION = (
    "Composite / unliberated fraction = share of the selected mineral's mass that is NOT in the "
    "'Liberated' class, i.e. Moderately liberated + Mostly encapsulated + Fully encapsulated "
    "(mass basis, not particle count)."
)
CV_DEFINITION = "CV (%) = sample standard deviation (ddof = 1) / mean x 100 over the daily feed values."


def cv_pct(values) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2 or v.mean() == 0:
        return float("nan")
    return float(v.std(ddof=1) / v.mean() * 100.0)


def summarize(daily: pd.DataFrame) -> dict:
    return {
        "Fe_mean_pct": float(daily["Fe_pct"].mean()),
        "Fe_CV_pct": cv_pct(daily["Fe_pct"]),
        "SiO2_mean_pct": float(daily["SiO2_pct"].mean()),
        "SiO2_CV_pct": cv_pct(daily["SiO2_pct"]),
        "moisture_mean_pct": float(daily["moisture_pct_wet"].mean()),
        "moisture_CV_pct": cv_pct(daily["moisture_pct_wet"]),
        "feed_dry_total_t": float(daily["feed_dry_t"].sum()),
        "feed_wet_total_t": float(daily["feed_wet_t"].sum()),
        "quartz_composite_mean_pct": float(daily["quartz_composite_frac"].mean() * 100),
        "iron_oxides_composite_mean_pct": float(daily["iron_oxides_composite_frac"].mean() * 100),
        "P80_mean_mm": float(daily["P80_mm"].mean()),
        "shortfall_total_t": float(daily["shortfall_t"].sum()),
        "min_inventory_t": float(daily["inv_total_dry_t_end"].min()),
    }


# ---------------------------------------------------------------------------------------------
# Sensitivity analysis (one-at-a-time, common random numbers)
# ---------------------------------------------------------------------------------------------
LEVERS = {
    "blend_frac_A": "Blend ratio (Domain A fraction)",
    "drawdown_tpd": "Stockpile drawdown rate",
    "rom_rate_dry_tpd": "ROM feed rate",
}
SENS_METRICS = {
    "Fe_CV_pct": "Fe CV (%)",
    "SiO2_CV_pct": "SiO2 CV (%)",
    "quartz_composite_mean_pct": "Quartz composite fraction (%)",
    "Fe_mean_pct": "Mean Fe (%)",
}


def perturb_schedule(sched: pd.DataFrame, lever: str, factor: float) -> pd.DataFrame:
    s = sched.copy()
    if lever == "blend_frac_A":
        s[lever] = (s[lever] * factor).clip(0.0, 1.0)
    else:
        base = s[lever].astype(float)
        if np.allclose(base, 0.0):  # additive fallback when the baseline lever is zero
            s[lever] = base + (factor - 1.0) * s["rom_rate_dry_tpd"].mean()
        else:
            s[lever] = base * factor
    return s


def sensitivity_analysis(domains: dict[str, OreDomain], schedule: pd.DataFrame,
                         settings: SimSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    delta = settings.sensitivity_delta_pct / 100.0
    base = summarize(run_simulation(domains, schedule, settings).daily)
    rows = [{"lever": "baseline", "lever_label": "Baseline", "factor": 1.0, **base}]
    for lever, label in LEVERS.items():
        for f in (1.0 - delta, 1.0 + delta):
            res = run_simulation(domains, perturb_schedule(schedule, lever, f), settings)
            rows.append({"lever": lever, "lever_label": label, "factor": f, **summarize(res.daily)})
    runs = pd.DataFrame(rows)

    rank_rows = []
    for lever, label in LEVERS.items():
        lo = runs[(runs.lever == lever) & (runs.factor < 1)].iloc[0]
        hi = runs[(runs.lever == lever) & (runs.factor > 1)].iloc[0]
        r = {"lever": lever, "lever_label": label}
        for m in SENS_METRICS:
            r[f"{m}_low"] = lo[m]
            r[f"{m}_high"] = hi[m]
            r[f"{m}_swing"] = abs(hi[m] - lo[m])
        rank_rows.append(r)
    ranking = pd.DataFrame(rank_rows).sort_values("Fe_CV_pct_swing", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank_by_Fe_CV", np.arange(1, len(ranking) + 1))
    return runs, ranking


# ---------------------------------------------------------------------------------------------
# Model-confidence flag (transparent range check - NOT a statistical probability)
# ---------------------------------------------------------------------------------------------
def characterised_ranges(settings: SimSettings) -> pd.DataFrame:
    t = paper_tables()
    t3, t6, sv = t["paper_table3_rom_assay"], t["paper_table6_quartz_liberation"], t["paper_sieve_9p4mm"]
    rows = []
    for col, label in [("Fe_pct", "Fe head assay (%)"), ("SiO2_pct", "SiO2 head assay (%)"),
                       ("Al2O3_pct", "Al2O3 head assay (%)"), ("P_pct", "P head assay (%)"),
                       ("MnO2_pct", "MnO2 head assay (%)"), ("LOI_pct", "LOI (%)")]:
        rows.append((col, label, t3[col].min(), t3[col].max(), PUBLISHED_MEASURED, "Paper Table 3, AGEO 1-4"))
    qlib = pd.concat([t6["quartz_liberation_OM_pct"], t6["quartz_liberation_MLA_pct"]])
    rows.append(("qtz_lib_ref", f"Quartz liberation at {settings.ref_liberation_size_mm:g} mm reference grind (%)",
                 qlib.min(), qlib.max(), PUBLISHED_MEASURED, "Paper Table 6 (OM + MLA), AGEO 1-4"))
    rows.append(("retained_9p4", "Mass retained on 9.4 mm (%)", sv["mass_retained_9p4mm_pct"].min(),
                 sv["mass_retained_9p4mm_pct"].max(), PUBLISHED_MEASURED, "Paper size-analysis paragraph"))
    rows.append(("moisture_pct", "Moisture (% wet basis)", settings.moisture_range_min_pct,
                 settings.moisture_range_max_pct, SYNTHETIC_ASSUMPTION,
                 "No moisture data supplied - assumed envelope"))
    return pd.DataFrame(rows, columns=["check", "label", "lower", "upper", "range_provenance", "range_source"])


def _status(v: float, lo: float, hi: float, tol: float) -> tuple[str, str]:
    if lo <= v <= hi:
        return "OK", "Within characterised range"
    lo2, hi2 = lo - tol * abs(lo), hi + tol * abs(hi)
    if lo2 <= v <= hi2:
        return "CAUTION", f"Outside [{lo:g}, {hi:g}] but inside the +/-{tol:.0%} tolerance band (mild extrapolation)"
    return "OUT_OF_RANGE", f"Outside [{lo:g}, {hi:g}] and beyond the +/-{tol:.0%} tolerance band (extrapolation)"


def confidence_checks(domains: dict[str, OreDomain], settings: SimSettings) -> pd.DataFrame:
    ranges = characterised_ranges(settings)
    tol = settings.confidence_tolerance_pct / 100.0
    rows = []
    for k in DOMAIN_KEYS:
        d = domains[k]
        for _, r in ranges.iterrows():
            c = r["check"]
            if c == "qtz_lib_ref":
                v = d.liberated_pct_at("quartz", settings.ref_liberation_size_mm)
            elif c == "retained_9p4":
                v = d.retained_pct_at(9.4)
            else:
                v = d.p[c]
            st, reason = _status(float(v), float(r["lower"]), float(r["upper"]), tol)
            rows.append({"domain": d.name, "check": r["label"], "value": round(float(v), 3),
                         "lower": r["lower"], "upper": r["upper"], "status": st, "reason": reason,
                         "range_provenance": r["range_provenance"], "range_source": r["range_source"]})
        # internal consistency: Fe implied by mineralogy vs Fe assay
        diff = abs(d.implied_fe_pct() - d.p["Fe_pct"])
        st = "OK" if diff <= 2.5 else ("CAUTION" if diff <= 5 else "OUT_OF_RANGE")
        rows.append({"domain": d.name, "check": "Fe implied by mineralogy vs Fe assay (abs diff, %)",
                     "value": round(diff, 3), "lower": 0.0, "upper": 2.5, "status": st,
                     "reason": f"Mineralogy implies Fe = {d.implied_fe_pct():.1f} %, assay = {d.p['Fe_pct']:.1f} %",
                     "range_provenance": SYNTHETIC_ASSUMPTION, "range_source": "Stoichiometric consistency rule"})
        diff = abs(d.p["quartz_pct"] - d.p["SiO2_pct"])
        st = "OK" if diff <= 3 else ("CAUTION" if diff <= 6 else "OUT_OF_RANGE")
        rows.append({"domain": d.name, "check": "Quartz (mineralogy) vs SiO2 assay (abs diff, %)",
                     "value": round(diff, 3), "lower": 0.0, "upper": 3.0, "status": st,
                     "reason": f"Quartz = {d.p['quartz_pct']:.1f} %, SiO2 = {d.p['SiO2_pct']:.1f} %",
                     "range_provenance": SYNTHETIC_ASSUMPTION, "range_source": "Stoichiometric consistency rule"})
    return pd.DataFrame(rows)


def overall_confidence(checks: pd.DataFrame) -> tuple[str, str, list[str]]:
    """Return (level, headline, reasons). Levels: OK / CAUTION / OUT_OF_RANGE."""
    bad = checks[checks["status"] != "OK"]
    reasons = [f"{r.domain}: {r.check} = {r.value:g} - {r.reason}" for r in bad.itertuples()]
    if (checks["status"] == "OUT_OF_RANGE").any():
        return "OUT_OF_RANGE", "LOW CONFIDENCE - input outside the characterised range", reasons
    if (checks["status"] == "CAUTION").any():
        return "CAUTION", "CAUTION - mild extrapolation beyond the characterised range", reasons
    return "OK", "Inputs within the characterised range", reasons
