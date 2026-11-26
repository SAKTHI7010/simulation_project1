"""Project 1 - Ore-Domain Blending & Feed-Variability Twin (Streamlit dashboard).

Simple four-section prototype frontend displaying outputs from the modular Python simulator.
"""
from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import paths  # noqa: E402
from src.data_loader import (  # noqa: E402
    PAPER_CITATION,
    load_processed,
    qemscan_minerals_with_liberation,
    qemscan_size_by_liberation,
)
from src.domain_model import (  # noqa: E402
    DOMAIN_KEYS,
    DOMAIN_NAMES,
    LIB_CLASSES,
    LIB_SHORT,
    MINERALS,
    SIZE_LABELS,
    SIZE_REP_MM,
    default_domain_df,
    domains_from_df,
    update_provenance,
    validate_domain,
)
from src.metrics import (  # noqa: E402
    COMPOSITE_DEFINITION,
    CV_DEFINITION,
    confidence_checks,
    overall_confidence,
    sensitivity_analysis,
    summarize,
)
from src.provenance import (  # noqa: E402
    ALL_LABELS,
    COLORS,
    DESCRIPTIONS,
    MODEL_OUTPUT,
    PUBLISHED_MEASURED,
    QEMSCAN_REFERENCE,
    SYNTHETIC_ASSUMPTION,
    USER_SUPPLIED,
)
from src.scenario import (  # noqa: E402
    SCHEDULE_COLS,
    SCHEDULE_UNITS,
    SimSettings,
    default_schedule,
    load_schedule,
    load_settings,
    validate_schedule,
    write_synthetic_inputs,
)
from src.simulator import run_simulation  # noqa: E402
from src.stockpile import STOCKPILE_MODES  # noqa: E402
from src.surrogate import TARGET_LABELS, TRAINING_BOUNDS, train_gpr_surrogate  # noqa: E402

st.set_page_config(
    page_title="Project 1: Ore-Domain Blending & Feed-Variability Twin",
    layout="wide",
    initial_sidebar_state="expanded",
)

SECTIONS = [
    "1. Overview",
    "2. Data & Ore Domains",
    "3. Blend & Stockpile",
    "4. Simulation Results",
]
LIB_COLORS = {
    "Liberated": "#2ca02c",
    "Moderately liberated": "#1f77b4",
    "Mostly encapsulated": "#ff7f0e",
    "Fully encapsulated": "#d62728",
}


def provenance_badge(label: str, extra: str = "") -> None:
    color = COLORS.get(label, "#444444")
    suffix = f" — {extra}" if extra else ""
    st.markdown(
        f'<span style="background-color:{color};color:#ffffff;padding:2px 8px;'
        f'border-radius:4px;font-size:0.78rem;font-weight:600;">{label}</span>'
        f'<span style="font-size:0.85rem;color:#555;">{suffix}</span>',
        unsafe_allow_html=True,
    )


def init_state() -> None:
    if "processed" not in st.session_state:
        st.session_state.processed = load_processed()
    if "domains_df" not in st.session_state:
        if paths.DOMAINS_CSV.exists():
            st.session_state.domains_df = pd.read_csv(paths.DOMAINS_CSV)
        else:
            st.session_state.domains_df = default_domain_df()
    if "schedule_df" not in st.session_state:
        st.session_state.schedule_df = load_schedule()
    if "settings" not in st.session_state:
        st.session_state.settings = load_settings()


def save_outputs(res, runs_df, ranking_df, checks_df, summary, settings: SimSettings) -> None:
    try:
        paths.ensure_dirs()
        res.daily.to_csv(paths.OUTPUTS / "simulation_daily.csv", index=False)
        res.inventory.to_csv(paths.OUTPUTS / "inventory.csv", index=False)
        res.mass_balance.to_csv(paths.OUTPUTS / "mass_balance.csv", index=False)
        for m in MINERALS:
            tot = res.lib_mass[m].sum(axis=0)
            denom = tot.sum() if tot.sum() > 0 else 1.0
            pd.DataFrame(tot / denom * 100.0, index=SIZE_LABELS, columns=LIB_CLASSES).to_csv(
                paths.OUTPUTS / f"size_by_liberation_30day_{m}_pct.csv"
            )
        runs_df.to_csv(paths.OUTPUTS / "sensitivity_runs.csv", index=False)
        ranking_df.to_csv(paths.OUTPUTS / "sensitivity_ranking.csv", index=False)
        checks_df.to_csv(paths.OUTPUTS / "confidence_checks.csv", index=False)
        (paths.OUTPUTS / "run_summary.json").write_text(json.dumps(summary, indent=2))
        st.session_state.domains_df.to_csv(paths.DOMAINS_CSV, index=False)
        st.session_state.schedule_df.to_csv(paths.SCHEDULE_CSV, index=False)
        paths.SETTINGS_JSON.write_text(
            json.dumps(
                {
                    **settings.to_dict(),
                    "_label": "Active dashboard scenario (editable synthetic/user-supplied inputs)",
                },
                indent=2,
            )
        )
    except OSError:
        pass


@st.cache_data(show_spinner="Training Gaussian-Process surrogate across 40 operating points...")
def _get_cached_gpr(domains_json: str, schedule_json: str, stockpile_mode: str, seed: int):
    dom_df = pd.read_json(StringIO(domains_json), orient="split")
    sched_df = pd.read_json(StringIO(schedule_json), orient="split")
    doms = domains_from_df(dom_df)
    sett = SimSettings(seed=int(seed), stockpile_mode=str(stockpile_mode))
    return train_gpr_surrogate(doms, sched_df, sett, n_samples=40)


def compute_all():
    domains = domains_from_df(st.session_state.domains_df)
    dom_errs = [e for k in DOMAIN_KEYS for e in validate_domain(domains[k])]
    sched_clean, sched_errs = validate_schedule(st.session_state.schedule_df)
    all_errs = dom_errs + sched_errs
    if all_errs:
        return None, all_errs
    settings: SimSettings = st.session_state.settings
    res = run_simulation(domains, sched_clean, settings)
    runs_df, ranking_df = sensitivity_analysis(domains, sched_clean, settings)
    checks_df = confidence_checks(domains, settings)
    level, headline, reasons = overall_confidence(checks_df)
    summary = {
        **summarize(res.daily),
        "largest_driver_Fe_CV": str(ranking_df.iloc[0]["lever_label"]),
        "confidence_level": level,
        "confidence_headline": headline,
        "confidence_reasons": reasons,
        "warnings": res.warnings,
        "label": "MODEL_OUTPUT - prototype, not plant-validated",
    }
    return {
        "domains": domains,
        "schedule": sched_clean,
        "res": res,
        "runs": runs_df,
        "ranking": ranking_df,
        "checks": checks_df,
        "level": level,
        "headline": headline,
        "reasons": reasons,
        "summary": summary,
    }, []


def render_confidence_banner(level: str, headline: str, reasons: list[str]) -> None:
    note = (
        "Transparent range check comparing domain inputs against the AGEO 1-4 paper envelope "
        "and assumed moisture bounds (NOT a statistical probability)."
    )
    if level == "OK":
        st.success(f"**Model Confidence: {headline}** — {note}")
    elif level == "CAUTION":
        details = "\n".join(f"- {r}" for r in reasons)
        st.warning(f"**Model Confidence: {headline}** — {note}\n\n{details}")
    else:
        details = "\n".join(f"- {r}" for r in reasons)
        st.error(f"**Model Confidence: {headline}** — {note}\n\n{details}")


# ---------------------------------------------------------------------------------------------
# Section 1: Overview
# ---------------------------------------------------------------------------------------------
def render_overview(bundle: dict | None, errs: list[str]) -> None:
    st.title("Project 1 — Ore-Domain Blending & Feed-Variability Twin")
    st.info(
        "**Scope & Limits:** This prototype simulator predicts **plant-feed characteristics** "
        "(tonnage, dry-basis head assays, wet/dry moisture, particle-size distribution, and liberation) "
        "over a 30-day schedule as ore blend, stockpile drawdown, and ROM feed rate vary. "
        "It does **NOT** simulate downstream grinding/flotation or claim validated concentrate recovery."
    )

    if errs or bundle is None:
        st.error("Fix validation errors before running the simulation:\n- " + "\n- ".join(errs))
        return

    s = bundle["summary"]
    provenance_badge(MODEL_OUTPUT, "Headline 30-day KPIs (prototype, not plant-validated)")
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Feed Fe (% dry)", f"{s['Fe_mean_pct']:.2f} %", f"CV: {s['Fe_CV_pct']:.2f} %")
    c2.metric("Mean Feed SiO2 (% dry)", f"{s['SiO2_mean_pct']:.2f} %", f"CV: {s['SiO2_CV_pct']:.2f} %")
    c3.metric("Mean Moisture (% wet)", f"{s['moisture_mean_pct']:.2f} %", f"CV: {s['moisture_CV_pct']:.2f} %")
    c4.metric("Total Dry Feed (t)", f"{s['feed_dry_total_t']:,.0f} t", f"Wet: {s['feed_wet_total_t']:,.0f} t")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Quartz Composite (%)", f"{s['quartz_composite_mean_pct']:.1f} %", "Non-liberated mass")
    c6.metric("Mean Feed P80 (mm)", f"{s['P80_mean_mm']:.2f} mm")
    c7.metric("Min Stockpile Inv. (dry t)", f"{s['min_inventory_t']:,.0f} t", f"Shortfall: {s['shortfall_total_t']:,.0f} t")
    c8.metric("Top Driver (Fe CV)", s["largest_driver_Fe_CV"])

    st.divider()
    render_confidence_banner(bundle["level"], bundle["headline"], bundle["reasons"])

    if bundle["res"].warnings:
        st.warning("**Stockpile Warnings:**\n- " + "\n- ".join(bundle["res"].warnings))

    st.subheader("Supplied Source Files & Automated Verification")
    proc = st.session_state.processed
    ver = proc.get("paper_verification", pd.DataFrame())
    n_found = int(ver["found_in_pdf_text"].sum()) if not ver.empty else 0
    n_tot = len(ver)

    src_df = pd.DataFrame([
        {
            "Source File": paths.PAPER_PDF_NAME,
            "Role in Project 1": "Iron-ore MLA & optical microscopy research paper (AGEO 1-4, Tables 3-6 & 9.4 mm sieve)",
            "Provenance": PUBLISHED_MEASURED,
            "Status": f"Extracted & verified ({n_found}/{n_tot} values matched PDF text)" if n_tot else "Extracted",
        },
        {
            "Source File": paths.QEMSCAN_XLSX_NAME,
            "Role in Project 1": "5-sheet coal-particulate QEMSCAN workbook (PSD, composition, liberation, association layout)",
            "Provenance": QEMSCAN_REFERENCE,
            "Status": "Parsed 5 sheets (structure reference only — never used as iron-ore values)",
        },
        {
            "Source File": "data/synthetic/domains.csv & schedule_30day.csv",
            "Role in Project 1": "Two synthetic banded-BHQ domains (A & B) + 30-day illustrative schedule",
            "Provenance": SYNTHETIC_ASSUMPTION,
            "Status": "Editable starting scenario — replace with site lab & stockpile data",
        },
    ])
    st.dataframe(src_df, use_container_width=True, hide_index=True)

    with st.expander("Full Provenance Register (data/provenance_register.csv)"):
        if paths.PROVENANCE_CSV.exists():
            prov_df = pd.read_csv(paths.PROVENANCE_CSV)
            selected = st.multiselect("Filter by provenance", ALL_LABELS, default=ALL_LABELS)
            st.dataframe(prov_df[prov_df["provenance"].isin(selected)], use_container_width=True, hide_index=True)
        else:
            st.info("Run `scripts/build_data.py` or click 'Run 30-Day Simulation' to generate the register.")


# ---------------------------------------------------------------------------------------------
# Section 2: Data & Ore Domains
# ---------------------------------------------------------------------------------------------
def render_data_and_domains() -> None:
    st.title("Data & Ore Domains")
    proc = st.session_state.processed
    tab_paper, tab_qem, tab_bhq = st.tabs([
        "Published Iron-Ore Paper (AGEO 1-4)",
        "QEMSCAN Workbook (Structure Reference)",
        "Synthetic BHQ Domains A & B (Editable)",
    ])

    with tab_paper:
        provenance_badge(PUBLISHED_MEASURED, PAPER_CITATION)
        st.warning(
            "**Important:** AGEO 1-4 are four Alegria mine samples from the paper used for calibration/reference "
            "envelopes only. They are **never** renamed to Domain A or Domain B."
        )
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Table 3 — ROM Chemical Assay (% dry, journal p.50)")
            st.dataframe(proc["paper_table3_rom_assay"].iloc[:, :7], use_container_width=True, hide_index=True)
            st.subheader("Table 4 — Optical Microscopy Mineralogy (%, journal p.50)")
            st.dataframe(proc["paper_table4_optical_mineralogy"].iloc[:, :5], use_container_width=True, hide_index=True)
        with col2:
            st.subheader("Table 5 — MLA Mineralogy (%, journal p.51)")
            st.caption("Kept separate from Table 4 because optical microscopy and MLA use different measurement bases.")
            st.dataframe(proc["paper_table5_mla_mineralogy"].iloc[:, :3], use_container_width=True, hide_index=True)
            st.subheader("Table 6 — Quartz Liberation (% OM & MLA, journal p.52)")
            st.dataframe(proc["paper_table6_quartz_liberation"].iloc[:, :4], use_container_width=True, hide_index=True)
            st.subheader("Section 3.1 — Mass Retained on 9.4 mm Screen (%, journal p.49)")
            st.caption("Single sieve indicator only — NOT a complete particle-size distribution.")
            st.dataframe(proc["paper_sieve_9p4mm"].iloc[:, :2], use_container_width=True, hide_index=True)

        with st.expander("PDF Automated Cross-Check Table (64/64 values)"):
            st.dataframe(proc["paper_verification"], use_container_width=True, hide_index=True)

    with tab_qem:
        provenance_badge(QEMSCAN_REFERENCE, "Coal-particulate workbook — structure & workflow reference only")
        st.warning(
            "**Coal Reference Only:** This 5-sheet workbook contains coal, clays, pyrite, quartz, and sulfates "
            "from coal samples. Its values are **never** used as iron-ore or BHQ domain measurements."
        )
        comp = proc["qemscan_composition_by_size"]
        lib = proc["qemscan_liberation"]
        psd = proc["qemscan_psd"]
        assoc = proc["qemscan_liberation_association"]

        samples = sorted(psd["sample"].unique())
        minerals = qemscan_minerals_with_liberation(comp, lib)
        qc1, qc2 = st.columns(2)
        sel_sample = qc1.selectbox("QEMSCAN sample", samples, index=0)
        sel_min = qc2.selectbox("QEMSCAN mineral", minerals, index=minerals.index("Quartz") if "Quartz" in minerals else 0)

        mat = qemscan_size_by_liberation(comp, lib, sel_sample, sel_min)
        st.subheader(f"Reproduced Size-by-Liberation Matrix — {sel_sample} / {sel_min} (% of mineral mass)")
        st.caption(
            "Generated by combining 'Composition by size' mineral mass with the 'Liberation' split "
            "(assuming uniform liberation split across size classes where size-resolved liberation is absent). Sums to 100 %."
        )
        mcol1, mcol2 = st.columns([1.1, 1.3])
        with mcol1:
            disp_mat = mat.copy()
            disp_mat["Row Sum (%)"] = disp_mat.sum(axis=1)
            st.dataframe(disp_mat.round(2), use_container_width=True)
        with mcol2:
            fig_q = px.imshow(
                mat.round(2),
                text_auto=".2f",
                color_continuous_scale="Blues",
                labels={"x": "Liberation Class", "y": "ECD Size Bin", "color": "% Mineral Mass"},
                title=f"QEMSCAN Size x Liberation ({sel_sample} — {sel_min})",
            )
            fig_q.update_layout(height=340, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_q, use_container_width=True)

        with st.expander("Preview Extracted QEMSCAN Tables (PSD, Composition, Liberation, Association)"):
            t1, t2, t3, t4 = st.tabs(["ECD-based PSD", "Composition by size", "Liberation", "Liberation & association"])
            t1.dataframe(psd, use_container_width=True, hide_index=True)
            t2.dataframe(comp[comp["sample"] == sel_sample], use_container_width=True, hide_index=True)
            t3.dataframe(lib[lib["sample"] == sel_sample], use_container_width=True, hide_index=True)
            t4.dataframe(assoc[assoc["sample"] == sel_sample], use_container_width=True, hide_index=True)

    with tab_bhq:
        provenance_badge(SYNTHETIC_ASSUMPTION, "Editable BHQ Domain A (Hematite-rich) & Domain B (Quartz-rich)")
        st.caption(
            "Defaults sit within the AGEO 1-4 reference envelope for illustration. Any parameter you edit "
            "automatically switches its provenance label to `USER_SUPPLIED`."
        )
        b1, b2, _ = st.columns([1.4, 1.4, 2.5])
        if b1.button("Test Out-of-Range Domain (Fe=26% in B)"):
            df_test = st.session_state.domains_df.copy()
            df_test.loc[df_test["parameter"] == "Fe_pct", "Domain B"] = 26.0
            df_test = update_provenance(df_test)
            st.session_state.domains_df = df_test
            st.rerun()
        if b2.button("Restore Default BHQ Domains"):
            st.session_state.domains_df = default_domain_df()
            st.rerun()

        edited_dom = st.data_editor(
            st.session_state.domains_df,
            disabled=["parameter", "unit", "provenance", "description"],
            use_container_width=True,
            hide_index=True,
            height=520,
            key="domain_editor",
        )
        updated_dom = update_provenance(edited_dom)
        if not updated_dom.equals(st.session_state.domains_df):
            st.session_state.domains_df = updated_dom
            st.rerun()

        doms = domains_from_df(st.session_state.domains_df)
        errs = [e for k in DOMAIN_KEYS for e in validate_domain(doms[k])]
        if errs:
            st.error("Validation issues:\n- " + "\n- ".join(errs))
        else:
            sc1, sc2 = st.columns(2)
            for col, k in zip((sc1, sc2), DOMAIN_KEYS):
                d = doms[k]
                col.caption(
                    f"**{d.name}** — Mineralogy sum: `{d.mineralogy_sum():.1f} %` | "
                    f"Stoichiometric implied Fe: `{d.implied_fe_pct():.2f} %` vs Assay Fe: `{d.p['Fe_pct']:.2f} %` | "
                    f"9.4 mm retained: `{d.retained_pct_at(9.4):.1f} %`"
                )

            st.subheader("Domain Breakage (PSD) & Size-Dependent Liberation Curves")
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                psd_df = pd.DataFrame({
                    "Size Class (mm)": SIZE_LABELS * 2,
                    "Mass (%)": np.concatenate([doms["A"].psd() * 100, doms["B"].psd() * 100]),
                    "Domain": [DOMAIN_NAMES["A"]] * len(SIZE_LABELS) + [DOMAIN_NAMES["B"]] * len(SIZE_LABELS),
                })
                fig_psd = px.bar(
                    psd_df, x="Size Class (mm)", y="Mass (%)", color="Domain", barmode="group",
                    title="Product PSD from Population-Balance Breakage (S_i, B_ij)",
                )
                fig_psd.update_layout(height=360, legend=dict(orientation="h", y=-0.25))
                st.plotly_chart(fig_psd, use_container_width=True)

            with pcol2:
                lib_min = st.selectbox("Mineral for liberation-vs-size curve", list(MINERALS.keys()),
                                       format_func=lambda m: MINERALS[m], key="dom_lib_min")
                rows = []
                for k in DOMAIN_KEYS:
                    mat = doms[k].liberation(lib_min) * 100.0
                    for i, s_lbl in enumerate(SIZE_LABELS):
                        rows.append({
                            "Domain": DOMAIN_NAMES[k],
                            "Size Class (mm)": s_lbl,
                            "Rep Size (mm)": SIZE_REP_MM[i],
                            "Liberated (%)": mat[i, 0],
                            "Lib + Mod. Lib (%)": mat[i, 0] + mat[i, 1],
                        })
                ldf = pd.DataFrame(rows)
                fig_lib = px.line(
                    ldf, x="Rep Size (mm)", y="Liberated (%)", color="Domain", markers=True, log_x=True,
                    title=f"{MINERALS[lib_min]} — Fully Liberated % vs Particle Size",
                )
                fig_lib.update_layout(height=360, legend=dict(orientation="h", y=-0.25))
                st.plotly_chart(fig_lib, use_container_width=True)

            with st.expander("Population-Balance Breakage Functions (Selection S_i & Breakage Matrix B_ij)"):
                bcol1, bcol2 = st.columns(2)
                with bcol1:
                    sel_df = pd.DataFrame({
                        "Size Class (mm)": SIZE_LABELS * 2,
                        "Selection Rate S_i (1/min)": np.concatenate([
                            doms["A"].selection_function(),
                            doms["B"].selection_function(),
                        ]),
                        "Domain": [DOMAIN_NAMES["A"]] * len(SIZE_LABELS) + [DOMAIN_NAMES["B"]] * len(SIZE_LABELS),
                    })
                    fig_sel = px.bar(
                        sel_df, x="Size Class (mm)", y="Selection Rate S_i (1/min)",
                        color="Domain", barmode="group",
                        title="Specific Selection Function S_i vs Size Class",
                    )
                    fig_sel.update_layout(height=340, legend=dict(orientation="h", y=-0.28))
                    st.plotly_chart(fig_sel, use_container_width=True)
                with bcol2:
                    b_dom = st.selectbox("Inspect Breakage Matrix B_ij for:", DOMAIN_KEYS,
                                         format_func=lambda k: DOMAIN_NAMES[k], key="b_mat_dom")
                    b_mat = pd.DataFrame(doms[b_dom].breakage_matrix(), index=SIZE_LABELS, columns=SIZE_LABELS)
                    fig_bij = px.imshow(
                        b_mat.round(3), text_auto=".2f", color_continuous_scale="Purples",
                        labels={"x": "Parent Size Class j (mm)", "y": "Daughter Size Class i (mm)", "color": "Fraction"},
                        title=f"Breakage Density Matrix B_ij — {DOMAIN_NAMES[b_dom]}",
                    )
                    fig_bij.update_layout(height=340)
                    st.plotly_chart(fig_bij, use_container_width=True)


# ---------------------------------------------------------------------------------------------
# Section 3: Blend & Stockpile
# ---------------------------------------------------------------------------------------------
def render_blend_and_stockpile() -> None:
    st.title("Blend & Stockpile Schedule")
    provenance_badge(SYNTHETIC_ASSUMPTION, "Two-domain stockpile (Well-Mixed or Plug-Flow FIFO) & 30-day ROM schedule")

    settings: SimSettings = st.session_state.settings
    mode_labels = {
        "well_mixed": "Well-Mixed (proportional reclaim, exponential buffering)",
        "plug_flow": "Plug-Flow FIFO (oldest daily parcel reclaimed first, delayed step lag)",
    }
    idx_m = STOCKPILE_MODES.index(settings.stockpile_mode) if settings.stockpile_mode in STOCKPILE_MODES else 0
    settings.stockpile_mode = st.radio(
        "Stockpile Model", list(STOCKPILE_MODES), index=idx_m,
        format_func=lambda m: mode_labels[m], horizontal=True,
    )
    st.caption(
        "Both modes track Domain A and Domain B component masses separately, prevent negative inventory, "
        "and cap reclaim at available inventory."
    )
    c1, c2, c3, c4 = st.columns(4)
    init_a = c1.number_input("Initial Inventory Domain A (dry t)", min_value=0.0, step=1000.0,
                             value=float(settings.initial_inventory_A_t))
    init_b = c2.number_input("Initial Inventory Domain B (dry t)", min_value=0.0, step=1000.0,
                             value=float(settings.initial_inventory_B_t))
    m_min = c3.number_input("Moisture Range Min (% wet)", min_value=0.0, max_value=20.0, step=0.5,
                            value=float(settings.moisture_range_min_pct))
    m_max = c4.number_input("Moisture Range Max (% wet)", min_value=0.5, max_value=35.0, step=0.5,
                            value=float(settings.moisture_range_max_pct))
    settings.initial_inventory_A_t = init_a
    settings.initial_inventory_B_t = init_b
    settings.moisture_range_min_pct = m_min
    settings.moisture_range_max_pct = max(m_max, m_min + 0.1)

    st.subheader("30-Day ROM & Drawdown Schedule")
    p1, p2, p3, up_col = st.columns([1.2, 1.0, 1.0, 1.6])
    if p1.button("Default 4-Campaign (ILLUSTRATIVE)"):
        st.session_state.schedule_df = default_schedule()
        st.rerun()
    if p2.button("Constant 60/40 Blend"):
        s = default_schedule()
        s["blend_frac_A"] = 0.60
        s["drawdown_tpd"] = 0.0
        s["rom_rate_dry_tpd"] = 20000.0
        st.session_state.schedule_df = s
        st.rerun()
    if p3.button("High Blend Swing (20/80 <-> 85/15)"):
        s = default_schedule()
        s["blend_frac_A"] = np.where(s["day"] % 10 <= 5, 0.85, 0.20)
        st.session_state.schedule_df = s
        st.rerun()
    up = up_col.file_uploader("Upload schedule CSV", type=["csv"], label_visibility="collapsed")
    if up is not None:
        try:
            df_up = pd.read_csv(up)
            clean_up, errs = validate_schedule(df_up)
            if errs:
                st.error("; ".join(errs))
            else:
                st.session_state.schedule_df = clean_up
                st.success("Uploaded schedule loaded.")
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")

    with st.expander("Column units & definitions"):
        st.json(SCHEDULE_UNITS)

    edited_sched = st.data_editor(
        st.session_state.schedule_df[SCHEDULE_COLS],
        column_config={
            "day": st.column_config.NumberColumn("Day", min_value=1, max_value=365, step=1, format="%d"),
            "blend_frac_A": st.column_config.NumberColumn("Blend Frac A (0-1)", min_value=0.0, max_value=1.0, step=0.05, format="%.2f"),
            "rom_rate_dry_tpd": st.column_config.NumberColumn("ROM Rate (dry t/d)", min_value=0.0, step=500.0, format="%.0f"),
            "drawdown_tpd": st.column_config.NumberColumn("Stockpile Drawdown (dry t/d)", step=250.0, format="%.0f"),
        },
        use_container_width=True,
        hide_index=True,
        height=380,
        key="sched_editor",
    )
    if not edited_sched.equals(st.session_state.schedule_df[SCHEDULE_COLS]):
        st.session_state.schedule_df = edited_sched.copy()

    sched_clean, errs = validate_schedule(st.session_state.schedule_df)
    if errs:
        st.error("; ".join(errs))
        return

    rom_a = sched_clean["rom_rate_dry_tpd"] * sched_clean["blend_frac_A"]
    rom_b = sched_clean["rom_rate_dry_tpd"] * (1.0 - sched_clean["blend_frac_A"])
    target_reclaim = (sched_clean["rom_rate_dry_tpd"] + sched_clean["drawdown_tpd"]).clip(lower=0.0)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=sched_clean["day"], y=rom_a, name="ROM Domain A Inflow (dry t/d)", marker_color="#1f77b4"))
    fig.add_trace(go.Bar(x=sched_clean["day"], y=rom_b, name="ROM Domain B Inflow (dry t/d)", marker_color="#ff7f0e"))
    fig.add_trace(go.Scatter(x=sched_clean["day"], y=target_reclaim, name="Target Reclaim to Plant (dry t/d)",
                             mode="lines+markers", line=dict(color="#111111", width=2.5)))
    fig.update_layout(
        barmode="stack",
        title="Planned 30-Day ROM Inflow by Domain vs Target Reclaim",
        xaxis_title="Day",
        yaxis_title="Dry Tonnage (t/d)",
        height=380,
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------------------------
# Section 4: Simulation Results
# ---------------------------------------------------------------------------------------------
def render_results(bundle: dict | None, errs: list[str]) -> None:
    st.title("Simulation Results (30-Day Plant Feed)")
    if errs or bundle is None:
        st.error("Fix validation errors first:\n- " + "\n- ".join(errs))
        return

    provenance_badge(MODEL_OUTPUT, "Prototype simulator outputs — NOT plant-validated")
    res = bundle["res"]
    daily = res.daily
    inv = res.inventory
    ranking = bundle["ranking"]
    checks = bundle["checks"]
    proc = st.session_state.processed
    t3 = proc["paper_table3_rom_assay"]

    with st.expander("Metric Definitions (CV & Composite/Unliberated Fraction)"):
        st.markdown(f"- **{CV_DEFINITION}**\n- **{COMPOSITE_DEFINITION}**")

    render_confidence_banner(bundle["level"], bundle["headline"], bundle["reasons"])
    if res.warnings:
        st.warning("\n".join(res.warnings))

    # --- Chart 1: Fe, SiO2, Moisture Time Series
    st.subheader("1. Daily Feed Head Assay & Moisture")
    s = bundle["summary"]
    fig_ts = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=(
            f"Feed Fe (% dry) — Mean: {s['Fe_mean_pct']:.2f} %, CV: {s['Fe_CV_pct']:.2f} %",
            f"Feed SiO2 (% dry) — Mean: {s['SiO2_mean_pct']:.2f} %, CV: {s['SiO2_CV_pct']:.2f} %",
            f"Feed Moisture (% wet basis) — Mean: {s['moisture_mean_pct']:.2f} %, CV: {s['moisture_CV_pct']:.2f} %",
        ),
    )
    fig_ts.add_trace(go.Scatter(x=daily["day"], y=daily["Fe_pct"], name="Feed Fe %",
                                mode="lines+markers", line=dict(color="#1f77b4", width=2.5)), row=1, col=1)
    fig_ts.add_hrect(y0=float(t3["Fe_pct"].min()), y1=float(t3["Fe_pct"].max()),
                     fillcolor="rgba(31,119,180,0.08)", line_width=0, row=1, col=1,
                     annotation_text="AGEO 1-4 range", annotation_position="top left")

    fig_ts.add_trace(go.Scatter(x=daily["day"], y=daily["SiO2_pct"], name="Feed SiO2 %",
                                mode="lines+markers", line=dict(color="#ff7f0e", width=2.5)), row=2, col=1)
    fig_ts.add_hrect(y0=float(t3["SiO2_pct"].min()), y1=float(t3["SiO2_pct"].max()),
                     fillcolor="rgba(255,127,14,0.08)", line_width=0, row=2, col=1,
                     annotation_text="AGEO 1-4 range", annotation_position="top left")

    fig_ts.add_trace(go.Scatter(x=daily["day"], y=daily["moisture_pct_wet"], name="Moisture % (wet)",
                                mode="lines+markers", line=dict(color="#2ca02c", width=2.5)), row=3, col=1)
    fig_ts.update_xaxes(title_text="Simulation Day", row=3, col=1)
    fig_ts.update_layout(height=620, showlegend=False, margin=dict(t=40, b=30))
    st.plotly_chart(fig_ts, use_container_width=True)

    # --- Chart 2: Stockpile Inventory & Blend Lag
    st.subheader("2. Stockpile Inventory & Domain Proportion Trends")
    ic1, ic2 = st.columns(2)
    with ic1:
        fig_inv = go.Figure()
        fig_inv.add_trace(go.Scatter(x=inv["day"], y=inv["inv_A_dry_t"], name="Domain A (dry t)",
                                     stackgroup="inv", line=dict(color="#1f77b4")))
        fig_inv.add_trace(go.Scatter(x=inv["day"], y=inv["inv_B_dry_t"], name="Domain B (dry t)",
                                     stackgroup="inv", line=dict(color="#ff7f0e")))
        fig_inv.add_trace(go.Scatter(x=inv["day"], y=inv["inv_total_dry_t"], name="Total Inventory (dry t)",
                                     mode="lines", line=dict(color="#111111", dash="dash")))
        fig_inv.update_layout(title="End-of-Day Stockpile Inventory (dry t)", xaxis_title="Day",
                              yaxis_title="Dry Tonnes (t)", height=360, legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig_inv, use_container_width=True)
    with ic2:
        fig_prop = go.Figure()
        fig_prop.add_trace(go.Scatter(x=daily["day"], y=daily["blend_frac_A_rom"] * 100,
                                      name="ROM Inflow Domain A (%)", mode="lines",
                                      line=dict(color="#ff7f0e", dash="dot", width=2)))
        fig_prop.add_trace(go.Scatter(x=daily["day"], y=daily["feed_frac_A"] * 100,
                                      name="Reclaimed Plant Feed Domain A (%)", mode="lines+markers",
                                      line=dict(color="#1f77b4", width=2.5)))
        mode_title = "Plug-Flow FIFO" if st.session_state.settings.stockpile_mode == "plug_flow" else "Well-Mixed"
        fig_prop.update_layout(title=f"{mode_title} Stockpile Buffering: ROM vs Plant Feed Blend",
                               xaxis_title="Day", yaxis_title="Domain A Share (% dry)",
                               height=360, legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig_prop, use_container_width=True)

    # --- Chart 3: Particle-Size Distribution
    st.subheader("3. Particle-Size Distribution of Plant Feed")
    day_opt = st.selectbox("Inspect PSD & Liberation Matrix for:", ["All 30 days (cumulative)"] + [f"Day {int(d)}" for d in daily["day"]])
    if day_opt == "All 30 days (cumulative)":
        sm_vec = res.size_mass.sum(axis=0)
        idx = None
    else:
        idx = int(day_opt.split()[1]) - 1
        sm_vec = res.size_mass[idx]
    sm_pct = sm_vec / sm_vec.sum() * 100.0 if sm_vec.sum() > 0 else np.zeros_like(sm_vec)
    cum_pass = np.cumsum(sm_pct)

    pc1, pc2 = st.columns(2)
    with pc1:
        fig_p = make_subplots(specs=[[{"secondary_y": True}]])
        fig_p.add_trace(go.Bar(x=SIZE_LABELS, y=sm_pct, name="Mass in Size Class (%)", marker_color="#1f77b4"),
                        secondary_y=False)
        fig_p.add_trace(go.Scatter(x=SIZE_LABELS, y=cum_pass, name="Cumulative Passing (%)",
                                   mode="lines+markers", line=dict(color="#d62728", width=2.5)), secondary_y=True)
        fig_p.update_layout(title=f"Plant Feed PSD ({day_opt})", xaxis_title="Size Class (mm)", height=360,
                            legend=dict(orientation="h", y=-0.25))
        fig_p.update_yaxes(title_text="Mass in Bin (%)", secondary_y=False)
        fig_p.update_yaxes(title_text="Cumulative Passing (%)", range=[0, 105], secondary_y=True)
        st.plotly_chart(fig_p, use_container_width=True)
    with pc2:
        fig_p80 = make_subplots(specs=[[{"secondary_y": True}]])
        fig_p80.add_trace(go.Scatter(x=daily["day"], y=daily["P80_mm"], name="Feed P80 (mm)",
                                     mode="lines+markers", line=dict(color="#1f77b4")), secondary_y=False)
        fig_p80.add_trace(go.Scatter(x=daily["day"], y=daily["retained_9p4mm_pct"], name="Retained +9.4 mm (%)",
                                     mode="lines", line=dict(color="#ff7f0e", dash="dash")), secondary_y=True)
        fig_p80.update_layout(title="Daily Feed P80 & +9.4 mm Indicator", xaxis_title="Day", height=360,
                              legend=dict(orientation="h", y=-0.25))
        fig_p80.update_yaxes(title_text="P80 (mm)", secondary_y=False)
        fig_p80.update_yaxes(title_text="+9.4 mm Retained (%)", secondary_y=True)
        st.plotly_chart(fig_p80, use_container_width=True)

    # --- Chart 4: Liberation Distribution & Size-by-Liberation Matrix
    st.subheader("4. Mineral Liberation Distribution & Size-by-Liberation Matrix")
    sel_min = st.radio("Select mineral", list(MINERALS.keys()), format_func=lambda m: MINERALS[m], horizontal=True)
    lc1, lc2 = st.columns(2)
    with lc1:
        fig_l = go.Figure()
        for cls_lbl, cls_key in zip(LIB_CLASSES, LIB_SHORT):
            fig_l.add_trace(go.Scatter(
                x=daily["day"],
                y=daily[f"{sel_min}_{cls_key}_frac"] * 100.0,
                name=cls_lbl,
                stackgroup="lib",
                line=dict(color=LIB_COLORS[cls_lbl]),
            ))
        fig_l.add_trace(go.Scatter(
            x=daily["day"],
            y=daily[f"{sel_min}_composite_frac"] * 100.0,
            name="Composite / Unliberated Total (%)",
            mode="lines",
            line=dict(color="#111111", width=2, dash="dash"),
        ))
        fig_l.update_layout(
            title=f"Daily {MINERALS[sel_min]} Liberation Split (% of mineral mass)",
            xaxis_title="Day",
            yaxis_title="Share of Mineral Mass (%)",
            yaxis=dict(range=[0, 102]),
            height=380,
            legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig_l, use_container_width=True)
    with lc2:
        mat_raw = res.lib_mass[sel_min].sum(axis=0) if idx is None else res.lib_mass[sel_min][idx]
        denom = mat_raw.sum() if mat_raw.sum() > 0 else 1.0
        mat_pct = pd.DataFrame(mat_raw / denom * 100.0, index=SIZE_LABELS, columns=LIB_CLASSES)
        fig_hm = px.imshow(
            mat_pct.round(2),
            text_auto=".2f",
            color_continuous_scale="YlGnBu",
            labels={"x": "Liberation Class", "y": "Size Class (mm)", "color": "% Mineral Mass"},
            title=f"Size-by-Liberation Matrix — {MINERALS[sel_min]} ({day_opt})",
        )
        fig_hm.update_layout(height=380)
        st.plotly_chart(fig_hm, use_container_width=True)

    # --- Chart 5: Sensitivity Analysis
    st.subheader("5. Sensitivity Analysis — What Drives Feed Variability Most?")
    st.caption(
        f"One-at-a-time +/-{st.session_state.settings.sensitivity_delta_pct:.0f} % perturbation "
        "using common random numbers."
    )
    sc_left, sc_right = st.columns([1.15, 1.0])
    with sc_left:
        fig_sens = go.Figure()
        fig_sens.add_trace(go.Bar(x=ranking["lever_label"], y=ranking["Fe_CV_pct_swing"], name="Fe CV Swing (% pts)",
                                  marker_color="#1f77b4"))
        fig_sens.add_trace(go.Bar(x=ranking["lever_label"], y=ranking["SiO2_CV_pct_swing"], name="SiO2 CV Swing (% pts)",
                                  marker_color="#ff7f0e"))
        fig_sens.add_trace(go.Bar(x=ranking["lever_label"], y=ranking["quartz_composite_mean_pct_swing"],
                                  name="Quartz Composite Swing (% pts)", marker_color="#2ca02c"))
        fig_sens.update_layout(
            barmode="group",
            title="Sensitivity Ranking (Absolute Metric Swing across +/- Perturbation)",
            xaxis_title="Operating Lever",
            yaxis_title="Metric Swing (% points)",
            height=360,
            legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig_sens, use_container_width=True)
    with sc_right:
        disp_rank = ranking[[
            "rank_by_Fe_CV", "lever_label", "Fe_CV_pct_low", "Fe_CV_pct_high", "Fe_CV_pct_swing",
            "SiO2_CV_pct_swing", "quartz_composite_mean_pct_swing",
        ]].round(3)
        st.dataframe(disp_rank, use_container_width=True, hide_index=True)

    # --- Confidence & Mass-Balance Checks + CSV Download
    st.subheader("6. Confidence Checks, Mass Balance & Downloads")
    with st.expander("Detailed Confidence Range Check Table"):
        st.dataframe(checks, use_container_width=True, hide_index=True)

    mb_cols = [c for c in res.mass_balance.columns if c.endswith("_closure_t")]
    max_err = float(res.mass_balance[mb_cols].abs().max().max())
    st.caption(f"Mass-balance verification: max daily component closure error across all 30 days = `{max_err:.2e} t`")

    dl1, dl2, dl3, dl4 = st.columns(4)
    dl1.download_button("Download Daily Results CSV", daily.to_csv(index=False),
                        file_name="simulation_daily.csv", mime="text/csv")
    dl2.download_button("Download Inventory CSV", inv.to_csv(index=False),
                        file_name="inventory.csv", mime="text/csv")
    dl3.download_button("Download Sensitivity CSV", ranking.to_csv(index=False),
                        file_name="sensitivity_ranking.csv", mime="text/csv")
    dl4.download_button("Download Confidence Checks CSV", checks.to_csv(index=False),
                        file_name="confidence_checks.csv", mime="text/csv")

    with st.expander("View Daily Simulation Output Table (MODEL_OUTPUT)"):
        st.dataframe(daily.round(3), use_container_width=True, hide_index=True)

    # --- Section 7: Gaussian-Process Surrogate Emulator
    st.divider()
    st.subheader("7. Fast Scenario Emulator — Gaussian-Process (GPR) Surrogate")
    st.caption(
        "Trained on 40 Latin-Hypercube 30-day runs across (mean blend ratio, mean drawdown, mean ROM rate) "
        "to emulate feed quality with +/- 1.96*std uncertainty bands and flag extrapolation outside training bounds."
    )
    gpr = _get_cached_gpr(
        st.session_state.domains_df.to_json(orient="split"),
        bundle["schedule"].to_json(orient="split"),
        st.session_state.settings.stockpile_mode,
        st.session_state.settings.seed,
    )
    with st.expander("GPR Surrogate Holdout Validation (80/20 split)"):
        st.dataframe(gpr.validation[["target", "holdout_R2", "holdout_RMSE"]], use_container_width=True, hide_index=True)

    g1, g2, g3 = st.columns(3)
    q_blend = g1.slider("Query Mean Blend Frac A", min_value=0.05, max_value=0.95, value=0.58, step=0.01)
    q_dd = g2.slider("Query Mean Drawdown (dry t/d)", min_value=-4000.0, max_value=5000.0, value=900.0, step=100.0)
    q_rom = g3.slider("Query Mean ROM Rate (dry t/d)", min_value=8000.0, max_value=32000.0, value=19600.0, step=500.0)

    pred = gpr.predict(q_blend, q_dd, q_rom)
    if pred["extrapolating"]:
        st.error("**GPR Extrapolation Flag:**\n- " + "\n- ".join(pred["reasons"]))
    else:
        st.success("Query point is inside the GPR training envelope.")

    kcols = st.columns(4)
    for col, (tkey, tlbl) in zip(kcols, TARGET_LABELS.items()):
        pv = pred["targets"][tkey]
        col.metric(tlbl, f"{pv['mean']:.2f} %", f"+/- {1.96 * pv['std']:.2f} (95% CI)")

    sweep = gpr.sweep_blend(q_dd, q_rom)
    lo_b, hi_b = TRAINING_BOUNDS["mean_blend_frac_A"]
    sc_1, sc_2 = st.columns(2)
    for col, tkey, clr, rgba in [
        (sc_1, "Fe_mean_pct", "#1f77b4", "rgba(31,119,180,0.18)"),
        (sc_2, "Fe_CV_pct", "#ff7f0e", "rgba(255,127,14,0.18)"),
    ]:
        with col:
            fig_g = go.Figure()
            fig_g.add_vrect(x0=lo_b, x1=hi_b, fillcolor="rgba(44,160,44,0.07)", line_width=0,
                            annotation_text="Training box", annotation_position="top left")
            fig_g.add_trace(go.Scatter(
                x=np.concatenate([sweep["blend_frac_A"], sweep["blend_frac_A"][::-1]]),
                y=np.concatenate([sweep[f"{tkey}_ci95_high"], sweep[f"{tkey}_ci95_low"][::-1]]),
                fill="toself", fillcolor=rgba, line=dict(color="rgba(0,0,0,0)"),
                name="95% Predictive Band",
            ))
            fig_g.add_trace(go.Scatter(
                x=sweep["blend_frac_A"], y=sweep[f"{tkey}_mean"],
                mode="lines", line=dict(color=clr, width=2.5), name="GPR Mean",
            ))
            fig_g.add_vline(x=q_blend, line_dash="dash", line_color="#111111")
            fig_g.update_layout(
                title=f"GPR Sweep: {TARGET_LABELS[tkey]} vs Blend Frac A",
                xaxis_title="Mean Blend Frac A", yaxis_title=TARGET_LABELS[tkey],
                height=340, legend=dict(orientation="h", y=-0.25),
            )
            st.plotly_chart(fig_g, use_container_width=True)


# ---------------------------------------------------------------------------------------------
# Main App & Sidebar
# ---------------------------------------------------------------------------------------------
def main() -> None:
    init_state()

    with st.sidebar:
        st.header("Project 1 Feed Twin")
        st.warning("Prototype simulator — NOT a plant-validated digital twin.")
        section = st.radio("Navigation", SECTIONS, index=0)

        st.divider()
        st.subheader("Simulation Controls")
        settings: SimSettings = st.session_state.settings
        settings.seed = int(st.number_input("Random Seed", min_value=0, max_value=999999,
                                            value=int(settings.seed), step=1))
        settings.ref_liberation_size_mm = float(
            st.number_input("Reference Grind Size (mm)", min_value=0.01, max_value=5.0,
                            value=float(settings.ref_liberation_size_mm), step=0.05)
        )
        settings.sensitivity_delta_pct = float(
            st.slider("Sensitivity Perturbation (+/- %)", min_value=5.0, max_value=50.0,
                      value=float(settings.sensitivity_delta_pct), step=5.0)
        )
        settings.confidence_tolerance_pct = float(
            st.slider("Confidence Tolerance Band (+/- %)", min_value=0.0, max_value=30.0,
                      value=float(settings.confidence_tolerance_pct), step=5.0)
        )

        run_clicked = st.button("Run 30-Day Simulation", type="primary", use_container_width=True)
        reset_clicked = st.button("Reset to ILLUSTRATIVE / SYNTHETIC", use_container_width=True)

        if reset_clicked:
            write_synthetic_inputs(overwrite=True)
            st.session_state.domains_df = default_domain_df()
            st.session_state.schedule_df = default_schedule()
            st.session_state.settings = SimSettings()
            st.rerun()

        st.divider()
        st.subheader("Provenance Legend")
        for lbl in ALL_LABELS:
            provenance_badge(lbl)
            st.caption(DESCRIPTIONS[lbl])

    bundle, errs = compute_all()
    if run_clicked and bundle is not None:
        save_outputs(
            bundle["res"], bundle["runs"], bundle["ranking"],
            bundle["checks"], bundle["summary"], st.session_state.settings,
        )
        st.sidebar.success("Simulation completed & outputs saved to outputs/.")

    if section == SECTIONS[0]:
        render_overview(bundle, errs)
    elif section == SECTIONS[1]:
        render_data_and_domains()
    elif section == SECTIONS[2]:
        render_blend_and_stockpile()
    else:
        render_results(bundle, errs)


if __name__ == "__main__":
    main()
