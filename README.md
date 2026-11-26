# Project 1: Ore-Domain Blending & Feed-Variability Twin

A prototype 30-day ore-feed blending and variability simulator with a four-section Streamlit dashboard (`app.py`), modular Python simulation engine (`src/`), verified source data extracts (`data/processed/`), editable synthetic inputs (`data/synthetic/`), Gaussian-Process (GPR) surrogate emulator, and automated tests (`tests/`).

> **Important Scope Notice:** This is a **prototype feed-variability simulator**, **not** a validated production digital twin. It predicts the characteristics of feed arriving at a beneficiation plant (tonnage, dry-basis head assays, wet/dry moisture, particle size, and mineral liberation). It does **not** simulate downstream grinding, flotation, or final concentrate recovery.

---

## Folder Layout

```text
project1_feed_twin/
├── app.py                        # Four-section Streamlit dashboard (Cloud entrypoint)
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest configuration
├── README.md                     # Setup, equations, deployment & calibration guide
├── .streamlit/
│   └── config.toml               # Streamlit theme & headless server configuration
├── scripts/
│   └── build_data.py             # Extracts source data, builds synthetic scenario & runs baseline
├── src/
│   ├── paths.py                  # Workspace & data file paths
│   ├── provenance.py             # Provenance labels & descriptions
│   ├── data_loader.py            # PDF table extraction + PDF text cross-check + QEMSCAN parser
│   ├── domain_model.py           # Synthetic BHQ Domains A & B, PBM S_i/B_ij breakage & liberation curves
│   ├── blending.py               # Mass-weighted dry assay, PSD & size-by-liberation blending
│   ├── stockpile.py              # Well-Mixed & Plug-Flow (FIFO) two-domain stockpiles
│   ├── scenario.py               # 30-day schedule, SimSettings & synthetic input generator
│   ├── simulator.py              # 30-day simulation runner & daily mass-balance tracker
│   ├── metrics.py                # CV, composite fraction, sensitivity analysis & confidence flags
│   └── surrogate.py              # Gaussian-Process Regression (GPR) scenario emulator + extrapolation check
├── data/
│   ├── raw/                      # Supplied PDFs & QEMSCAN Excel workbook
│   ├── processed/                # Extracted published CSVs & QEMSCAN structure extracts
│   ├── synthetic/                # Editable domains.csv, schedule_30day.csv, scenario_settings.json
│   └── provenance_register.csv   # Field-by-field provenance register
├── outputs/                      # Baseline 30-day simulation CSVs, sensitivity, GPR validation & summary
└── tests/                        # Unit & integration tests
```

---

## Provenance Labels

Every dataset and parameter carries an explicit provenance tag:

| Label | Meaning |
| :--- | :--- |
| `PUBLISHED_MEASURED` | Measured iron-ore values transcribed from Rodrigues & Brandao (2022), *REM Int. Eng. J.* 75(1), 45-54 (Alegria samples `AGEO 1-4`). Reference/calibration envelope only — **never** renamed to Domain A or Domain B. |
| `QEMSCAN_REFERENCE` | Extracted from the 5-sheet coal-particulate QEMSCAN workbook (`Project1_QEMSCAN_Five_Sheets.xlsx`). Used **only** as a table-structure and size-by-liberation workflow reference — **never** used as iron-ore measurements. |
| `SYNTHETIC_ASSUMPTION` | Illustrative starting values for the two banded-BHQ domains (`Domain A` hematite-rich, `Domain B` quartz-rich), PBM breakage parameters ($S_i, B_{ij}$), liberation-vs-size curves, moisture, and 30-day schedule. Replace with site data. |
| `USER_SUPPLIED` | Values edited or uploaded by the user in the dashboard. |
| `MODEL_OUTPUT` | Calculated by the prototype simulator. |

---

## Core Equations & Operational Definitions

1. **Dry-Basis Blend Assay:**
   $$C_{\text{feed}} = \frac{m_{A,\text{dry}} C_A + m_{B,\text{dry}} C_B}{m_{A,\text{dry}} + m_{B,\text{dry}}}$$
2. **Wet / Dry Moisture Basis:**
   $$m_{\text{water}} = m_{\text{dry}} \frac{w}{100 - w}, \qquad m_{\text{wet}} = m_{\text{dry}} + m_{\text{water}}$$
3. **Population-Balance Breakage ($S_i$ and $B_{ij}$):** Each domain transforms its coarse ROM feed PSD $\mathbf{f}_{\text{rom}}$ to product PSD $\mathbf{p}$ via batch first-order PBM:
   $$\mathbf{p} = \exp\big((\mathbf{B} - \mathbf{I})\,\text{diag}(\mathbf{S})\,\tau\big)\,\mathbf{f}_{\text{rom}}$$
   with size-specific selection $S_i = S_1 d_i^{\alpha}$ ($S_0 = 0$) and Austin/Broadbent-Callcott breakage density $B_{ij}$.
4. **Stockpile Modes (Well-Mixed & Plug-Flow FIFO):**
   - **Well-Mixed:** Reclaims Domain A and B in proportion to their current dry inventory fractions.
   - **Plug-Flow (FIFO):** Tracks daily incoming ROM parcels in a first-in, first-out queue and reclaims oldest parcels first.
   Both enforce non-negative inventory and exact component mass balance.
5. **Head-Assay Variability (CV %):**
   $$\text{CV (\%)} = \frac{s}{\bar{x}} \times 100 \quad (\text{sample SD, } \text{ddof} = 1)$$
6. **Composite / Unliberated Fraction (mass basis):**
   $$\text{Composite fraction} = 1 - f_{\text{Liberated}} = f_{\text{Moderately liberated}} + f_{\text{Mostly encapsulated}} + f_{\text{Fully encapsulated}}$$
7. **Model-Confidence Flag & GPR Surrogate:**
   - Domain inputs are checked deterministically against the published `AGEO 1-4` envelope (`OK`, `CAUTION`, `OUT_OF_RANGE`).
   - A `scikit-learn` Gaussian-Process (`Matern nu=2.5`) surrogate trained on 40 Latin-Hypercube simulator runs provides fast scenario sweeps with `+/- 1.96 * std` uncertainty bands and an explicit extrapolation flag outside the training box.

---

## Local Setup & Run Instructions

```bash
cd project1_feed_twin
pip install -r requirements.txt

# 1. Extract source CSVs, build synthetic scenario & run baseline 30-day simulation
python scripts/build_data.py --reset

# 2. Run the automated test suite
pytest -v

# 3. Launch the Streamlit dashboard
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

This folder is standalone and ready for Streamlit Community Cloud (`https://share.streamlit.io`):

1. Push the contents of `project1_feed_twin/` to `https://github.com/SAKTHI7010/simulation_project1.git` on branch `main`.
2. In Streamlit Community Cloud, click **New app** and select:
   - **Repository:** `SAKTHI7010/simulation_project1`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and launch the dashboard directly from `app.py`.

---

## Calibration Data Still Needed from Site / Plant

To move from this prototype to a calibrated site simulator, replace the `SYNTHETIC_ASSUMPTION` inputs with:
- Domain-specific BHQ laboratory head assays (`Fe`, `SiO2`, `Al2O3`, `P`, `MnO2`, `LOI`) and modal mineralogy.
- Measured ROM PSDs and laboratory/pilot breakage parameters ($S_1, \alpha, \phi, \gamma, \beta$).
- Size-resolved MLA/QEMSCAN liberation curves across size fractions for quartz and iron oxides.
- Measured ROM moisture distributions per domain and historical stockpile/ROM reclaim logs.
