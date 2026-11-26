"""Ore-domain model: two synthetic banded-BHQ domains (hematite-rich A, quartz-rich B).

Every default value here is a SYNTHETIC_ASSUMPTION chosen to sit inside the envelope of the published
iron-ore reference data (Rodrigues & Brandao 2022, AGEO 1-4). They are NOT measurements of real BHQ
domains and must be replaced with site laboratory data.

Breakage is modelled with an explicit discrete population-balance step:
  * Coarse ROM feed PSD (Rosin-Rammler) -> product PSD via p = expm((B - I) * S * tau) @ f_rom
  * Size-specific selection function S_i = S1 * (d_i / 1 mm)^alpha  (S_0 = 0 for the sink bin)
  * Austin / Broadbent-Callcott breakage density matrix B_ij
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import expm

from .provenance import SYNTHETIC_ASSUMPTION, USER_SUPPLIED

DOMAIN_KEYS = ["A", "B"]
DOMAIN_NAMES = {"A": "Domain A - Hematite-rich BHQ", "B": "Domain B - Quartz-rich BHQ"}
DOMAIN_COLS = {"A": "Domain A", "B": "Domain B"}

ASSAYS = ["Fe", "SiO2", "Al2O3", "P", "MnO2", "LOI"]

# --- Size classes (mm). Top class collects everything coarser than 31.5 mm (assumed 63 mm top size).
SIZE_EDGES_MM = np.array([0.0, 0.045, 0.15, 0.5, 1.0, 3.35, 6.3, 9.4, 16.0, 31.5, np.inf])
SIZE_LABELS = ["-0.045", "0.045-0.15", "0.15-0.5", "0.5-1.0", "1.0-3.35", "3.35-6.3",
               "6.3-9.4", "9.4-16", "16-31.5", "+31.5"]
TOP_SIZE_MM = 63.0
SIZE_UPPER_MM = np.append(SIZE_EDGES_MM[1:-1], TOP_SIZE_MM)
SIZE_REP_MM = np.array(
    [0.045 / np.sqrt(2)] + [np.sqrt(SIZE_EDGES_MM[i] * SIZE_EDGES_MM[i + 1]) for i in range(1, 9)]
    + [np.sqrt(31.5 * TOP_SIZE_MM)]
)
N_SIZE = len(SIZE_LABELS)

# --- Liberation classes (same four classes as the QEMSCAN workbook)
LIB_CLASSES = ["Liberated", "Moderately liberated", "Mostly encapsulated", "Fully encapsulated"]
LIB_SHORT = ["liberated", "moderately_liberated", "mostly_encapsulated", "fully_encapsulated"]
N_LIB = len(LIB_CLASSES)

MINERALS = {"quartz": "Quartz", "iron_oxides": "Iron oxides (hematite + magnetite + goethite)"}
_LIB_PREFIX = {"quartz": "qtz", "iron_oxides": "feox"}

# Stoichiometric Fe content (mass fraction)
FE_CONTENT = {"hematite": 0.6994, "magnetite": 0.7236, "goethite": 0.6285}
MINERALOGY = ["hematite", "magnetite", "goethite", "quartz", "other_gangue"]

# (parameter, unit, Domain A, Domain B, description)
DEFAULT_PARAMS: list[tuple[str, str, float, float, str]] = [
    ("Fe_pct", "% dry", 45.7, 35.8, "Mean head assay Fe"),
    ("SiO2_pct", "% dry", 30.5, 45.0, "Mean head assay SiO2"),
    ("Al2O3_pct", "% dry", 0.20, 0.12, "Mean head assay Al2O3"),
    ("P_pct", "% dry", 0.035, 0.022, "Mean head assay P"),
    ("MnO2_pct", "% dry", 0.06, 0.04, "Mean head assay MnO2"),
    ("LOI_pct", "% dry", 2.2, 1.4, "Mean loss on ignition"),
    ("Fe_sd_pct", "% abs", 1.2, 1.5, "Day-to-day SD of ROM Fe delivered from the domain"),
    ("SiO2_sd_pct", "% abs", 1.6, 1.9, "Day-to-day SD of ROM SiO2 delivered from the domain"),
    ("Fe_SiO2_corr", "-", -0.9, -0.9, "Correlation between daily Fe and SiO2 deviations"),
    ("hematite_pct", "% mass", 55.0, 42.0, "Hematite (modal mass %)"),
    ("magnetite_pct", "% mass", 3.0, 2.0, "Magnetite (modal mass %)"),
    ("goethite_pct", "% mass", 8.0, 8.0, "Goethite (modal mass %)"),
    ("quartz_pct", "% mass", 30.5, 45.0, "Quartz (modal mass %)"),
    ("other_gangue_pct", "% mass", 3.5, 3.0, "Other gangue (clays, gibbsite...)"),
    ("moisture_pct", "% wet basis", 6.0, 4.0, "Mean moisture of ROM (wet basis)"),
    ("moisture_sd_pct", "% abs", 0.6, 0.5, "Day-to-day SD of ROM moisture"),
    ("rom_feed_d63_mm", "mm", 40.0, 40.0, "Coarse ROM feed PSD size modulus before crushing/breakage"),
    ("rom_feed_n", "-", 0.90, 0.90, "Coarse ROM feed PSD uniformity exponent before breakage"),
    ("breakage_S1", "1/min", 0.14, 0.045, "Selection function S(1 mm): Domain A (hematite-rich) breaks faster than B"),
    ("breakage_alpha", "-", 0.65, 0.65, "Selection function size exponent alpha: S_i = S1 * (d_i / 1 mm)^alpha"),
    ("breakage_phi", "-", 0.55, 0.40, "Breakage function B_ij fine-progeny fraction phi (0-1)"),
    ("breakage_gamma", "-", 0.70, 0.85, "Breakage function B_ij fine-progeny slope gamma"),
    ("breakage_beta", "-", 2.50, 3.00, "Breakage function B_ij coarse-progeny slope beta"),
    ("breakage_tau_min", "min", 1.0, 1.0, "Effective breakage residence time tau"),
    ("qtz_lib_d50_mm", "mm", 0.43, 0.27, "Size at which 50 % of quartz is fully liberated"),
    ("qtz_lib_k", "-", 1.5, 1.4, "Steepness of quartz liberation-vs-size curve"),
    ("feox_lib_d50_mm", "mm", 0.60, 0.20, "Size at which 50 % of iron oxides are fully liberated"),
    ("feox_lib_k", "-", 1.5, 1.3, "Steepness of iron-oxide liberation-vs-size curve"),
    ("lib_r1", "-", 4.0, 4.0, "Size multiplier: liberated+moderately-liberated boundary (x d50)"),
    ("lib_r2", "-", 25.0, 25.0, "Size multiplier: not-fully-encapsulated boundary (x d50)"),
]
PARAM_NAMES = [p[0] for p in DEFAULT_PARAMS]


def default_domain_df() -> pd.DataFrame:
    df = pd.DataFrame(DEFAULT_PARAMS, columns=["parameter", "unit", "Domain A", "Domain B", "description"])
    df["provenance"] = SYNTHETIC_ASSUMPTION
    return df[["parameter", "unit", "Domain A", "Domain B", "provenance", "description"]]


def update_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Mark parameters that differ from the illustrative example as USER_SUPPLIED."""
    base = default_domain_df().set_index("parameter")
    out = df.copy()
    prov = []
    for _, r in out.iterrows():
        p = r["parameter"]
        if p in base.index and np.isclose(float(r["Domain A"]), base.at[p, "Domain A"]) and np.isclose(
                float(r["Domain B"]), base.at[p, "Domain B"]):
            prov.append(SYNTHETIC_ASSUMPTION)
        else:
            prov.append(USER_SUPPLIED)
    out["provenance"] = prov
    return out


# ---------------------------------------------------------------------------------------------
def rr_class_fractions(d63: float, n: float) -> np.ndarray:
    """Mass fraction per size class from a Rosin-Rammler distribution (sums exactly to 1)."""
    edges = SIZE_EDGES_MM[1:-1]
    passing = 1.0 - np.exp(-np.power(edges / d63, n))
    cum = np.concatenate([[0.0], passing, [1.0]])
    f = np.diff(cum)
    f = np.clip(f, 0.0, None)
    return f / f.sum()


def selection_vector(s1: float, alpha: float) -> np.ndarray:
    """Discrete selection function S_i (1/min): S_0 = 0 for the finest sink bin."""
    s = np.zeros(N_SIZE, dtype=float)
    s[1:] = float(s1) * np.power(SIZE_REP_MM[1:], float(alpha))
    return s


def breakage_density_matrix(phi: float, gamma: float, beta: float) -> np.ndarray:
    """Austin / Broadbent-Callcott breakage density matrix B_ij (strictly upper triangular).

    Entry B[i, j] is the mass fraction of broken parent class j reporting to daughter class i < j.
    Each parent column j >= 1 sums identically to 1.0.
    """
    b = np.zeros((N_SIZE, N_SIZE), dtype=float)
    for j in range(1, N_SIZE):
        ratios = SIZE_UPPER_MM[:j] / SIZE_EDGES_MM[j]
        bc = float(phi) * np.power(ratios, float(gamma)) + (1.0 - float(phi)) * np.power(ratios, float(beta))
        bc = np.clip(bc, 0.0, 1.0)
        b[0, j] = bc[0]
        if j > 1:
            b[1:j, j] = np.maximum(np.diff(bc), 0.0)
        col_sum = b[:j, j].sum()
        if col_sum > 0:
            b[:j, j] /= col_sum
    return b


def pbm_product_psd(feed_psd: np.ndarray, s_vec: np.ndarray, b_mat: np.ndarray, tau: float) -> np.ndarray:
    """Batch first-order population-balance breakage step: p = expm((B - I) * S * tau) @ f."""
    f = np.asarray(feed_psd, dtype=float)
    f = np.clip(f, 0.0, None)
    if f.sum() > 0:
        f = f / f.sum()
    if tau <= 0:
        return f
    a_mat = (b_mat - np.eye(N_SIZE)) * s_vec[None, :]
    p = expm(a_mat * float(tau)) @ f
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def _logistic(d: np.ndarray, d50: float, k: float) -> np.ndarray:
    return 1.0 / (1.0 + np.power(np.asarray(d, float) / d50, k))


def liberation_matrix(sizes_mm: np.ndarray, d50: float, k: float, r1: float, r2: float) -> np.ndarray:
    """Size-dependent liberation-class split (rows = sizes, cols = 4 classes, rows sum to 1).

    Three nested logistic curves: F1 = P(liberated), F2 = P(liberated or moderately liberated),
    F3 = P(not fully encapsulated), with breakpoints d50, d50*r1, d50*r2 (r2 >= r1 >= 1).
    """
    f1 = _logistic(sizes_mm, d50, k)
    f2 = _logistic(sizes_mm, d50 * r1, k)
    f3 = _logistic(sizes_mm, d50 * r2, k)
    m = np.column_stack([f1, f2 - f1, f3 - f2, 1.0 - f3])
    m = np.clip(m, 0.0, None)
    return m / m.sum(axis=1, keepdims=True)


@dataclass
class OreDomain:
    key: str
    name: str
    p: dict = field(default_factory=dict)

    def mean_assays(self) -> dict[str, float]:
        return {a: float(self.p[f"{a}_pct"]) for a in ASSAYS}

    def component_masses(self, dry_t: float, assays: dict[str, float], moisture_pct: float) -> dict[str, float]:
        m = float(np.clip(moisture_pct, 0.0, 60.0))
        out = {"dry": float(dry_t), "water": float(dry_t) * m / (100.0 - m)}
        out.update({a: float(dry_t) * assays[a] / 100.0 for a in ASSAYS})
        return out

    def rom_feed_psd(self) -> np.ndarray:
        return rr_class_fractions(self.p["rom_feed_d63_mm"], self.p["rom_feed_n"])

    def selection_function(self) -> np.ndarray:
        return selection_vector(self.p["breakage_S1"], self.p["breakage_alpha"])

    def breakage_matrix(self) -> np.ndarray:
        return breakage_density_matrix(self.p["breakage_phi"], self.p["breakage_gamma"], self.p["breakage_beta"])

    def psd(self) -> np.ndarray:
        return pbm_product_psd(
            self.rom_feed_psd(),
            self.selection_function(),
            self.breakage_matrix(),
            self.p["breakage_tau_min"],
        )

    def retained_pct_at(self, d_mm: float) -> float:
        p = self.psd()
        edges = np.concatenate([[0.0], SIZE_UPPER_MM])
        cum_ret = np.concatenate([[100.0], np.maximum(0.0, 100.0 * (1.0 - np.cumsum(p)))])
        return float(np.interp(float(d_mm), edges, cum_ret))

    def lib_params(self, mineral: str) -> tuple[float, float, float, float]:
        pre = _LIB_PREFIX[mineral]
        return (self.p[f"{pre}_lib_d50_mm"], self.p[f"{pre}_lib_k"], self.p["lib_r1"], self.p["lib_r2"])

    def liberation(self, mineral: str, sizes_mm: np.ndarray | None = None) -> np.ndarray:
        sizes = SIZE_REP_MM if sizes_mm is None else sizes_mm
        return liberation_matrix(sizes, *self.lib_params(mineral))

    def liberated_pct_at(self, mineral: str, d_mm: float) -> float:
        return float(100.0 * self.liberation(mineral, np.array([d_mm]))[0, 0])

    def iron_oxide_fe_fraction(self) -> float:
        w = {m: self.p[f"{m}_pct"] for m in FE_CONTENT}
        tot = sum(w.values())
        return sum(w[m] * FE_CONTENT[m] for m in FE_CONTENT) / tot if tot > 0 else 0.68

    def implied_fe_pct(self) -> float:
        return float(sum(self.p[f"{m}_pct"] * FE_CONTENT[m] for m in FE_CONTENT))

    def mineralogy_sum(self) -> float:
        return float(sum(self.p[f"{m}_pct"] for m in MINERALOGY))


def domains_from_df(df: pd.DataFrame) -> dict[str, OreDomain]:
    out = {}
    for k in DOMAIN_KEYS:
        col = DOMAIN_COLS[k]
        p = {str(r["parameter"]): float(r[col]) for _, r in df.iterrows()}
        out[k] = OreDomain(key=k, name=DOMAIN_NAMES[k], p=p)
    return out


def validate_domain(dom: OreDomain) -> list[str]:
    """Hard validation errors (the simulation is not run if any are present)."""
    errs = []
    missing = [p for p in PARAM_NAMES if p not in dom.p or not np.isfinite(dom.p[p])]
    if missing:
        return [f"{dom.name}: missing/non-numeric parameters {missing}"]
    p = dom.p
    for a in ASSAYS:
        if not 0 <= p[f"{a}_pct"] <= 100:
            errs.append(f"{dom.name}: {a}_pct must be between 0 and 100")
    if abs(dom.mineralogy_sum() - 100.0) > 1.0:
        errs.append(f"{dom.name}: mineralogy sums to {dom.mineralogy_sum():.2f} % (must be 100 +/- 1)")
    if any(p[f"{m}_pct"] < 0 for m in MINERALOGY):
        errs.append(f"{dom.name}: mineral fractions must be >= 0")
    if not 0 <= p["moisture_pct"] < 40:
        errs.append(f"{dom.name}: moisture_pct must be in [0, 40)")
    for s in ("Fe_sd_pct", "SiO2_sd_pct", "moisture_sd_pct"):
        if p[s] < 0:
            errs.append(f"{dom.name}: {s} must be >= 0")
    if not -1 <= p["Fe_SiO2_corr"] <= 1:
        errs.append(f"{dom.name}: Fe_SiO2_corr must be in [-1, 1]")
    for s in ("rom_feed_d63_mm", "rom_feed_n", "breakage_S1", "breakage_alpha",
              "breakage_gamma", "breakage_beta", "qtz_lib_d50_mm", "qtz_lib_k",
              "feox_lib_d50_mm", "feox_lib_k"):
        if p[s] <= 0:
            errs.append(f"{dom.name}: {s} must be > 0")
    if not 0 <= p["breakage_phi"] <= 1:
        errs.append(f"{dom.name}: breakage_phi must be in [0, 1]")
    if p["breakage_tau_min"] < 0:
        errs.append(f"{dom.name}: breakage_tau_min must be >= 0")
    if p["lib_r1"] < 1 or p["lib_r2"] < p["lib_r1"]:
        errs.append(f"{dom.name}: liberation multipliers need 1 <= lib_r1 <= lib_r2")
    return errs
