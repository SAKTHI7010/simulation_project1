"""Illustrative / synthetic 30-day operating scenario and simulation settings."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import paths
from .stockpile import STOCKPILE_MODES

SCHEDULE_COLS = ["day", "blend_frac_A", "rom_rate_dry_tpd", "drawdown_tpd"]
SCHEDULE_UNITS = {
    "day": "-",
    "blend_frac_A": "fraction of ROM from Domain A (0-1)",
    "rom_rate_dry_tpd": "dry t/d delivered by the mine to the stockpile",
    "drawdown_tpd": "dry t/d reclaimed in excess of ROM (+ draws stockpile down, - builds it)",
}


@dataclass
class SimSettings:
    seed: int = 42
    stockpile_mode: str = "well_mixed"
    initial_inventory_A_t: float = 32000.0
    initial_inventory_B_t: float = 28000.0
    ref_liberation_size_mm: float = 0.10     # grind size at which domain quartz liberation is compared to Table 6
    sensitivity_delta_pct: float = 20.0      # one-at-a-time +/- perturbation
    confidence_tolerance_pct: float = 10.0   # tolerance band around the characterised range
    moisture_range_min_pct: float = 2.0      # SYNTHETIC characterised moisture envelope
    moisture_range_max_pct: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SimSettings":
        fields = cls.__dataclass_fields__
        kw = {}
        for k, v in d.items():
            if k not in fields:
                continue
            if k == "seed":
                kw[k] = int(v)
            elif k == "stockpile_mode":
                kw[k] = str(v) if str(v) in STOCKPILE_MODES else "well_mixed"
            else:
                kw[k] = float(v)
        return cls(**kw)


def default_schedule(n_days: int = 30) -> pd.DataFrame:
    """ILLUSTRATIVE / SYNTHETIC 30-day schedule: four blend campaigns and two crusher-maintenance days."""
    day = np.arange(1, n_days + 1)
    blend = np.select([day <= 7, day <= 14, day <= 21], [0.65, 0.45, 0.70], default=0.50)
    rom = np.full(n_days, 20000.0)
    drawdown = np.full(n_days, 500.0)
    for d in (10, 24):
        if d <= n_days:
            rom[d - 1] = 14000.0
            drawdown[d - 1] = 6500.0   # stockpile keeps the plant fed during reduced ROM delivery
    return pd.DataFrame({"day": day, "blend_frac_A": blend, "rom_rate_dry_tpd": rom, "drawdown_tpd": drawdown})


def validate_schedule(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    errs = []
    missing = [c for c in SCHEDULE_COLS if c not in df.columns]
    if missing:
        return df, [f"Schedule missing columns: {missing}"]
    s = df[SCHEDULE_COLS].copy()
    for c in SCHEDULE_COLS:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    if s.isna().any().any():
        errs.append("Schedule contains empty or non-numeric cells")
    s = s.sort_values("day").reset_index(drop=True)
    if ((s["blend_frac_A"] < 0) | (s["blend_frac_A"] > 1)).any():
        errs.append("blend_frac_A must be between 0 and 1")
    if (s["rom_rate_dry_tpd"] < 0).any():
        errs.append("rom_rate_dry_tpd must be >= 0")
    if len(s) == 0:
        errs.append("Schedule is empty")
    return s, errs


def load_schedule() -> pd.DataFrame:
    if paths.SCHEDULE_CSV.exists():
        return pd.read_csv(paths.SCHEDULE_CSV)
    return default_schedule()


def load_settings() -> SimSettings:
    if paths.SETTINGS_JSON.exists():
        return SimSettings.from_dict(json.loads(paths.SETTINGS_JSON.read_text()))
    return SimSettings()


def write_synthetic_inputs(overwrite: bool = False) -> None:
    from .domain_model import default_domain_df

    paths.ensure_dirs()
    if overwrite or not paths.DOMAINS_CSV.exists():
        default_domain_df().to_csv(paths.DOMAINS_CSV, index=False)
    if overwrite or not paths.SCHEDULE_CSV.exists():
        default_schedule().to_csv(paths.SCHEDULE_CSV, index=False)
    if overwrite or not paths.SETTINGS_JSON.exists():
        paths.SETTINGS_JSON.write_text(json.dumps(
            {**SimSettings().to_dict(),
             "_label": "ILLUSTRATIVE / SYNTHETIC example scenario - not site data"}, indent=2))
