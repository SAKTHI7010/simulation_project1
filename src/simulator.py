"""30-day feed simulator: ROM -> stockpile (well-mixed or plug-flow FIFO) -> plant feed."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .blending import blend_assay, liberation_split, mineral_size_liberation_mass, p80_mm, size_class_masses
from .domain_model import (ASSAYS, DOMAIN_KEYS, LIB_SHORT, MINERALS, N_LIB, N_SIZE, SIZE_LABELS, SIZE_UPPER_MM,
                           OreDomain)
from .scenario import SimSettings, validate_schedule
from .stockpile import COMPONENTS, make_stockpile


@dataclass
class SimResult:
    daily: pd.DataFrame                    # one row per day (MODEL_OUTPUT)
    inventory: pd.DataFrame                # end-of-day inventory per domain (day 0 = initial)
    mass_balance: pd.DataFrame             # per-day closure of every tracked component
    size_mass: np.ndarray                  # (days, sizes) dry t
    lib_mass: dict                         # mineral -> (days, sizes, classes) mineral t
    domain_psd: dict                       # domain -> (sizes,)
    domain_lib: dict                       # mineral -> domain -> (sizes, classes)
    warnings: list


def generate_noise(seed: int, n_days: int) -> np.ndarray:
    """Standard-normal draws (days x domains x [Fe, SiO2, moisture]). Common random numbers for all runs."""
    return np.random.default_rng(int(seed)).standard_normal((n_days, len(DOMAIN_KEYS), 3))


def _incoming(dom: OreDomain, dry_t: float, z: np.ndarray) -> dict:
    p = dom.p
    rho = float(np.clip(p["Fe_SiO2_corr"], -1, 1))
    assays = dom.mean_assays()
    assays["Fe"] = float(np.clip(p["Fe_pct"] + p["Fe_sd_pct"] * z[0], 0, 72))
    assays["SiO2"] = float(np.clip(
        p["SiO2_pct"] + p["SiO2_sd_pct"] * (rho * z[0] + np.sqrt(1 - rho ** 2) * z[1]), 0, 100))
    moist = float(np.clip(p["moisture_pct"] + p["moisture_sd_pct"] * z[2], 0, 40))
    return dom.component_masses(dry_t, assays, moist)


def run_simulation(domains: dict[str, OreDomain], schedule: pd.DataFrame, settings: SimSettings) -> SimResult:
    sched, errs = validate_schedule(schedule)
    if errs:
        raise ValueError("; ".join(errs))
    n = len(sched)
    z = generate_noise(settings.seed, n)
    keys = DOMAIN_KEYS

    sp = make_stockpile(settings.stockpile_mode, keys)
    init = {"A": settings.initial_inventory_A_t, "B": settings.initial_inventory_B_t}
    init_parcel = {}
    for k in keys:
        d = domains[k]
        init_parcel[k] = d.component_masses(max(init[k], 0.0), d.mean_assays(), d.p["moisture_pct"])
    sp.add_parcel(init_parcel)

    psd = {k: domains[k].psd() for k in keys}
    lib = {m: {k: domains[k].liberation(m) for k in keys} for m in MINERALS}
    feox_fe = {k: domains[k].iron_oxide_fe_fraction() for k in keys}
    psd_arr = np.array([psd[k] for k in keys])

    size_mass = np.zeros((n, N_SIZE))
    lib_mass = {m: np.zeros((n, N_SIZE, N_LIB)) for m in MINERALS}
    rows, inv_rows, mb_rows, warnings = [], [], [], []

    def inv_row(day):
        snap = sp.snapshot()
        r = {"day": day}
        for k in keys:
            r[f"inv_{k}_dry_t"] = snap[k]["dry"]
            r[f"inv_{k}_wet_t"] = snap[k]["dry"] + snap[k]["water"]
        r["inv_total_dry_t"] = sum(snap[k]["dry"] for k in keys)
        r["inv_frac_A"] = r["inv_A_dry_t"] / r["inv_total_dry_t"] if r["inv_total_dry_t"] > 0 else np.nan
        return r

    inv_rows.append(inv_row(0))

    for t in range(n):
        s = sched.iloc[t]
        day = int(s["day"])
        blend = float(s["blend_frac_A"])
        rom = float(s["rom_rate_dry_tpd"])
        dd = float(s["drawdown_tpd"])
        request = max(rom + dd, 0.0)

        start = sp.totals()
        inv_frac_start = sp.fractions()
        reclaimed, shortfall = sp.reclaim(request)

        dry = np.array([reclaimed[k]["dry"] for k in keys])
        feed_dry = float(dry.sum())
        water = sum(reclaimed[k]["water"] for k in keys)

        # head assay (dry basis): mass-weighted by reclaimed dry mass of each domain
        dom_assay = np.array([[reclaimed[k][a] / reclaimed[k]["dry"] * 100 if reclaimed[k]["dry"] > 0 else 0.0
                               for a in ASSAYS] for k in keys])
        feed_assay = blend_assay(dry, dom_assay) if feed_dry > 0 else np.full(len(ASSAYS), np.nan)

        # size distribution
        sm = size_class_masses(dry, psd_arr)
        size_mass[t] = sm
        frac = sm / sm.sum() if sm.sum() > 0 else np.zeros(N_SIZE)

        # liberation (mineral mass by size x class)
        mineral_mass = {
            "quartz": np.array([reclaimed[k]["SiO2"] for k in keys]),           # SiO2 assumed as quartz
            "iron_oxides": np.array([reclaimed[k]["Fe"] / feox_fe[k] for k in keys]),
        }
        row = {
            "day": day, "blend_frac_A_rom": blend, "rom_dry_t": rom, "drawdown_request_t": dd,
            "reclaim_request_t": request, "feed_dry_t": feed_dry, "feed_water_t": water,
            "feed_wet_t": feed_dry + water,
            "moisture_pct_wet": water / (feed_dry + water) * 100 if feed_dry + water > 0 else np.nan,
            "feed_frac_A": dry[0] / feed_dry if feed_dry > 0 else np.nan,
            "stockpile_frac_A_start": inv_frac_start["A"],
            "shortfall_t": shortfall,
        }
        for a, v in zip(ASSAYS, feed_assay):
            row[f"{a}_pct"] = float(v)
        row["P80_mm"] = p80_mm(frac, SIZE_UPPER_MM) if feed_dry > 0 else np.nan
        row["retained_9p4mm_pct"] = float(frac[7:].sum() * 100)
        for lab, m_ in zip(SIZE_LABELS, sm):
            row[f"size_{lab}_t"] = float(m_)
        for m in MINERALS:
            mat = mineral_size_liberation_mass(mineral_mass[m], psd_arr, np.array([lib[m][k] for k in keys]))
            lib_mass[m][t] = mat
            split = liberation_split(mat)
            for cls, v in zip(LIB_SHORT, split):
                row[f"{m}_{cls}_frac"] = float(v)
            row[f"{m}_composite_frac"] = float(1.0 - split[0]) if mat.sum() > 0 else np.nan

        # incoming ROM (added after reclaim)
        incoming = {}
        for i, k in enumerate(keys):
            dry_in = rom * (blend if k == "A" else 1.0 - blend)
            incoming[k] = _incoming(domains[k], dry_in, z[t, i])
        sp.add_parcel(incoming)

        end = sp.totals()
        mb = {"day": day}
        for c in COMPONENTS:
            cin = sum(incoming[k][c] for k in keys)
            cout = sum(reclaimed[k][c] for k in keys)
            mb[f"{c}_closure_t"] = start[c] + cin - cout - end[c]
        mb_rows.append(mb)
        inv_rows.append(inv_row(day))
        row["inv_A_dry_t_end"] = inv_rows[-1]["inv_A_dry_t"]
        row["inv_B_dry_t_end"] = inv_rows[-1]["inv_B_dry_t"]
        row["inv_total_dry_t_end"] = inv_rows[-1]["inv_total_dry_t"]
        rows.append(row)
        if shortfall > 1e-6:
            warnings.append(f"Day {day}: stockpile could not meet reclaim request - shortfall {shortfall:,.0f} t")

    return SimResult(
        daily=pd.DataFrame(rows), inventory=pd.DataFrame(inv_rows), mass_balance=pd.DataFrame(mb_rows),
        size_mass=size_mass, lib_mass=lib_mass, domain_psd=psd, domain_lib=lib, warnings=warnings,
    )
