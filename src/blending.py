"""Mass-weighted blending of assays, size distributions and liberation (dry basis)."""
from __future__ import annotations

import numpy as np


def blend_assay(dry_masses, assays) -> np.ndarray | float:
    """C_feed = sum(m_dry_i * C_i) / sum(m_dry_i). `assays` may be 1-D (domains) or 2-D (domains x assays)."""
    m = np.asarray(dry_masses, float)
    c = np.asarray(assays, float)
    tot = m.sum()
    if tot <= 0:
        return np.full(c.shape[1:], np.nan) if c.ndim > 1 else float("nan")
    out = np.tensordot(m, c, axes=(0, 0)) / tot
    return float(out) if np.ndim(out) == 0 else out


def blend_fractions(dry_masses, fractions) -> np.ndarray:
    """Blend per-domain distributions (domains x classes) by dry mass; result sums to 1."""
    m = np.asarray(dry_masses, float)
    f = np.asarray(fractions, float)
    if m.sum() <= 0:
        return np.zeros(f.shape[1])
    out = (m / m.sum()) @ f
    return out / out.sum()


def size_class_masses(dry_masses, psds) -> np.ndarray:
    """Dry tonnes in each size class: sum_d m_d * psd_d."""
    return np.asarray(dry_masses, float) @ np.asarray(psds, float)


def mineral_size_liberation_mass(mineral_masses, psds, libs) -> np.ndarray:
    """Mineral mass (t) by size class x liberation class.

    mass[i, c] = sum_d mineral_d * psd_d[i] * lib_d[i, c]
    Mineral grade is assumed uniform across size classes within a domain (no size-by-assay data supplied).
    """
    mm = np.asarray(mineral_masses, float)
    psds = np.asarray(psds, float)        # (D, S)
    libs = np.asarray(libs, float)        # (D, S, C)
    return np.einsum("d,ds,dsc->sc", mm, psds, libs)


def normalise_rows(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, float)
    s = mat.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, mat / s, 0.0)


def liberation_split(mass_sc: np.ndarray) -> np.ndarray:
    """Overall liberation-class split of a size x class mineral-mass matrix (sums to 1)."""
    tot = mass_sc.sum(axis=0)
    return tot / tot.sum() if tot.sum() > 0 else np.zeros_like(tot)


def p80_mm(class_fractions: np.ndarray, upper_edges_mm: np.ndarray) -> float:
    """Size at 80 % passing, log-linear interpolation of the cumulative passing curve."""
    cum = np.cumsum(class_fractions) * 100.0
    xs = np.concatenate([[0.0], cum])
    ys = np.log(np.concatenate([[upper_edges_mm[0] / 10.0], upper_edges_mm]))
    keep = np.concatenate([[True], np.diff(xs) > 1e-12])
    return float(np.exp(np.interp(80.0, xs[keep], ys[keep])))
