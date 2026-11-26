"""Gaussian-Process Regression (GPR) surrogate emulator for fast scenario sweeps.

Emulates the 30-day feed simulator across (mean_blend_frac_A, mean_drawdown_tpd, mean_rom_rate_tpd)
and surfaces predictive uncertainty (+/- 1.96 * std) + an extrapolation flag outside training bounds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .domain_model import OreDomain
from .metrics import summarize
from .scenario import SimSettings
from .simulator import run_simulation

SURROGATE_FEATURES = ["mean_blend_frac_A", "mean_drawdown_tpd", "mean_rom_rate_tpd"]
SURROGATE_TARGETS = ["Fe_mean_pct", "Fe_CV_pct", "SiO2_CV_pct", "quartz_composite_mean_pct"]
TARGET_LABELS = {
    "Fe_mean_pct": "Mean Feed Fe (%)",
    "Fe_CV_pct": "Feed Fe CV (%)",
    "SiO2_CV_pct": "Feed SiO2 CV (%)",
    "quartz_composite_mean_pct": "Quartz Composite (%)",
}
TRAINING_BOUNDS = {
    "mean_blend_frac_A": (0.20, 0.85),
    "mean_drawdown_tpd": (-2000.0, 3000.0),
    "mean_rom_rate_tpd": (12000.0, 28000.0),
}


def build_schedule_for_point(base_schedule: pd.DataFrame, mean_blend: float,
                             mean_drawdown: float, mean_rom: float) -> pd.DataFrame:
    """Shift/scale a baseline schedule's means while keeping its campaign pattern."""
    s = base_schedule.copy()
    base_b = float(s["blend_frac_A"].mean())
    base_r = float(s["rom_rate_dry_tpd"].mean())
    base_d = float(s["drawdown_tpd"].mean())

    s["blend_frac_A"] = (s["blend_frac_A"] + (mean_blend - base_b)).clip(0.0, 1.0)
    if base_r > 0:
        s["rom_rate_dry_tpd"] = (s["rom_rate_dry_tpd"] * (mean_rom / base_r)).clip(lower=1000.0)
    else:
        s["rom_rate_dry_tpd"] = np.full(len(s), max(mean_rom, 1000.0))
    s["drawdown_tpd"] = s["drawdown_tpd"] + (mean_drawdown - base_d)
    return s


def _latin_hypercube(n: int, bounds: list[tuple[float, float]], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = len(bounds)
    pts = np.zeros((n, d), dtype=float)
    for j, (lo, hi) in enumerate(bounds):
        perm = rng.permutation(n)
        u = (perm + rng.uniform(0.0, 1.0, size=n)) / n
        pts[:, j] = lo + u * (hi - lo)
    return pts


@dataclass
class GPRSurrogate:
    x_scaler: StandardScaler
    models: dict[str, GaussianProcessRegressor]
    y_means: dict[str, float]
    y_stds: dict[str, float]
    bounds: dict[str, tuple[float, float]]
    median_train_std: dict[str, float]
    validation: pd.DataFrame
    design_points: pd.DataFrame

    def predict(self, blend_frac_A: float, drawdown_tpd: float, rom_rate_tpd: float) -> dict:
        x = np.array([[float(blend_frac_A), float(drawdown_tpd), float(rom_rate_tpd)]])
        xs = self.x_scaler.transform(x)

        reasons: list[str] = []
        for feat, val in zip(SURROGATE_FEATURES, x[0]):
            lo, hi = self.bounds[feat]
            if val < lo or val > hi:
                reasons.append(f"{feat} = {val:g} outside training bounds [{lo:g}, {hi:g}]")

        preds = {}
        high_var = False
        for t in SURROGATE_TARGETS:
            mu_s, std_s = self.models[t].predict(xs, return_std=True)
            mu = float(mu_s[0] * self.y_stds[t] + self.y_means[t])
            sd = float(std_s[0] * self.y_stds[t])
            preds[t] = {
                "mean": mu,
                "std": sd,
                "ci95_low": mu - 1.96 * sd,
                "ci95_high": mu + 1.96 * sd,
            }
            if sd > 2.5 * self.median_train_std[t]:
                high_var = True
        if high_var and not reasons:
            reasons.append("GPR predictive standard deviation exceeds 2.5x median training uncertainty")

        return {
            "targets": preds,
            "extrapolating": bool(reasons),
            "reasons": reasons,
        }

    def sweep_blend(self, drawdown_tpd: float, rom_rate_tpd: float,
                    grid: np.ndarray | None = None) -> pd.DataFrame:
        g = np.linspace(0.05, 0.95, 37) if grid is None else np.asarray(grid, dtype=float)
        rows = []
        for b in g:
            out = self.predict(float(b), float(drawdown_tpd), float(rom_rate_tpd))
            r = {"blend_frac_A": float(b), "extrapolating": out["extrapolating"]}
            for t, vals in out["targets"].items():
                r[f"{t}_mean"] = vals["mean"]
                r[f"{t}_std"] = vals["std"]
                r[f"{t}_ci95_low"] = vals["ci95_low"]
                r[f"{t}_ci95_high"] = vals["ci95_high"]
            rows.append(r)
        return pd.DataFrame(rows)


def _fit_single_gp(xs: np.ndarray, y: np.ndarray, seed: int) -> tuple[GaussianProcessRegressor, float, float]:
    ym = float(np.mean(y))
    ys = float(np.std(y))
    if ys < 1e-9:
        ys = 1.0
    yz = (y - ym) / ys
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(xs.shape[1]), length_scale_bounds=(0.1, 1e4), nu=2.5)
        + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-9, 1.0))
    )
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=seed)
    gp.fit(xs, yz)
    return gp, ym, ys


def train_gpr_surrogate(domains: dict[str, OreDomain], base_schedule: pd.DataFrame,
                        settings: SimSettings, n_samples: int = 40) -> GPRSurrogate:
    """Sample the simulator across the 3-D operating box and train one GPR per target."""
    bounds_list = [TRAINING_BOUNDS[f] for f in SURROGATE_FEATURES]
    pts = _latin_hypercube(n_samples, bounds_list, seed=int(settings.seed) + 101)

    recs = []
    for row in pts:
        sched = build_schedule_for_point(base_schedule, row[0], row[1], row[2])
        res = run_simulation(domains, sched, settings)
        summ = summarize(res.daily)
        rec = {f: float(v) for f, v in zip(SURROGATE_FEATURES, row)}
        for t in SURROGATE_TARGETS:
            rec[t] = float(summ[t])
        recs.append(rec)
    design_df = pd.DataFrame(recs)

    X = design_df[SURROGATE_FEATURES].to_numpy(float)
    n_train = max(int(0.8 * n_samples), n_samples - 8)
    x_tr, x_te = X[:n_train], X[n_train:]

    val_scaler = StandardScaler().fit(x_tr)
    x_tr_s, x_te_s = val_scaler.transform(x_tr), val_scaler.transform(x_te)

    val_rows = []
    holdout_med_std = {}
    for t in SURROGATE_TARGETS:
        y = design_df[t].to_numpy(float)
        gp_v, ym, ys = _fit_single_gp(x_tr_s, y[:n_train], seed=int(settings.seed))
        pred_s, pred_sd_s = gp_v.predict(x_te_s, return_std=True)
        pred = pred_s * ys + ym
        holdout_med_std[t] = float(np.median(pred_sd_s) * ys)
        rmse = float(np.sqrt(mean_squared_error(y[n_train:], pred)))
        r2 = float(r2_score(y[n_train:], pred)) if np.std(y[n_train:]) > 1e-9 else 1.0
        val_rows.append({
            "target": TARGET_LABELS[t],
            "target_key": t,
            "holdout_R2": round(r2, 4),
            "holdout_RMSE": round(rmse, 4),
        })

    # Fit final models across all design points
    full_scaler = StandardScaler().fit(X)
    xs_full = full_scaler.transform(X)
    models, y_means, y_stds, med_std = {}, {}, {}, {}
    for t in SURROGATE_TARGETS:
        y = design_df[t].to_numpy(float)
        gp, ym, ys = _fit_single_gp(xs_full, y, seed=int(settings.seed))
        models[t] = gp
        y_means[t] = ym
        y_stds[t] = ys
        _, tr_sd = gp.predict(xs_full, return_std=True)
        med_std[t] = max(holdout_med_std[t], float(np.median(tr_sd) * ys), 1e-6)

    actual_bounds = {f: (float(design_df[f].min()), float(design_df[f].max())) for f in SURROGATE_FEATURES}
    return GPRSurrogate(
        x_scaler=full_scaler,
        models=models,
        y_means=y_means,
        y_stds=y_stds,
        bounds=actual_bounds,
        median_train_std=med_std,
        validation=pd.DataFrame(val_rows),
        design_points=design_df,
    )
