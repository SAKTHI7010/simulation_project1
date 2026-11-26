"""Two-domain stockpile models: Well-Mixed and Plug-Flow (FIFO).

Each domain's inventory is tracked separately as component masses (dry, water, Fe, SiO2, ...).
"""
from __future__ import annotations

from collections import deque

from .domain_model import ASSAYS

COMPONENTS = ["dry", "water"] + ASSAYS
STOCKPILE_MODES = ("well_mixed", "plug_flow")


class WellMixedStockpile:
    def __init__(self, keys=("A", "B")):
        self.keys = list(keys)
        self.inv = {k: {c: 0.0 for c in COMPONENTS} for k in self.keys}

    def add(self, key: str, comp: dict) -> None:
        for c in COMPONENTS:
            v = float(comp.get(c, 0.0))
            if v < 0:
                raise ValueError(f"Negative incoming mass for {key}/{c}")
            self.inv[key][c] += v

    def add_parcel(self, parcel: dict[str, dict[str, float]]) -> None:
        for k, comp in parcel.items():
            self.add(k, comp)

    def dry_total(self) -> float:
        return sum(self.inv[k]["dry"] for k in self.keys)

    def totals(self) -> dict[str, float]:
        return {c: sum(self.inv[k][c] for k in self.keys) for c in COMPONENTS}

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in self.inv.items()}

    def fractions(self) -> dict[str, float]:
        tot = self.dry_total()
        return {k: (self.inv[k]["dry"] / tot if tot > 0 else 0.0) for k in self.keys}

    def reclaim(self, dry_request: float) -> tuple[dict[str, dict[str, float]], float]:
        """Reclaim `dry_request` dry tonnes proportionally from each domain."""
        dry_request = max(float(dry_request), 0.0)
        avail = self.dry_total()
        actual = min(dry_request, avail)
        out = {k: {c: 0.0 for c in COMPONENTS} for k in self.keys}
        if actual <= 0:
            return out, dry_request - actual
        for k in self.keys:
            d = self.inv[k]["dry"]
            if d <= 0:
                continue
            take = actual * d / avail
            ratio = min(take / d, 1.0)
            for c in COMPONENTS:
                q = self.inv[k][c] * ratio
                out[k][c] = q
                self.inv[k][c] = max(self.inv[k][c] - q, 0.0)
        return out, dry_request - actual


class PlugFlowStockpile:
    """First-In, First-Out (FIFO) plug-flow stockpile tracking discrete daily parcels."""

    def __init__(self, keys=("A", "B")):
        self.keys = list(keys)
        self.parcels: deque[dict[str, dict[str, float]]] = deque()

    def add_parcel(self, parcel: dict[str, dict[str, float]]) -> None:
        clean = {k: {c: 0.0 for c in COMPONENTS} for k in self.keys}
        total_dry = 0.0
        for k in self.keys:
            comp = parcel.get(k, {})
            for c in COMPONENTS:
                v = float(comp.get(c, 0.0))
                if v < 0:
                    raise ValueError(f"Negative incoming mass for {k}/{c}")
                clean[k][c] = v
            total_dry += clean[k]["dry"]
        if total_dry > 0:
            self.parcels.append(clean)

    def add(self, key: str, comp: dict) -> None:
        self.add_parcel({key: comp})

    def snapshot(self) -> dict[str, dict[str, float]]:
        snap = {k: {c: 0.0 for c in COMPONENTS} for k in self.keys}
        for parcel in self.parcels:
            for k in self.keys:
                for c in COMPONENTS:
                    snap[k][c] += parcel[k][c]
        return snap

    def dry_total(self) -> float:
        return sum(parcel[k]["dry"] for parcel in self.parcels for k in self.keys)

    def totals(self) -> dict[str, float]:
        snap = self.snapshot()
        return {c: sum(snap[k][c] for k in self.keys) for c in COMPONENTS}

    def fractions(self) -> dict[str, float]:
        snap = self.snapshot()
        tot = sum(snap[k]["dry"] for k in self.keys)
        return {k: (snap[k]["dry"] / tot if tot > 0 else 0.0) for k in self.keys}

    def reclaim(self, dry_request: float) -> tuple[dict[str, dict[str, float]], float]:
        """Reclaim `dry_request` dry tonnes strictly from the oldest parcel first (FIFO)."""
        dry_request = max(float(dry_request), 0.0)
        avail = self.dry_total()
        actual = min(dry_request, avail)
        out = {k: {c: 0.0 for c in COMPONENTS} for k in self.keys}
        rem = actual
        while rem > 1e-12 and self.parcels:
            parcel = self.parcels[0]
            p_dry = sum(parcel[k]["dry"] for k in self.keys)
            if p_dry <= 0:
                self.parcels.popleft()
                continue
            if p_dry <= rem + 1e-12:
                for k in self.keys:
                    for c in COMPONENTS:
                        out[k][c] += parcel[k][c]
                rem = max(rem - p_dry, 0.0)
                self.parcels.popleft()
            else:
                frac = rem / p_dry
                for k in self.keys:
                    for c in COMPONENTS:
                        q = parcel[k][c] * frac
                        out[k][c] += q
                        parcel[k][c] = max(parcel[k][c] - q, 0.0)
                rem = 0.0
        return out, dry_request - actual


def make_stockpile(mode: str = "well_mixed", keys=("A", "B")) -> WellMixedStockpile | PlugFlowStockpile:
    if mode == "well_mixed":
        return WellMixedStockpile(keys)
    if mode == "plug_flow":
        return PlugFlowStockpile(keys)
    raise ValueError(f"Unknown stockpile_mode '{mode}'. Expected one of {STOCKPILE_MODES}.")
