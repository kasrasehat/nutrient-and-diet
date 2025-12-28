from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class CostRecord:
    name: str
    model: Optional[str]
    cost_usd: float
    meta: Optional[Dict[str, Any]] = None

    def __str__(self) -> str:
        base = f"{self.name}: model={self.model or 'unknown'} cost_usd={self.cost_usd:.6f}"
        if self.meta:
            return f"{base} meta={self.meta}"
        return base


class CostAccumulator:
    """
    Small helper to accumulate per-request costs across multiple model calls.

    Intended for logging and debugging, not billing accuracy.
    """

    def __init__(self):
        self._records: List[CostRecord] = []

    def add(self, name: str, cost_usd: float, model: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> None:
        try:
            cost = float(cost_usd or 0.0)
        except Exception:
            cost = 0.0
        self._records.append(CostRecord(name=name, model=model, cost_usd=cost, meta=meta))

    def history(self) -> List[CostRecord]:
        return list(self._records)

    def total_cost(self) -> float:
        return sum(r.cost_usd for r in self._records)

    def totals_by_model(self) -> Dict[str, Dict[str, float]]:
        totals: Dict[str, Dict[str, float]] = {}
        for rec in self._records:
            model = rec.model or "unknown"
            if model not in totals:
                totals[model] = {"total_cost_usd": 0.0, "calls": 0.0}
            totals[model]["total_cost_usd"] += rec.cost_usd
            totals[model]["calls"] += 1.0
        return totals


