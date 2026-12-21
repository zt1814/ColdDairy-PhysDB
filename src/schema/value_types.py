"""Atomic measurement schema (`MeasuredValue`) with compact LLM JSON deserialization.

Supports both full Pydantic field names and token-efficient compact aliases
(`val`, `u`, `b`, `stat`, `sd`, `rng`, `src`, `loc`) used in LLM extraction outputs,
plus non-destructive `raw_snapshot` tracking for S1-S8 standardization rules.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

BasisType = Literal[
    "filtered",
    "total",
    "wet",
    "dry",
    "VS",
    "TS",
    "N_element",
    "P_element",
    "ion",
]
StatType = Literal["mean", "median", "range", "single"]
SourceType = Literal[
    "reported",
    "calculated_by_author",
    "derived_by_us",
    "assumed",
    "digitized",
]

COMPACT_KEY_MAP: dict[str, str] = {
    "val": "value",
    "u": "unit",
    "b": "basis",
    "stat": "stat",
    "sd": "sd",
    "rng": "range",
    "src": "source",
    "loc": "loc",
}


class CompactMeasuredValue(BaseModel):
    """Token-compact LLM Structured Output schema counterpart to `MeasuredValue`.

    Excludes `raw_snapshot` (internal standardization audit state) so LLM prompts
    and structured-output grammars stay minimal.
    """

    model_config = ConfigDict(extra="ignore")

    val: float | None = None
    u: str | None = None
    b: BasisType | None = None
    stat: StatType = "single"
    sd: float | None = None
    rng: tuple[float, float] | None = None
    src: SourceType = "reported"
    loc: str | None = None

    def to_measured_value(self) -> MeasuredValue:
        """Convert this compact payload into a full `MeasuredValue` instance."""
        return MeasuredValue(
            value=self.val,
            unit=self.u,
            basis=self.b,
            stat=self.stat,
            sd=self.sd,
            range=self.rng,
            source=self.src,
            loc=self.loc,
        )


class MeasuredValue(BaseModel):
    """Physical/chemical measurement with unit, chemical/mass basis, statistics, and provenance."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    value: float | None = None
    unit: str | None = None
    basis: BasisType | None = None
    stat: StatType = "single"
    sd: float | None = None
    range: tuple[float, float] | None = None
    source: SourceType = "reported"
    loc: str | None = None
    raw_snapshot: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_compact_input(cls, data: Any) -> Any:
        if isinstance(data, cls):
            return data
        if isinstance(data, CompactMeasuredValue):
            return data.to_measured_value()
        if isinstance(data, (int, float)) and not isinstance(data, bool):
            return {"value": float(data)}
        if not isinstance(data, Mapping):
            return data

        raw = dict(data)
        alias_to_full = {
            "val": "value",
            "u": "unit",
            "b": "basis",
            "rng": "range",
            "src": "source",
        }

        out: dict[str, Any] = {
            k: v for k, v in raw.items() if k not in alias_to_full
        }

        for alias_key, full_key in alias_to_full.items():
            if alias_key in raw:
                alias_val = raw[alias_key]
                if full_key not in out or out[full_key] is None:
                    out[full_key] = alias_val
                elif alias_val is not None and out[full_key] != alias_val:
                    raise ValueError(
                        f"Conflicting values for {alias_key!r} ({alias_val!r}) "
                        f"and {full_key!r} ({out[full_key]!r})"
                    )

        stat_explicit = ("stat" in out) and (out["stat"] is not None)

        # Allow LLM JSON nulls on defaulted fields to fall back to declared defaults
        if "stat" in out and out["stat"] is None:
            del out["stat"]
        if "source" in out and out["source"] is None:
            del out["source"]

        # If "val"/"value" is a 2-element [lo, hi] list/tuple, treat as range with value=None
        val_candidate = out.get("value")
        if isinstance(val_candidate, (list, tuple)):
            if len(val_candidate) != 2:
                raise ValueError(
                    f"Expected scalar or 2-element [lo, hi] sequence for value/val, "
                    f"got length {len(val_candidate)}"
                )
            if out.get("range") is None:
                out["range"] = (val_candidate[0], val_candidate[1])
            out["value"] = None
            if not stat_explicit:
                out["stat"] = "range"

        rng_candidate = out.get("range")
        if isinstance(rng_candidate, list):
            if len(rng_candidate) != 2:
                raise ValueError(
                    f"Expected 2-element [lo, hi] sequence for range/rng, "
                    f"got length {len(rng_candidate)}"
                )
            out["range"] = (rng_candidate[0], rng_candidate[1])

        return out

    @model_validator(mode="after")
    def _validate_numeric_constraints(self) -> MeasuredValue:
        if self.value is not None and (math.isnan(self.value) or math.isinf(self.value)):
            raise ValueError("value must be finite")
        if self.sd is not None:
            if math.isnan(self.sd) or math.isinf(self.sd):
                raise ValueError("sd must be finite")
            if self.sd < 0.0:
                raise ValueError(f"sd must be >= 0, got {self.sd}")
        if self.range is not None:
            lo, hi = self.range
            if math.isnan(lo) or math.isinf(lo) or math.isnan(hi) or math.isinf(hi):
                raise ValueError("range bounds must be finite")
            if lo > hi:
                raise ValueError(
                    f"range lower bound ({lo}) must be <= upper bound ({hi})"
                )
        return self

    def to_compact_dict(self, drop_defaults: bool = True) -> dict[str, Any]:
        """Serialize into compact LLM dictionary keys (`val`, `u`, `b`, `stat`, `sd`, `rng`, `src`, `loc`)."""
        rng_list = list(self.range) if self.range is not None else None
        if not drop_defaults:
            return {
                "val": self.value,
                "u": self.unit,
                "b": self.basis,
                "stat": self.stat,
                "sd": self.sd,
                "rng": rng_list,
                "src": self.source,
                "loc": self.loc,
            }

        compact: dict[str, Any] = {}
        if self.value is not None:
            compact["val"] = self.value
        if self.unit is not None:
            compact["u"] = self.unit
        if self.basis is not None:
            compact["b"] = self.basis
        if self.stat != "single":
            compact["stat"] = self.stat
        if self.sd is not None:
            compact["sd"] = self.sd
        if rng_list is not None:
            compact["rng"] = rng_list
        if self.source != "reported":
            compact["src"] = self.source
        if self.loc is not None:
            compact["loc"] = self.loc
        return compact

    def snapshot_raw(self, *, overwrite: bool = False) -> MeasuredValue:
        """Record pre-standardization `value`/`unit`/`basis`/`source` into `raw_snapshot`.

        Never overwrites an existing `raw_snapshot` unless `overwrite=True` is explicitly passed.
        Returns `self` for convenient chaining on a copied instance.
        """
        if self.raw_snapshot is None or overwrite:
            self.raw_snapshot = {
                "value": self.value,
                "unit": self.unit,
                "basis": self.basis,
                "source": self.source,
            }
        return self
