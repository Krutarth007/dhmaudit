"""Audit configuration and loading of user overrides."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from .concepts import AI_FEATURES, CONCEPT_KEYS


@dataclass
class AuditConfig:
    """Parameters of an audit run.

    Attributes
    ----------
    window_hours:
        Observation window (from encounter start) used for completeness,
        continuity and model-readiness indicators. 1 to 64 hours.
    lab_window_days:
        Window used for daily laboratory coverage. 1 to 31 days.
    min_window_hours:
        Encounters shorter than this are excluded from continuity indicators.
    temporal_pre_hours, temporal_post_hours:
        Events timed earlier than ``-temporal_pre_hours`` or later than
        ``length of stay + temporal_post_hours`` fail temporal conformance.
    late_minutes, retrospective_minutes, early_minutes:
        Thresholds for late, retrospective and pre-dated documentation.
    lab_slow_minutes:
        Threshold for slow laboratory result availability.
    coarse_time_minutes:
        Events whose recorded time resolution is coarser than this (for
        example dates without a time of day) are placed in windows by the
        midpoint of their recorded interval and are left out of hour-level
        continuity and duplicate checks.
    value_label_max_chars:
        Text values of documentation fields (not notes) of at most this many
        characters that contain a letter are treated as labels chosen from a
        list (structured) rather than free text when judging whether values
        are structured; numbers typed into text fields are not labels.
    group_by:
        Encounter columns that define the unit of benchmarking, for example
        ``("site_id",)``, ``("site_id", "period")`` or ``("period",)``.
    bootstrap:
        Number of encounter-level bootstrap replicates for confidence
        intervals (0 disables intervals).
    min_encounters:
        Groups with fewer encounters are flagged and excluded from variance
        partitioning.
    min_group_n:
        Minimum encounters per population group for equity indicators.
    ai_features:
        Concepts that define a model-ready encounter.
    model_ready_threshold:
        Share of ``ai_features`` that must be present in the window.
    """

    window_hours: int = 24
    lab_window_days: int = 3
    min_window_hours: float = 4.0
    temporal_pre_hours: float = 72.0
    temporal_post_hours: float = 24.0
    late_minutes: float = 60.0
    retrospective_minutes: float = 1440.0
    early_minutes: float = 5.0
    lab_slow_minutes: float = 120.0
    value_label_max_chars: int = 60
    coarse_time_minutes: float = 60.0
    group_by: Tuple[str, ...] = ("site_id",)
    bootstrap: int = 200
    ci_level: float = 0.95
    seed: int = 2026
    min_encounters: int = 30
    min_group_n: int = 30
    ai_features: Tuple[str, ...] = AI_FEATURES
    model_ready_threshold: float = 0.8
    stage_threshold: float = 0.6
    stage_min_assessable: float = 0.5
    max_chunks: Optional[int] = None
    verbose: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.group_by, str):
            self.group_by = (self.group_by,)
        self.group_by = tuple(self.group_by)
        self.ai_features = tuple(self.ai_features)
        if not 1 <= int(self.window_hours) <= 64:
            raise ValueError("window_hours must be between 1 and 64")
        if not 1 <= int(self.lab_window_days) <= 31:
            raise ValueError("lab_window_days must be between 1 and 31")
        unknown = [f for f in self.ai_features if f not in CONCEPT_KEYS]
        if unknown:
            raise ValueError(f"Unknown concepts in ai_features: {unknown}")
        if not 0 < self.ci_level < 1:
            raise ValueError("ci_level must be between 0 and 1")
        self.window_hours = int(self.window_hours)
        self.lab_window_days = int(self.lab_window_days)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["group_by"] = list(self.group_by)
        d["ai_features"] = list(self.ai_features)
        return d


def load_overrides(path: Union[str, Path, None]) -> Dict[str, Any]:
    """Load indicator thresholds, profiles and audit settings from JSON or YAML.

    Supported top-level keys::

        audit:       {window_hours: 24, group_by: [site_id, period], ...}
        indicators:  {TML02: {floor: 0.4, target: 0.02}, ...}
        profiles:    {my_profile: {description: ..., weights: {...}, gates: {...}}}
    """
    if path is None:
        return {}
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Reading YAML configuration requires PyYAML (pip install pyyaml)") from exc
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {p} must contain a mapping")
    allowed = {"audit", "indicators", "profiles"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration sections {sorted(unknown)}; allowed: {sorted(allowed)}")
    return data
