"""Fitness-for-purpose profiles.

The same data can be fit for one use and unfit for another. A profile states
which indicators matter for an intended use, how much each one weighs and
which minimum scores (gates) must be met before the data are judged ready.
Profiles produce a weighted score, the share of the profile weight that could
actually be assessed with the available data, and a verdict:

* ``ready``: score at least ``ready_threshold`` and all gates met,
* ``conditional``: score at least ``conditional_threshold`` and all gates met,
* ``not ready``: otherwise,
* ``insufficient evidence``: less than ``min_assessable_weight`` of the
  profile weight could be assessed.

Users can define their own profiles in a configuration file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

from .indicators import CATALOGUE_BY_ID


@dataclass(frozen=True)
class Profile:
    name: str
    title: str
    description: str
    weights: Mapping[str, float]
    gates: Mapping[str, float] = field(default_factory=dict)
    ready_threshold: float = 0.75
    conditional_threshold: float = 0.5
    min_assessable_weight: float = 0.6

    def __post_init__(self) -> None:
        unknown = [k for k in list(self.weights) + list(self.gates) if k not in CATALOGUE_BY_ID]
        if unknown:
            raise ValueError(f"Profile {self.name}: unknown indicators {unknown}")
        descriptive = [k for k in self.weights if not CATALOGUE_BY_ID[k].scored]
        if descriptive:
            raise ValueError(f"Profile {self.name}: descriptive indicators cannot be weighted: {descriptive}")


def _general_weights() -> Dict[str, float]:
    return {i.id: 1.0 for i in CATALOGUE_BY_ID.values() if i.scored}


BUILTIN_PROFILES: Dict[str, Profile] = {
    p.name: p
    for p in (
        Profile(
            "general", "General digital data maturity",
            "Equal weight on every scored indicator. Use for benchmarking and longitudinal monitoring.",
            _general_weights(),
        ),
        Profile(
            "ai_risk_prediction", "Clinical risk prediction models",
            "Developing, validating or deploying prediction models that use early encounter data.",
            {"AIR01": 3, "CMP01": 2, "CMP02": 2, "CMP04": 3, "PLS01": 2, "CNF01": 1, "CNF02": 1, "AIR02": 1,
             "CNF05": 1, "PLS02": 1, "CNT01": 1, "EQT01": 1, "EQT02": 1, "PLS03": 1},
            gates={"CMP04": 0.8, "AIR01": 0.3, "PLS01": 0.5},
        ),
        Profile(
            "early_warning", "Continuous deterioration monitoring",
            "Early warning scores and real-time alerting that depend on frequent, timely vital signs.",
            {"CNT01": 3, "CNT02": 3, "CMP01": 2, "TML02": 2, "TML03": 1, "AUT01": 2, "AUT02": 1, "PLS01": 1,
             "AIR02": 1, "CNF02": 1},
            gates={"CNT01": 0.5, "CMP01": 0.6},
        ),
        Profile(
            "medication_safety", "Medication safety and pharmacovigilance",
            "Medication error surveillance, adverse drug event detection and closed-loop medication audits.",
            {"AUT05": 3, "AUT06": 3, "AUT07": 2, "CMP06": 2, "STD02": 1, "TML02": 1, "CNF03": 1, "STD01": 1},
            gates={"CMP06": 0.5},
        ),
        Profile(
            "interoperability_exchange", "Data exchange and interoperability",
            "Sharing data through FHIR APIs, common data models, registries and federated networks.",
            {"STD02": 3, "STD01": 2, "STD03": 2, "CNF04": 2, "CNF05": 2, "STD04": 1, "PLS02": 1, "AIR02": 1,
             "CNF01": 1, "CNF03": 1},
            gates={"STD02": 0.3},
        ),
        Profile(
            "quality_registry", "Quality reporting and research registries",
            "Secondary use for quality indicators, audits, registries and observational research.",
            {"CMP03": 2, "CMP04": 2, "CMP05": 2, "CMP07": 1, "CNF01": 1, "CNF02": 1, "CNF03": 1, "PLS01": 2,
             "PLS03": 1, "STD01": 1, "STD02": 1},
            gates={"CMP04": 0.6, "CMP05": 0.5},
        ),
        Profile(
            "essential_foundations", "Essential digital foundations",
            "Minimum digital foundations for resource-limited settings: basic completeness, plausibility, "
            "coding and timely entry.",
            {"CMP01": 2, "CMP03": 2, "CMP04": 2, "CMP05": 1, "PLS01": 2, "CNF02": 1, "CNF03": 1, "TML03": 1},
            ready_threshold=0.7,
        ),
    )
}


def profile_from_dict(name: str, spec: Mapping[str, object]) -> Profile:
    """Build a profile from a configuration mapping."""
    return Profile(
        name=name,
        title=str(spec.get("title", name)),
        description=str(spec.get("description", "")),
        weights={str(k): float(v) for k, v in dict(spec.get("weights", {})).items()},
        gates={str(k): float(v) for k, v in dict(spec.get("gates", {}) or {}).items()},
        ready_threshold=float(spec.get("ready_threshold", 0.75)),
        conditional_threshold=float(spec.get("conditional_threshold", 0.5)),
        min_assessable_weight=float(spec.get("min_assessable_weight", 0.6)),
    )


def resolve_profiles(custom: Optional[Mapping[str, Mapping[str, object]]] = None) -> Dict[str, Profile]:
    """Built-in profiles plus user-defined ones (user definitions win)."""
    profiles = dict(BUILTIN_PROFILES)
    for name, spec in (custom or {}).items():
        profiles[name] = profile_from_dict(name, spec)
    return profiles
