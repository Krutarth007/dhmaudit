"""Data source adapters and the adapter registry.

Third-party packages can register additional adapters through the
``dhmaudit.adapters`` entry point group, for example in ``pyproject.toml``::

    [project.entry-points."dhmaudit.adapters"]
    my-ehr = "my_package.adapter:MyEHRAdapter"
"""

from __future__ import annotations

import logging
from typing import Dict, Type

from .base import DataSource, TableAdapter, make_events
from .dhis2 import DHIS2Adapter
from .eicu import EICUAdapter
from .fhir import FHIRAdapter
from .generic import CanonicalSource, FrameSource, GenericAdapter, export_canonical
from .mimic_iv import MimicIVAdapter
from .omop import OMOPAdapter
from .zigong import ZigongAdapter

log = logging.getLogger("dhmaudit")

_BUILTIN: Dict[str, Type[DataSource]] = {
    "mimic-iv": MimicIVAdapter,
    "eicu": EICUAdapter,
    "zigong": ZigongAdapter,
    "omop": OMOPAdapter,
    "fhir": FHIRAdapter,
    "dhis2": DHIS2Adapter,
    "canonical": CanonicalSource,
}
_ALIASES = {"mimic": "mimic-iv", "mimiciv": "mimic-iv", "mimic4": "mimic-iv", "eicu-crd": "eicu",
            "omop-cdm": "omop", "fhir-r4": "fhir"}


def _entry_points() -> Dict[str, Type[DataSource]]:
    found: Dict[str, Type[DataSource]] = {}
    try:
        from importlib.metadata import entry_points

        eps = entry_points()
        group = eps.select(group="dhmaudit.adapters") if hasattr(eps, "select") else eps.get("dhmaudit.adapters", [])
        for ep in group:
            try:
                found[ep.name] = ep.load()
            except Exception as exc:  # a broken plug-in must not break the package
                log.warning("Could not load adapter plug-in %s: %s", ep.name, exc)
    except Exception:  # pragma: no cover
        pass
    return found


def available_adapters() -> Dict[str, Type[DataSource]]:
    """All registered adapters (built-in and plug-ins), keyed by name."""
    return {**_BUILTIN, **_entry_points()}


def get_adapter(name: str) -> Type[DataSource]:
    """Look up an adapter class by registry name."""
    key = _ALIASES.get(name.lower(), name.lower())
    registry = available_adapters()
    if key not in registry:
        raise KeyError(f"Unknown adapter '{name}'. Available: {sorted(registry)}")
    return registry[key]


def open_source(name: str, path, **kwargs) -> DataSource:
    """Instantiate an adapter by name, for example ``open_source("eicu", folder)``."""
    return get_adapter(name)(path, **kwargs)


__all__ = [
    "DataSource", "TableAdapter", "make_events", "MimicIVAdapter", "EICUAdapter", "ZigongAdapter", "OMOPAdapter",
    "FHIRAdapter", "DHIS2Adapter", "GenericAdapter", "FrameSource", "CanonicalSource", "export_canonical",
    "available_adapters", "get_adapter", "open_source",
]
