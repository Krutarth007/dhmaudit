"""dhmaudit: data-derived digital health maturity audit.

Measure the digital maturity of health care organisations, units and data
platforms directly from the data their systems produce: completeness,
conformance, plausibility, standardisation, timeliness, continuity,
automation, AI readiness, equity and documentation workload, summarised as
transparent indicators, cumulative maturity stages and fitness-for-purpose
verdicts.

Quick start
-----------
>>> import dhmaudit
>>> source = dhmaudit.open_source("eicu", "path/to/eicu-2.0")
>>> result = dhmaudit.audit(source, window_hours=24)
>>> result.stages
>>> result.save("eicu_audit", cards=True)
"""

from ._version import CATALOGUE_VERSION, __version__
from .adapters import (
    CanonicalSource, DataSource, DHIS2Adapter, EICUAdapter, FHIRAdapter, FrameSource, GenericAdapter,
    MimicIVAdapter, OMOPAdapter, TableAdapter, ZigongAdapter, available_adapters, export_canonical, get_adapter,
    make_events, open_source,
)
from .audit import MaturityAudit, audit
from .concepts import CONCEPTS, Concept, match_label
from .config import AuditConfig
from .federated import combine_federated, load_federated, network_position, save_federated, to_federated
from .indicators import CATALOGUE, DIMENSIONS, STAGE_LABELS, Indicator, catalogue_frame, with_overrides
from .outcomes import maturity_outcome_association, quintuple_panel
from .perturb import DEFECTS, Defect, PerturbedSource, responsiveness
from .profiles import BUILTIN_PROFILES, Profile, profile_from_dict
from .results import AuditResult
from .schema import DOMAINS, ENCOUNTER_COLUMNS, EVENT_COLUMNS, STREAMS
from .synthetic import SyntheticSource, make_synthetic

__all__ = [
    "__version__", "CATALOGUE_VERSION",
    "MaturityAudit", "audit", "AuditResult", "AuditConfig",
    "CATALOGUE", "DIMENSIONS", "STAGE_LABELS", "Indicator", "catalogue_frame", "with_overrides",
    "BUILTIN_PROFILES", "Profile", "profile_from_dict",
    "CONCEPTS", "Concept", "match_label",
    "DataSource", "TableAdapter", "make_events", "open_source", "get_adapter", "available_adapters",
    "MimicIVAdapter", "EICUAdapter", "ZigongAdapter", "OMOPAdapter", "FHIRAdapter", "DHIS2Adapter",
    "GenericAdapter", "FrameSource", "CanonicalSource", "export_canonical",
    "to_federated", "save_federated", "load_federated", "combine_federated", "network_position",
    "DEFECTS", "Defect", "PerturbedSource", "responsiveness",
    "quintuple_panel", "maturity_outcome_association",
    "SyntheticSource", "make_synthetic",
    "DOMAINS", "STREAMS", "EVENT_COLUMNS", "ENCOUNTER_COLUMNS",
]
