"""Canonical data model shared by every adapter and by the audit engine.

Every data source is translated into two tables:

* an **encounter table** with one row per encounter (an ICU stay, a hospital
  admission, a programme enrolment, ...), and
* an **event stream**: chunks of a long-format event table in which every row
  is one recorded data point (a heart rate, a lab result, a drug order, a
  diagnosis code, a free-text note, ...).

All times are expressed in hours relative to the start of the encounter, so
the engine never needs to know about date shifting, time zones or the time
representation used by the source system. Only ``encounter_id`` and
``domain`` are required in the event stream; every other column is optional
and indicators that depend on a missing column are reported as *not
assessable* instead of being scored as zero.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Controlled vocabularies
# ---------------------------------------------------------------------------

#: Clinical data domains. Adapters assign every event to exactly one domain.
DOMAINS = (
    "vital",
    "lab",
    "medication",     # orders / prescriptions / infusions documented as orders
    "med_admin",      # medication administration records
    "diagnosis",
    "procedure",
    "fluid",          # intake / output
    "assessment",     # structured nursing or clinical assessments
    "note",           # free-text notes
    "history",        # past history, home medication, allergies
    "microbiology",
    "transfer",       # admission, discharge, transfer events
    "careplan",
    "order",          # generic orders not covered above
    "other",
)
DOMAIN_INDEX = {d: i for i, d in enumerate(DOMAINS)}

#: How a data point reached the record.
#: ``device``: captured automatically from a monitor, pump or other device.
#: ``charted``: documented or validated by a member of staff.
#: ``interface``: received from another system (laboratory, pharmacy, ...).
#: ``order``: created by an order entry workflow.
STREAMS = ("device", "charted", "interface", "order", "unknown")
STREAM_INDEX = {s: i for i, s in enumerate(STREAMS)}

#: Normalised status values for events that carry a workflow status.
STATUSES = ("done", "not_done", "cancelled", "error", "in_progress", "unknown")

#: Code systems that count as standard, openly specified terminologies.
STANDARD_CODE_SYSTEMS = frozenset(
    {
        "loinc", "snomed", "icd9", "icd9cm", "icd10", "icd10cm", "icd10pcs",
        "icd10cn", "icd11", "rxnorm", "ndc", "atc", "cpt", "hcpcs", "omop",
        "ucum", "opcs4", "ichi",
    }
)
#: Proprietary or vendor-specific code systems (coded, but not standard).
VENDOR_CODE_SYSTEMS = frozenset({"hicl", "gsn", "vendor", "apache", "multum", "fdb"})

#: Sentinel stored in ``order_ref`` when the source states explicitly that an
#: administration has no linked order. ``NaN`` means "unknown".
NO_LINK = "__none__"

#: Domains for which a code is expected.
CODABLE_DOMAINS = ("diagnosis", "lab", "medication", "med_admin", "procedure")
#: Domains for which a timestamp is not structurally expected.
UNTIMED_DOMAINS = ("diagnosis", "history")

EVENT_COLUMNS: Dict[str, str] = {
    "encounter_id": "Identifier of the encounter the event belongs to (required).",
    "domain": f"Clinical domain, one of {', '.join(DOMAINS)} (required).",
    "variable": "Local variable name or item identifier as used by the source system.",
    "concept": "Key of a core clinical concept (see dhmaudit.concepts) or missing.",
    "code": "Code attached to the event by the source system.",
    "code_system": "Normalised code system key (loinc, snomed, icd10, rxnorm, local, ...).",
    "value_num": "Numeric value.",
    "value_text": "Text value.",
    "unit": "Unit as recorded by the source.",
    "unit_std": "1 if the unit is expressed in a coded unit system such as UCUM.",
    "unit_implied": "Unit implied by the data dictionary when the source does not record one per value "
                    "(used to interpret values, never counted as a recorded unit).",
    "t_event_h": "Time of the clinical event, hours since encounter start.",
    "t_entry_h": "Time the event was entered, stored, released or validated, hours since encounter start.",
    "t_update_h": "Time of the last update of the record, hours since encounter start.",
    "time_res_min": "Resolution of t_event_h in minutes (1 = minute, 60 = hour, 1440 = day).",
    "stream": f"Capture stream, one of {', '.join(STREAMS)}.",
    "user_id": "De-identified identifier of the person who documented the event.",
    "status": f"Workflow status, one of {', '.join(STATUSES)}.",
    "verified": "1 if the event was verified at the point of care (for example barcode scanning), 0 if not.",
    "order_ref": "Reference to the originating order, or the NO_LINK sentinel.",
    "source_table": "Name of the source table the event came from.",
}

ENCOUNTER_COLUMNS: Dict[str, str] = {
    "encounter_id": "Unique encounter identifier (required).",
    "site_id": "Organisation, hospital or facility identifier (required).",
    "patient_id": "Patient identifier.",
    "unit_id": "Ward, unit or department.",
    "period": "Calendar period label used for temporal comparisons.",
    "los_h": "Encounter length in hours.",
    "t0_clock_min": "Clock time of encounter start in minutes after midnight.",
    "age": "Age in years.",
    "sex": "Normalised sex (F, M, other).",
    "group": "Harmonised population group used for equity analyses.",
    "died": "1 if the patient died during the encounter, 0 if not.",
    "expected_risk": "Externally predicted probability of death, if available.",
}

_OPTIONAL_ENCOUNTER_NUMERIC = ("los_h", "t0_clock_min", "age", "died", "expected_risk")
_OPTIONAL_ENCOUNTER_TEXT = ("patient_id", "unit_id", "period", "sex", "group")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


class SchemaError(ValueError):
    """Raised when a table does not follow the canonical schema."""


def validate_encounters(encounters: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of an encounter table.

    Required columns are checked, optional columns are added when missing,
    numeric columns are coerced and ``sex`` is normalised.
    """
    if not isinstance(encounters, pd.DataFrame):
        raise SchemaError("encounters must be a pandas DataFrame")
    missing = [c for c in ("encounter_id", "site_id") if c not in encounters.columns]
    if missing:
        raise SchemaError(f"encounter table is missing required columns: {missing}")
    enc = encounters.copy()
    if enc["encounter_id"].isna().any():
        raise SchemaError("encounter_id contains missing values")
    if enc["encounter_id"].duplicated().any():
        dup = enc.loc[enc["encounter_id"].duplicated(), "encounter_id"].head(5).tolist()
        raise SchemaError(f"encounter_id is not unique, for example {dup}")
    enc["site_id"] = enc["site_id"].astype(str)
    for col in _OPTIONAL_ENCOUNTER_NUMERIC:
        if col not in enc.columns:
            enc[col] = np.nan
        enc[col] = pd.to_numeric(enc[col], errors="coerce").astype(float)
    for col in _OPTIONAL_ENCOUNTER_TEXT:
        if col not in enc.columns:
            enc[col] = np.nan
    enc["sex"] = normalise_sex(enc["sex"])
    enc["period"] = enc["period"].where(enc["period"].notna(), np.nan)
    enc.loc[enc["died"].notna() & ~enc["died"].isin([0.0, 1.0]), "died"] = np.nan
    return enc.reset_index(drop=True)


def validate_events(events: pd.DataFrame, raise_errors: bool = True) -> List[str]:
    """Check an event chunk against the canonical schema.

    Returns a list of human-readable issues. With ``raise_errors=True`` the
    first structural problem raises :class:`SchemaError`.
    """
    issues: List[str] = []
    for col in ("encounter_id", "domain"):
        if col not in events.columns:
            issues.append(f"missing required column '{col}'")
    if issues and raise_errors:
        raise SchemaError("; ".join(issues))
    if "domain" in events.columns:
        bad = set(pd.unique(events["domain"].dropna().astype(str))) - set(DOMAINS)
        if bad:
            issues.append(f"unknown domain values: {sorted(bad)[:10]}")
    if "stream" in events.columns:
        bad = set(pd.unique(events["stream"].dropna().astype(str))) - set(STREAMS)
        if bad:
            issues.append(f"unknown stream values: {sorted(bad)[:10]}")
    unknown_cols = set(events.columns) - set(EVENT_COLUMNS)
    if unknown_cols:
        issues.append(f"columns ignored by the engine: {sorted(unknown_cols)}")
    if raise_errors and any(i.startswith("unknown domain") or i.startswith("unknown stream") for i in issues):
        raise SchemaError("; ".join(issues))
    return issues


# ---------------------------------------------------------------------------
# Normalisation of common attributes
# ---------------------------------------------------------------------------

_SEX_MAP = {
    "f": "F", "female": "F", "woman": "F", "w": "F", "女": "F", "2": "F", "8532": "F",
    "m": "M", "male": "M", "man": "M", "男": "M", "1": "M", "8507": "M",
    "other": "other", "o": "other", "intersex": "other", "x": "other",
}


def normalise_sex(values: pd.Series) -> pd.Series:
    """Map heterogeneous sex/gender codes to ``F``, ``M``, ``other`` or missing."""
    s = pd.Series(values, copy=False)
    uniq = pd.unique(s.dropna())
    lookup = {u: _SEX_MAP.get(str(u).strip().lower().split(".")[0], np.nan) for u in uniq}
    return s.map(lookup).astype(object)


_GROUP_RULES = (
    (("unknown", "unable to obtain", "declined", "not reported", "not specified", "other/unknown", "unknown/other"), None),
    (("white", "caucasian", "portuguese", "european"), "White"),
    (("black", "african"), "Black"),
    (("hispanic", "latino", "latina", "latinx", "south american"), "Hispanic"),
    (("asian", "chinese", "indian", "japanese", "korean", "vietnamese", "filipino"), "Asian"),
    (("native", "indigenous", "aboriginal", "pacific islander", "alaska"), "Indigenous"),
    (("multiple", "multiracial", "mixed"), "Multiple"),
    (("other",), "Other"),
)


def harmonise_group(values: pd.Series) -> pd.Series:
    """Collapse free-text race/ethnicity labels into broad, comparable groups.

    The mapping is intentionally coarse. Users with richer local categories
    can pass their own ``group`` column to the encounter table instead.
    """
    s = pd.Series(values, copy=False)
    uniq = pd.unique(s.dropna())
    lookup: Dict[object, object] = {}
    for u in uniq:
        text = str(u).strip().lower()
        label: object = np.nan
        if text:
            for keys, target in _GROUP_RULES:
                if any(k in text for k in keys):
                    label = np.nan if target is None else target
                    break
            else:
                label = str(u).strip()
        lookup[u] = label
    return s.map(lookup).astype(object)


_CODE_SYSTEM_ALIASES = {
    "http://loinc.org": "loinc", "loinc": "loinc", "ln": "loinc",
    "http://snomed.info/sct": "snomed", "snomed": "snomed", "snomedct": "snomed", "sct": "snomed",
    "snomed ct": "snomed",
    "http://www.nlm.nih.gov/research/umls/rxnorm": "rxnorm", "rxnorm": "rxnorm", "rxnorm extension": "rxnorm",
    "http://hl7.org/fhir/sid/icd-10-cm": "icd10cm", "icd10cm": "icd10cm", "icd-10-cm": "icd10cm",
    "http://hl7.org/fhir/sid/icd-10": "icd10", "icd10": "icd10", "icd-10": "icd10",
    "http://hl7.org/fhir/sid/icd-10-pcs": "icd10pcs", "icd10pcs": "icd10pcs",
    "http://hl7.org/fhir/sid/icd-9-cm": "icd9cm", "icd9": "icd9cm", "icd9cm": "icd9cm", "icd-9-cm": "icd9cm",
    "icd10cn": "icd10cn", "icd-10-cn": "icd10cn", "icd11": "icd11",
    "http://hl7.org/fhir/sid/ndc": "ndc", "ndc": "ndc",
    "http://www.whocc.no/atc": "atc", "atc": "atc",
    "http://www.ama-assn.org/go/cpt": "cpt", "cpt": "cpt", "cpt4": "cpt",
    "hcpcs": "hcpcs", "https://www.cms.gov/medicare/coding/hcpcsreleasecodesets": "hcpcs",
    "http://unitsofmeasure.org": "ucum", "ucum": "ucum",
    "omop": "omop", "hicl": "hicl", "gsn": "gsn", "vendor": "vendor", "apache": "apache",
    "multum": "multum", "fdb": "fdb", "local": "local",
}


def normalise_code_system(value: object) -> Optional[str]:
    """Map a code system name or URI to a short canonical key."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower().rstrip("/")
    if not text:
        return None
    if text in _CODE_SYSTEM_ALIASES:
        return _CODE_SYSTEM_ALIASES[text]
    if "loinc" in text:
        return "loinc"
    if "snomed" in text:
        return "snomed"
    if "rxnorm" in text:
        return "rxnorm"
    if "icd-10-cm" in text or "icd10cm" in text:
        return "icd10cm"
    if "icd-10" in text or "icd10" in text:
        return "icd10"
    if "icd-9" in text or "icd9" in text:
        return "icd9cm"
    if "atc" in text:
        return "atc"
    return "local"


_ICD10_RE = re.compile(r"^[A-Z][0-9][0-9A-Z](\.?[0-9A-Z]{0,4})?")
_ICD9_RE = re.compile(r"^(\d{3}(\.?\d{0,2})?|V\d{2}(\.?\d{0,2})?|E\d{3}(\.?\d)?)$")


def detect_icd_system(codes: pd.Series, chinese_extension: bool = False) -> pd.Series:
    """Classify ICD code strings as ICD-9-CM or ICD-10 (or ``local``).

    Codes such as ``J18.900`` or ``A41.900x001`` (Chinese national clinical
    extension) are recognised as ICD-10. Pass ``chinese_extension=True`` to
    label them ``icd10cn``.
    """
    s = pd.Series(codes, copy=False)
    uniq = pd.unique(s.dropna())
    lookup = {}
    for u in uniq:
        text = str(u).strip().upper()
        if not text:
            lookup[u] = np.nan
        elif _ICD9_RE.match(text):
            lookup[u] = "icd9cm"
        elif _ICD10_RE.match(text):
            lookup[u] = "icd10cn" if chinese_extension else "icd10"
        else:
            lookup[u] = "local"
    return s.map(lookup).astype(object)


def first_code(values: pd.Series, sep: str = ",") -> pd.Series:
    """Return the first non-empty element of delimited code lists."""
    s = pd.Series(values, copy=False)
    out = s.astype(str).str.split(sep).str[0].str.strip()
    return out.where(s.notna() & (out != ""), np.nan)


def ensure_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Add missing columns filled with NaN (in place) and return the frame."""
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
    return df
