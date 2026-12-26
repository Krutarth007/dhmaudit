"""The indicator catalogue.

Every indicator is computed from routinely collected data. Most indicators
are defined per encounter and summarised per group (site, period, unit) as an
encounter-weighted mean, which makes encounters the unit of resampling for
confidence intervals and the unit of analysis for variance partitioning. A few
indicators can only be defined for a group as a whole (unit consistency,
latency quantiles, equity gaps).

Each indicator carries:

* a **dimension** (completeness, conformance, plausibility, standardisation,
  timeliness, continuity, automation, AI readiness, equity, workforce),
* a **maturity stage** (2 = foundational capture, 3 = standardised and
  interoperable, 4 = optimised processes, 5 = AI-ready and equitable; 0 =
  descriptive only),
* a **direction** and transparent **floor** and **target** values that map
  the observed value linearly onto a 0 to 1 score, and
* the reason it may be *not assessable* for a given source.

Thresholds can be overridden per run (see :func:`with_overrides`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .accumulate import LATENCY_EDGES, EncounterStats
from .config import AuditConfig
from .schema import DOMAIN_INDEX

STAGE_LABELS = {
    0: "Descriptive",
    1: "Data captured",
    2: "Foundational capture",
    3: "Standardised and interoperable",
    4: "Optimised processes",
    5: "AI-ready and equitable",
}

DIMENSIONS = (
    "completeness", "conformance", "plausibility", "standardisation", "timeliness", "continuity", "automation",
    "ai_readiness", "equity", "workforce",
)


@dataclass(frozen=True)
class Indicator:
    id: str
    key: str
    name: str
    dimension: str
    stage: int
    category: str
    direction: int
    floor: float
    target: float
    scored: bool
    level: str
    unit: str
    description: str
    na_reason: str
    numerator: Optional[str] = None
    denominator: Optional[str] = None

    def score(self, value: float) -> float:
        """Linear score between ``floor`` (0) and ``target`` (1)."""
        if not self.scored or value is None or not np.isfinite(value):
            return float("nan")
        span = self.target - self.floor
        if span == 0:
            return float(value >= self.target) if self.direction > 0 else float(value <= self.target)
        return float(np.clip((value - self.floor) / span, 0.0, 1.0))


def _i(id_, key, name, dimension, stage, category, direction, floor, target, unit, description, na_reason,
       level="encounter", scored=True, num=None, den=None) -> Indicator:
    return Indicator(id_, key, name, dimension, stage, category, direction, floor, target, scored and stage > 0,
                     level, unit, description, na_reason, num, den)


CATALOGUE: Tuple[Indicator, ...] = (
    # completeness ------------------------------------------------------------------------------------------
    _i("CMP01", "core_vital_presence", "Core vital signs present", "completeness", 2, "completeness", 1, 0.4, 1.0,
       "proportion", "Share of core vital signs (heart rate, respiratory rate, SpO2, systolic blood pressure, "
       "temperature) recorded at least once in the observation window.",
       "No vital sign data mapped to core concepts."),
    _i("CMP02", "core_lab_presence", "Core laboratory tests present", "completeness", 2, "completeness", 1, 0.2, 0.9,
       "proportion", "Share of core laboratory tests (creatinine, sodium, potassium, haemoglobin, white cells, "
       "platelets, glucose) resulted at least once in the observation window.",
       "No laboratory data mapped to core concepts."),
    _i("CMP03", "demographic_completeness", "Demographics recorded", "completeness", 2, "completeness", 1, 0.8, 1.0,
       "proportion", "Mean of age recorded and sex recorded.", "Encounter table has no age or sex."),
    _i("CMP04", "outcome_completeness", "Outcome recorded", "completeness", 2, "completeness", 1, 0.8, 1.0,
       "proportion", "Share of encounters with a recorded vital status at the end of the encounter.",
       "Source does not record outcomes."),
    _i("CMP05", "diagnosis_coding_presence", "Classified diagnosis present", "completeness", 2, "completeness", 1,
       0.5, 0.98, "proportion", "Share of encounters with at least one diagnosis coded in a standard "
       "classification (ICD, SNOMED CT).", "No diagnosis data."),
    _i("CMP06", "medication_record_presence", "Medication record present", "completeness", 2, "completeness", 1,
       0.5, 0.95, "proportion", "Share of encounters with at least one medication order or administration.",
       "No medication data."),
    _i("CMP07", "domain_breadth", "Breadth of documented domains", "completeness", 2, "completeness", 1, 0.4, 0.9,
       "proportion", "Share of six key domains (vital signs, laboratory, medication, diagnosis, fluid balance, "
       "assessment or notes) documented for the encounter.", "No events."),
    # conformance -------------------------------------------------------------------------------------------
    _i("CNF01", "numeric_value_conformance", "Numeric values conform", "conformance", 2, "conformance", 1, 0.9, 1.0,
       "proportion", "Share of measurements of numeric core concepts that carry a parseable numeric value.",
       "No measurements mapped to core concepts.", num="n_numok", den="n_numexp"),
    _i("CNF02", "temporal_conformance", "Timestamps within encounter", "conformance", 2, "conformance", 1, 0.95, 1.0,
       "proportion", "Share of timed events that fall inside the encounter (with configurable tolerance).",
       "No timed events or no encounter length.", num="n_tbound", den="n_tcheck"),
    _i("CNF03", "timestamp_completeness", "Events carry a timestamp", "conformance", 2, "conformance", 1, 0.8, 1.0,
       "proportion", "Share of events that are expected to be timed (all domains except diagnoses and history) "
       "and carry a timestamp.", "No events.", num="n_timeable_timed", den="n_timeable"),
    _i("CNF04", "lab_unit_completeness", "Laboratory units recorded", "conformance", 3, "conformance", 1, 0.7, 1.0,
       "proportion", "Share of laboratory results that carry a unit.", "No laboratory results.",
       num="n_labunit", den="n_labev"),
    _i("CNF05", "lab_unit_consistency", "Laboratory units consistent", "conformance", 3, "conformance", 1, 0.8, 1.0,
       "proportion", "Share of core laboratory results reported in the dominant unit of that test in the group.",
       "No core laboratory results with units.", level="group"),
    # plausibility ------------------------------------------------------------------------------------------
    _i("PLS01", "value_plausibility", "Values physiologically plausible", "plausibility", 2, "plausibility", 1, 0.95,
       1.0, "proportion", "Share of numeric core-concept values inside broad physiological limits after unit "
       "conversion.", "No numeric values of core concepts.", num="n_plok", den="n_plchk"),
    _i("PLS02", "unit_ambiguity", "Values implausible unless unit differs", "plausibility", 3, "plausibility", -1,
       0.05, 0.0, "proportion", "Share of values that are implausible in the canonical unit, have no recognised "
       "unit, but are plausible in an alternative unit (a unit-mapping defect).",
       "No numeric values of core concepts.", num="n_plamb", den="n_plchk"),
    _i("PLS03", "duplicate_records", "Duplicate records", "plausibility", 2, "plausibility", -1, 0.05, 0.0,
       "proportion", "Share of timed, valued events (timed to the hour or better) that exactly duplicate another "
       "event (same encounter, variable, time and value).",
       "No valued events timed to the hour or better.", num="n_dup", den="n_dupchk"),
    # standardisation -----------------------------------------------------------------------------------------
    _i("STD01", "coded_entry_share", "Entries coded", "standardisation", 3, "conformance", 1, 0.5, 1.0, "proportion",
       "Share of diagnosis, laboratory, medication and procedure entries that carry any code.",
       "No codable entries.", num="n_coded", den="n_codable"),
    _i("STD02", "standard_terminology_share", "Standard terminology used", "standardisation", 3, "conformance", 1,
       0.2, 0.9, "proportion", "Share of codable entries coded in a standard terminology (LOINC, SNOMED CT, "
       "ICD, RxNorm, NDC, ATC, OMOP standard concepts).", "No codable entries.", num="n_stdcode", den="n_codable"),
    _i("STD03", "recognised_unit_share", "Units in recognised notation", "standardisation", 3, "conformance", 1, 0.7,
       1.0, "proportion", "Share of laboratory units that are recognised unit spellings or coded in UCUM.",
       "No laboratory results with units.", num="n_labunit_rec", den="n_labunit"),
    _i("STD04", "structured_value_share", "Values structured", "standardisation", 3, "conformance", 1, 0.5, 0.95,
       "proportion", "Share of valued entries recorded as numbers, codes or short labels (as chosen from a "
       "list) rather than notes or longer free text.", "No values.",
       num="n_struct", den="n_val"),
    _i("STD05", "label_synonyms", "Local labels per core concept", "standardisation", 0, "conformance", -1, 4, 1,
       "count", "Mean number of distinct local variable labels mapped to the same core concept.",
       "No core concepts mapped.", level="group"),
    # timeliness ----------------------------------------------------------------------------------------------
    _i("TML01", "documentation_latency_median", "Median documentation delay", "timeliness", 0, "timeliness", -1,
       120, 5, "minutes", "Median time from the clinical event to its entry for staff-documented events.",
       "Source has no entry or storage timestamps.", level="group"),
    _i("TML02", "late_documentation", "Documentation entered late", "timeliness", 4, "timeliness", -1, 0.5, 0.05,
       "proportion", "Share of staff-documented events entered more than the late threshold (default 60 min) "
       "after the event.", "Source has no entry or storage timestamps.", num="n_doc_late", den="n_doc_entry"),
    _i("TML03", "retrospective_documentation", "Retrospective documentation", "timeliness", 4, "timeliness", -1, 0.1,
       0.0, "proportion", "Share of staff-documented events entered more than 24 h after the event.",
       "Source has no entry or storage timestamps.", num="n_doc_retro", den="n_doc_entry"),
    _i("TML04", "predated_documentation", "Documentation entered before event", "timeliness", 4, "timeliness", -1,
       0.1, 0.0, "proportion", "Share of staff-documented events whose entry time precedes the event time.",
       "Source has no entry or storage timestamps.", num="n_doc_early", den="n_doc_entry"),
    _i("TML05", "lab_latency_median", "Median laboratory result delay", "timeliness", 0, "timeliness", -1, 240, 30,
       "minutes", "Median time from specimen or result time to result availability for interfaced laboratory "
       "results.", "Source has no result availability timestamps.", level="group"),
    _i("TML06", "slow_lab_results", "Slow laboratory results", "timeliness", 4, "timeliness", -1, 0.6, 0.1,
       "proportion", "Share of interfaced laboratory results available later than the slow threshold "
       "(default 120 min).", "Source has no result availability timestamps.", num="n_lab_slow", den="n_lab_entry"),
    _i("TML07", "post_entry_revision", "Entries revised after entry", "timeliness", 0, "timeliness", -1, 0.2, 0.0,
       "proportion", "Share of entries updated after first entry.", "Source has no update timestamps.",
       num="n_updated", den="n_updknown"),
    # continuity ----------------------------------------------------------------------------------------------
    _i("CNT01", "vital_hourly_coverage", "Hourly vital sign coverage", "continuity", 4, "completeness", 1, 0.3, 0.95,
       "proportion", "Mean share of hours in the window in which each core vital sign was recorded.",
       "No vital signs mapped to core concepts and timed to the hour or better."),
    _i("CNT02", "longest_vital_gap", "Longest vital sign gap", "continuity", 4, "completeness", -1, 8, 1, "hours",
       "Longest run of hours in the window without any core vital sign.",
       "No vital signs mapped to core concepts and timed to the hour or better."),
    _i("CNT03", "vital_density", "Vital sign observations per hour", "continuity", 0, "completeness", 1, 1, 12,
       "per hour", "Core vital sign observations per hour in the window.", "No timed vital signs."),
    _i("CNT04", "lab_daily_coverage", "Daily laboratory coverage", "continuity", 4, "completeness", 1, 0.4, 1.0,
       "proportion", "Share of days in the laboratory window with at least one core laboratory result.",
       "No timed laboratory results."),
    # automation ----------------------------------------------------------------------------------------------
    _i("AUT01", "device_capture", "Vital signs captured from devices", "automation", 4, "process", 1, 0.0, 0.8,
       "proportion", "Share of vital sign records captured automatically from devices.",
       "Source does not distinguish device capture from manual documentation.", num="n_vdevice", den="n_vstream"),
    _i("AUT02", "digit_heaping", "Terminal digit preference", "automation", 4, "process", -1, 0.5, 0.05, "index",
       "Excess share of integer vital sign values ending in 0 or 5 (0 = none, 1 = all), a signature of manual "
       "transcription.", "No integer-valued vital signs."),
    _i("AUT03", "on_the_hour", "Vital signs timed on the hour", "automation", 0, "process", -1, 0.8, 0.1,
       "proportion", "Share of staff-documented core vital signs timed exactly on the hour (clock time), a "
       "signature of rounded manual timestamps.",
       "No clock time available."),
    _i("AUT04", "redundant_capture", "Device values re-documented", "workforce", 0, "process", -1, 0.8, 0.0,
       "proportion", "Share of device-captured vital sign hours in which the same vital sign was also documented "
       "by staff.", "Source has no device stream."),
    _i("AUT05", "barcode_verification", "Administrations verified by scanning", "automation", 4, "process", 1, 0.5,
       0.98, "proportion", "Share of medication administrations verified at the point of care (barcode scanning).",
       "Source does not record point-of-care verification.", num="n_admin_ver", den="n_admin_vknown"),
    _i("AUT06", "order_linked_administration", "Administrations linked to orders", "automation", 4, "process", 1,
       0.5, 0.98, "proportion", "Share of medication administrations linked to an electronic order.",
       "Source does not record order links.", num="n_admin_order", den="n_admin_oknown"),
    _i("AUT07", "administration_status", "Administration status documented", "automation", 4, "process", 1, 0.7, 1.0,
       "proportion", "Share of medication administrations with a documented status (given, held, refused, ...).",
       "Source does not record administration status.", num="n_admin_status", den="n_admin_sknown"),
    # AI readiness --------------------------------------------------------------------------------------------
    _i("AIR01", "model_ready_encounters", "Model-ready encounters", "ai_readiness", 5, "completeness", 1, 0.2, 0.9,
       "proportion", "Share of encounters with at least 80% of the model feature set in the window and a "
       "recorded outcome.", "No mapped features or no outcomes."),
    _i("AIR02", "fine_time_resolution", "Sub-hourly time resolution", "ai_readiness", 5, "conformance", 1, 0.5, 1.0,
       "proportion", "Share of events timed to the hour or better.", "Source does not report time resolution.",
       num="n_fine", den="n_reskn"),
    _i("AIR03", "feature_availability", "Model features available", "ai_readiness", 0, "completeness", 1, 0.4, 1.0,
       "proportion", "Mean share of the model feature set recorded in the window.", "No mapped features."),
    _i("AIR04", "external_risk_score", "External severity score available", "ai_readiness", 0, "completeness", 1,
       0.5, 1.0, "proportion", "Share of encounters with an externally computed risk score.",
       "No external risk score."),
    # equity --------------------------------------------------------------------------------------------------
    _i("EQT01", "sex_completeness_gap", "Completeness gap by sex", "equity", 5, "completeness", -1, 0.1, 0.0,
       "absolute difference", "Absolute difference between women and men in core data completeness "
       "(mean of core vital and core laboratory presence).", "Sex not recorded or groups too small.",
       level="group"),
    _i("EQT02", "group_completeness_gap", "Completeness gap across population groups", "equity", 5, "completeness",
       -1, 0.15, 0.0, "absolute difference", "Largest difference in core data completeness between population "
       "groups with enough encounters.", "Population group not recorded or groups too small.", level="group"),
    _i("EQT03", "lab_intensity_ratio", "Laboratory intensity ratio across groups", "equity", 0, "completeness", 1,
       0.5, 1.0, "ratio", "Lowest divided by highest group mean of core laboratory results per patient-day.",
       "Population group not recorded or groups too small.", level="group"),
    # workforce -----------------------------------------------------------------------------------------------
    _i("WRK01", "charted_entries_per_day", "Staff-documented entries per patient-day", "workforce", 0, "process", -1,
       2000, 200, "per patient-day", "Events documented by staff per patient-day.",
       "Source does not identify staff documentation or encounter length."),
    _i("WRK02", "documenters_per_day", "Documenting staff per patient-day", "workforce", 0, "process", -1, 30, 5,
       "per patient-day", "Distinct documenting users per patient-day.", "Source has no user identifiers."),
)

CATALOGUE_BY_ID: Dict[str, Indicator] = {ind.id: ind for ind in CATALOGUE}

#: Indicators whose numerator is a capability some sources cannot record at all
#: (for example a device stream). If no encounter in the whole source has a
#: non-zero numerator the indicator is reported as not assessable.
CAPABILITY_NUMERATORS = frozenset({"AUT01"})


def with_overrides(overrides: Optional[Mapping[str, Mapping[str, object]]]) -> Tuple[Indicator, ...]:
    """Return the catalogue with user-supplied field overrides applied.

    Example: ``with_overrides({"TML02": {"floor": 0.4, "target": 0.02}})``.
    """
    if not overrides:
        return CATALOGUE
    allowed = {"floor", "target", "scored", "stage", "direction", "name"}
    out = []
    for ind in CATALOGUE:
        change = dict(overrides.get(ind.id, {}) or overrides.get(ind.key, {}) or {})
        bad = set(change) - allowed
        if bad:
            raise ValueError(f"Cannot override {sorted(bad)} of {ind.id}; allowed: {sorted(allowed)}")
        out.append(replace(ind, **change) if change else ind)
    unknown = set(overrides) - {i.id for i in CATALOGUE} - {i.key for i in CATALOGUE}
    if unknown:
        raise ValueError(f"Unknown indicators in overrides: {sorted(unknown)}")
    return tuple(out)


def catalogue_frame(catalogue: Iterable[Indicator] = CATALOGUE) -> pd.DataFrame:
    """The catalogue as a table (for documentation, reports and audits)."""
    return pd.DataFrame(
        [
            {
                "id": i.id, "key": i.key, "name": i.name, "dimension": i.dimension, "stage": i.stage,
                "stage_label": STAGE_LABELS[i.stage], "category": i.category,
                "direction": "higher is better" if i.direction > 0 else "lower is better", "floor": i.floor,
                "target": i.target, "scored": i.scored, "level": i.level, "unit": i.unit,
                "description": i.description, "not_assessable_when": i.na_reason,
            }
            for i in catalogue
        ]
    )


# ---------------------------------------------------------------------------
# Encounter-level values
# ---------------------------------------------------------------------------


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(num.shape, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def encounter_values(stats: EncounterStats, enc: pd.DataFrame, catalogue: Iterable[Indicator]) -> pd.DataFrame:
    """Per-encounter values of all encounter-level indicators."""
    c, d = stats.counters, stats.derived
    dom = stats.domain_counts
    n = len(enc)
    D = DOMAIN_INDEX
    has = lambda name: dom[:, D[name]] > 0  # noqa: E731
    age = enc["age"].to_numpy(dtype=float)
    sex = enc["sex"]
    breadth = np.column_stack([
        has("vital"), has("lab"), has("medication") | has("med_admin"), has("diagnosis"), has("fluid"),
        has("assessment") | has("note"),
    ]).mean(1)
    any_dx = has("diagnosis")
    any_events = c["n_events"] > 0
    digit = _ratio(c["n_digit05"], c["n_digit"])
    values: Dict[str, np.ndarray] = {
        "CMP01": d["core_vital_presence"],
        "CMP02": d["core_lab_presence"],
        "CMP03": (np.isfinite(age).astype(float) + sex.notna().to_numpy().astype(float)) / 2.0,
        "CMP04": enc["died"].notna().to_numpy().astype(float),
        "CMP05": (c["n_dxcoded"] > 0).astype(float),
        "CMP06": (has("medication") | has("med_admin")).astype(float),
        "CMP07": np.where(any_events, breadth, 0.0),
        "AUT02": np.where(np.isfinite(digit), np.clip((digit - 0.2) / 0.8, 0, 1), np.nan),
        "AUT03": _ratio(c["n_onhour"], c["n_clock"]),
        "AUT04": d["redundant_capture"],
        "CNT01": d["vital_hourly_coverage"],
        "CNT02": d["longest_vital_gap_h"],
        "CNT03": d["vital_density_per_h"],
        "CNT04": d["lab_daily_coverage"],
        "AIR01": d["model_ready"],
        "AIR03": d["feature_availability"],
        "AIR04": enc["expected_risk"].notna().to_numpy().astype(float),
        "WRK01": _ratio(c["n_charted"], d["los_days"]),
        "WRK02": _ratio(d["n_users"], d["los_days"]),
    }
    if not any_dx.any():
        values["CMP05"] = np.full(n, np.nan)
    if not (c["n_charted"] > 0).any():
        values["WRK01"] = np.full(n, np.nan)
    if not (has("medication") | has("med_admin")).any():
        values["CMP06"] = np.full(n, np.nan)
    if enc["died"].notna().sum() == 0:
        values["CMP04"] = np.full(n, np.nan)
    if not np.isfinite(age).any() and enc["sex"].notna().sum() == 0:
        values["CMP03"] = np.full(n, np.nan)
    if enc["expected_risk"].notna().sum() == 0:
        values["AIR04"] = np.full(n, np.nan)
    if stats.total_events == 0 or not (c["n_vwin"] > 0).any():
        for key in ("CMP01", "CNT01", "CNT02", "CNT03"):
            values[key] = np.full(n, np.nan)
    if not (c["n_lab_core"] > 0).any():
        values["CMP02"] = np.full(n, np.nan)
        values["CNT04"] = np.full(n, np.nan)
    if not (values["AIR03"] > 0).any():
        values["AIR01"] = np.full(n, np.nan)
        values["AIR03"] = np.full(n, np.nan)
    out = {}
    for ind in catalogue:
        if ind.level != "encounter":
            continue
        if ind.numerator is not None:
            if ind.id in CAPABILITY_NUMERATORS and not (c[ind.numerator] > 0).any():
                # the source never records this capability, so a zero is not evidence of its absence
                out[ind.id] = np.full(n, np.nan)
            else:
                out[ind.id] = _ratio(c[ind.numerator], c[ind.denominator])
        else:
            out[ind.id] = values[ind.id]
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Group-level values
# ---------------------------------------------------------------------------


def histogram_quantile(hist: np.ndarray, q: float) -> float:
    """Approximate quantile (minutes) from a latency histogram."""
    total = hist.sum()
    if total <= 0:
        return float("nan")
    cum = np.cumsum(hist)
    target = q * total
    b = int(np.searchsorted(cum, target))
    lo, hi = LATENCY_EDGES[b], LATENCY_EDGES[b + 1]
    if not np.isfinite(lo):
        return float(hi)
    if not np.isfinite(hi):
        return float(lo)
    before = cum[b - 1] if b > 0 else 0
    frac = (target - before) / max(hist[b], 1)
    return float(lo + frac * (hi - lo))


def group_values(stats: EncounterStats, enc: pd.DataFrame, enc_values: pd.DataFrame, config: AuditConfig,
                 rng: np.random.Generator) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Values (and bootstrap intervals where defined) of group-level indicators."""
    G = len(stats.group_table)
    nan = np.full(G, np.nan)
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # unit consistency
    totals: Dict[Tuple[int, int], Dict[str, int]] = {}
    for (g, c, u), cnt in stats.unit_counts.items():
        totals.setdefault((g, c), {})[u] = totals.get((g, c), {}).get(u, 0) + cnt
    dom_sum = np.zeros(G)
    all_sum = np.zeros(G)
    for (g, _c), units in totals.items():
        dom_sum[g] += max(units.values())
        all_sum[g] += sum(units.values())
    out["CNF05"] = (_ratio(dom_sum, all_sum), nan.copy(), nan.copy())

    # label synonyms
    per: Dict[Tuple[int, int], int] = {}
    for g, c, _v in stats.labels:
        per[(g, c)] = per.get((g, c), 0) + 1
    syn = np.full(G, np.nan)
    if per:
        frame = pd.DataFrame([(g, c, k) for (g, c), k in per.items()], columns=["g", "c", "k"])
        means = frame.groupby("g")["k"].mean()
        syn[means.index.to_numpy()] = means.to_numpy()
    out["STD05"] = (syn, nan.copy(), nan.copy())

    out["TML01"] = (np.array([histogram_quantile(h, 0.5) for h in stats.hist_doc]), nan.copy(), nan.copy())
    out["TML05"] = (np.array([histogram_quantile(h, 0.5) for h in stats.hist_lab]), nan.copy(), nan.copy())

    # equity
    parts = np.column_stack([enc_values.get("CMP01", np.full(len(enc), np.nan)),
                             enc_values.get("CMP02", np.full(len(enc), np.nan))]).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        completeness = np.nanmean(parts, axis=1) if len(enc) else np.array([])
    sex = enc["sex"].astype(object).to_numpy()
    grp = enc["group"].astype(object).to_numpy()
    lab_rate = _ratio(stats.counters["n_lab_core"], stats.derived["los_days"])
    eq1, eq1lo, eq1hi = nan.copy(), nan.copy(), nan.copy()
    eq2, eq2lo, eq2hi = nan.copy(), nan.copy(), nan.copy()
    eq3 = nan.copy()
    alpha = (1 - config.ci_level) / 2
    for g in range(G):
        idx = np.flatnonzero(stats.group_codes == g)
        if idx.size == 0:
            continue
        y = completeness[idx]
        ok = np.isfinite(y)
        res = _gap_with_ci(y[ok], sex[idx][ok], ("F", "M"), config, rng, alpha)
        if res is not None:
            eq1[g], eq1lo[g], eq1hi[g] = res
        res = _gap_with_ci(y[ok], grp[idx][ok], None, config, rng, alpha)
        if res is not None:
            eq2[g], eq2lo[g], eq2hi[g] = res
        lr = lab_rate[idx]
        lok = np.isfinite(lr)
        labels = grp[idx][lok]
        frame = pd.DataFrame({"y": lr[lok], "k": labels}).dropna()
        sizes = frame.groupby("k")["y"].agg(["mean", "size"])
        sizes = sizes[sizes["size"] >= config.min_group_n]
        if len(sizes) >= 2 and sizes["mean"].max() > 0:
            eq3[g] = sizes["mean"].min() / sizes["mean"].max()
    out["EQT01"] = (eq1, eq1lo, eq1hi)
    out["EQT02"] = (eq2, eq2lo, eq2hi)
    out["EQT03"] = (eq3, nan.copy(), nan.copy())
    return out


def _gap_with_ci(y: np.ndarray, labels: np.ndarray, only: Optional[Tuple[str, str]], config: AuditConfig,
                 rng: np.random.Generator, alpha: float):
    frame = pd.DataFrame({"y": y, "k": labels}).dropna()
    if only is not None:
        frame = frame[frame["k"].isin(only)]
    counts = frame["k"].value_counts()
    keep = counts[counts >= config.min_group_n].index
    frame = frame[frame["k"].isin(keep)]
    if frame["k"].nunique() < 2:
        return None
    codes, uniq = pd.factorize(frame["k"])
    yy = frame["y"].to_numpy(dtype=float)
    k = len(uniq)
    sums = np.bincount(codes, weights=yy, minlength=k)
    ns = np.bincount(codes, minlength=k).astype(float)
    means = sums / ns
    gap = float(means.max() - means.min())
    if config.bootstrap <= 0:
        return gap, float("nan"), float("nan")
    B = config.bootstrap
    boots = np.empty(B)
    onehot = np.zeros((yy.size, k))
    onehot[np.arange(yy.size), codes] = 1.0
    for start in range(0, B, 50):
        b = min(50, B - start)
        w = rng.poisson(1.0, size=(b, yy.size)).astype(float)
        s = (w * yy) @ onehot
        cnt = w @ onehot
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = s / cnt
            boots[start:start + b] = np.nanmax(m, axis=1) - np.nanmin(m, axis=1)
    if not np.isfinite(boots).any():
        return gap, float("nan"), float("nan")
    # The largest-minus-smallest gap is biased upwards under resampling, so the
    # percentile interval is shifted by the bootstrap estimate of that bias.
    bias = float(np.nanmean(boots)) - gap
    lo = max(0.0, float(np.nanquantile(boots, alpha)) - bias)
    hi = max(0.0, float(np.nanquantile(boots, 1 - alpha)) - bias)
    return gap, lo, hi
