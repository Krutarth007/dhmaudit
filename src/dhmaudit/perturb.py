"""Controlled defect injection for validating indicators.

A maturity indicator is only useful if it moves when the property it claims
to measure changes. This module injects known, realistic data defects (lost
device feeds, delayed charting, missing units, local codes, manual rounding,
unit mix-ups, duplicates, unlinked medication orders, coarse timestamps,
equity gaps and more) into any data source, optionally at selected sites or
for selected population groups, and checks that the expected indicators
respond while others stay stable.

All variants are audited in a single pass over the source, so the check is
affordable on large databases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import concepts as C
from .adapters.base import DataSource
from .indicators import CATALOGUE_BY_ID
from .schema import CODABLE_DOMAINS, NO_LINK, UNTIMED_DOMAINS


@dataclass(frozen=True)
class Defect:
    """A defect to inject.

    Parameters
    ----------
    name:
        One of :data:`DEFECTS`.
    rate:
        Share of eligible records (or encounters) affected.
    sites:
        Restrict the defect to encounters of these sites.
    groups:
        Restrict the defect to encounters of these population groups.
    param:
        Defect-specific magnitude (minutes of delay, hours of shift, time
        resolution in minutes).
    """

    name: str
    rate: float = 0.3
    sites: Optional[Tuple[str, ...]] = None
    groups: Optional[Tuple[str, ...]] = None
    param: Optional[float] = None

    def __post_init__(self) -> None:
        if self.name not in DEFECTS:
            raise ValueError(f"Unknown defect '{self.name}'. Available: {sorted(DEFECTS)}")
        if not 0 < self.rate <= 1:
            raise ValueError("rate must be in (0, 1]")
        if self.sites is not None:
            object.__setattr__(self, "sites", tuple(str(s) for s in self.sites))
        if self.groups is not None:
            object.__setattr__(self, "groups", tuple(str(g) for g in self.groups))

    @property
    def label(self) -> str:
        parts = [self.name, f"rate={self.rate:g}"]
        if self.param is not None:
            parts.append(f"param={self.param:g}")
        if self.sites:
            parts.append("sites=" + "+".join(self.sites))
        if self.groups:
            parts.append("groups=" + "+".join(self.groups))
        return " ".join(parts)


@dataclass(frozen=True)
class DefectSpec:
    level: str  # "event" or "encounter"
    expected: Tuple[Tuple[str, int], ...]  # (indicator, expected direction of the value)
    description: str
    default_param: Optional[float] = None


def _domain_is(chunk: pd.DataFrame, *domains: str) -> np.ndarray:
    if "domain" not in chunk.columns:
        return np.zeros(len(chunk), dtype=bool)
    return chunk["domain"].astype(object).isin(domains).to_numpy()


def _stream_is(chunk: pd.DataFrame, stream: str) -> np.ndarray:
    if "stream" not in chunk.columns:
        return np.zeros(len(chunk), dtype=bool)
    return (chunk["stream"].astype(object) == stream).to_numpy()


def _concept_in(chunk: pd.DataFrame, keys: Sequence[str]) -> np.ndarray:
    if "concept" not in chunk.columns:
        return np.zeros(len(chunk), dtype=bool)
    return chunk["concept"].astype(object).isin(list(keys)).to_numpy()


def _set(chunk: pd.DataFrame, col: str, mask: np.ndarray, value) -> pd.DataFrame:
    if not mask.any():
        return chunk
    if col not in chunk.columns:
        chunk[col] = np.nan if isinstance(value, float) else None
    s = chunk[col]
    if isinstance(s.dtype, pd.CategoricalDtype):
        if value not in s.cat.categories and value is not None:
            s = s.cat.add_categories([value])
        s = s.copy()
        s[mask] = value
        chunk[col] = s
    else:
        if value is None or isinstance(value, str):
            s = s.astype(object)
        s = s.copy()
        s.iloc[np.flatnonzero(mask)] = value
        chunk[col] = s
    return chunk


def _numeric(chunk: pd.DataFrame, col: str) -> np.ndarray:
    if col not in chunk.columns:
        return np.full(len(chunk), np.nan)
    return pd.to_numeric(chunk[col], errors="coerce").to_numpy(dtype=float, copy=True)


# --- event-level defect functions -------------------------------------------------------------------------
def _drop(chunk, pick, d, rng):
    return chunk[~pick]


def _d_drop_vitals(chunk, target, d, rng):
    return _drop(chunk, target & _domain_is(chunk, "vital") & (rng.random(len(chunk)) < d.rate), d, rng)


def _d_drop_labs(chunk, target, d, rng):
    return _drop(chunk, target & _domain_is(chunk, "lab") & (rng.random(len(chunk)) < d.rate), d, rng)


def _d_group_lab_gap(chunk, target, d, rng):
    return _d_drop_labs(chunk, target, d, rng)


def _d_delay_entry(chunk, target, d, rng):
    te = _numeric(chunk, "t_entry_h")
    pick = target & _stream_is(chunk, "charted") & np.isfinite(te) & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        te[pick] = te[pick] + float(d.param or 120.0) / 60.0
        chunk["t_entry_h"] = te
    return chunk


def _d_strip_units(chunk, target, d, rng):
    pick = target & _domain_is(chunk, "lab") & (rng.random(len(chunk)) < d.rate)
    chunk = _set(chunk, "unit", pick, None)
    if "unit_std" in chunk.columns:
        chunk = _set(chunk, "unit_std", pick, np.nan)
    return chunk


def _d_strip_codes(chunk, target, d, rng):
    pick = target & _domain_is(chunk, *CODABLE_DOMAINS) & (rng.random(len(chunk)) < d.rate)
    chunk = _set(chunk, "code", pick, None)
    return _set(chunk, "code_system", pick, None)


def _d_local_codes(chunk, target, d, rng):
    pick = target & _domain_is(chunk, *CODABLE_DOMAINS) & (rng.random(len(chunk)) < d.rate)
    if "code" in chunk.columns:
        pick &= chunk["code"].notna().to_numpy()
    return _set(chunk, "code_system", pick, "local")


def _d_heap_values(chunk, target, d, rng):
    v = _numeric(chunk, "value_num")
    pick = target & _concept_in(chunk, C.INTEGER_VALUED) & np.isfinite(v) & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        v[pick] = np.round(v[pick] / 5.0) * 5.0
        chunk["value_num"] = v
    return chunk


_SCALE = {"creatinine": 88.42, "glucose": 18.016, "haemoglobin": 10.0, "bilirubin": 17.104, "bun": 2.801,
          "lactate": 9.008}


def _d_unit_scaling(chunk, target, d, rng):
    v = _numeric(chunk, "value_num")
    concept = chunk["concept"].astype(object).to_numpy() if "concept" in chunk.columns else np.full(len(chunk), None)
    pick = target & np.isfinite(v) & np.isin(concept, list(_SCALE)) & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        factor = np.array([_SCALE.get(c, 1.0) for c in concept[pick]])
        v[pick] = v[pick] * factor
        chunk["value_num"] = v
        chunk = _set(chunk, "unit", pick, None)
        if "unit_std" in chunk.columns:
            chunk = _set(chunk, "unit_std", pick, np.nan)
    return chunk


def _d_duplicate(chunk, target, d, rng):
    t = _numeric(chunk, "t_event_h")
    pick = target & np.isfinite(t) & (rng.random(len(chunk)) < d.rate)
    return pd.concat([chunk, chunk[pick]], ignore_index=True) if pick.any() else chunk


def _d_coarsen_time(chunk, target, d, rng):
    res = float(d.param or 1440.0)
    t = _numeric(chunk, "t_event_h")
    pick = target & np.isfinite(t) & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        step = res / 60.0
        t[pick] = np.floor(t[pick] / step) * step
        chunk["t_event_h"] = t
        r = _numeric(chunk, "time_res_min")
        r[pick] = res
        chunk["time_res_min"] = r
    return chunk


def _d_unverify(chunk, target, d, rng):
    pick = target & _domain_is(chunk, "med_admin") & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        v = _numeric(chunk, "verified")
        v[pick] = 0.0
        chunk["verified"] = v
    return chunk


def _d_unlink_orders(chunk, target, d, rng):
    pick = target & _domain_is(chunk, "med_admin") & (rng.random(len(chunk)) < d.rate)
    return _set(chunk, "order_ref", pick, NO_LINK)


def _d_device_to_manual(chunk, target, d, rng):
    pick = target & _stream_is(chunk, "device") & (rng.random(len(chunk)) < d.rate)
    return _set(chunk, "stream", pick, "charted")


def _d_shift_time(chunk, target, d, rng):
    t = _numeric(chunk, "t_event_h")
    pick = target & np.isfinite(t) & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        t[pick] = t[pick] + float(d.param or 2000.0)
        chunk["t_event_h"] = t
    return chunk


def _d_corrupt_values(chunk, target, d, rng):
    v = _numeric(chunk, "value_num")
    pick = target & _concept_in(chunk, C.CONCEPT_KEYS) & np.isfinite(v) & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        v[pick] = np.nan
        chunk["value_num"] = v
        chunk = _set(chunk, "value_text", pick, "see note")
    return chunk


def _d_free_text_values(chunk, target, d, rng):
    v = _numeric(chunk, "value_num")
    code_absent = ~chunk["code"].notna().to_numpy() if "code" in chunk.columns else np.ones(len(chunk), bool)
    pick = target & np.isfinite(v) & code_absent & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        text = pd.Series(v[pick]).map(lambda x: f"{x:g}").to_numpy(dtype=object)
        v[pick] = np.nan
        chunk["value_num"] = v
        if "value_text" not in chunk.columns:
            chunk["value_text"] = None
        s = chunk["value_text"].astype(object).copy()
        s.iloc[np.flatnonzero(pick)] = text
        chunk["value_text"] = s
        if "concept" in chunk.columns:
            chunk = _set(chunk, "concept", pick, None)
    return chunk


def _d_drop_timestamps(chunk, target, d, rng):
    timeable = ~_domain_is(chunk, *UNTIMED_DOMAINS)
    pick = target & timeable & (rng.random(len(chunk)) < d.rate)
    if pick.any():
        t = _numeric(chunk, "t_event_h")
        t[pick] = np.nan
        chunk["t_event_h"] = t
    return chunk


# --- encounter-level defect functions ----------------------------------------------------------------------
def _e_drop_outcome(enc, target, d, rng):
    pick = target & (rng.random(len(enc)) < d.rate)
    enc.loc[pick, "died"] = np.nan
    return enc


def _e_drop_demographics(enc, target, d, rng):
    pick = target & (rng.random(len(enc)) < d.rate)
    enc.loc[pick, "age"] = np.nan
    enc["sex"] = enc["sex"].astype(object)
    enc.loc[pick, "sex"] = None
    return enc


DEFECTS: Dict[str, DefectSpec] = {
    "drop_vitals": DefectSpec("event", (("CNT03", -1),), "Vital sign records lost (interface or device outage)."),
    "drop_labs": DefectSpec("event", (("CNT04", -1), ("CMP02", -1)), "Laboratory results not transmitted."),
    "group_lab_gap": DefectSpec("event", (("EQT02", 1),),
                                "Laboratory results missing for selected population groups only."),
    "delay_entry": DefectSpec("event", (("TML02", 1), ("TML01", 1)), "Charting entered late (batch charting).",
                              120.0),
    "strip_units": DefectSpec("event", (("CNF04", -1),), "Laboratory units dropped by an interface."),
    "strip_codes": DefectSpec("event", (("STD01", -1),), "Codes removed from coded entries."),
    "local_codes": DefectSpec("event", (("STD02", -1),), "Standard codes replaced by local codes."),
    "heap_values": DefectSpec("event", (("AUT02", 1),), "Manual rounding of vital signs to 0 or 5."),
    "unit_scaling": DefectSpec("event", (("PLS02", 1), ("PLS01", -1)),
                               "Values sent in an alternative unit without a unit label."),
    "duplicate": DefectSpec("event", (("PLS03", 1),), "Duplicate messages."),
    "coarsen_time": DefectSpec("event", (("AIR02", -1),), "Timestamps truncated to a coarse resolution.", 1440.0),
    "unverify": DefectSpec("event", (("AUT05", -1),), "Medication administrations without barcode verification."),
    "unlink_orders": DefectSpec("event", (("AUT06", -1),), "Administrations not linked to electronic orders."),
    "device_to_manual": DefectSpec("event", (("AUT01", -1),), "Device integration replaced by manual charting."),
    "shift_time": DefectSpec("event", (("CNF02", -1),), "Timestamps shifted outside the encounter (clock or "
                             "time zone error).", 2000.0),
    "corrupt_values": DefectSpec("event", (("CNF01", -1),), "Numeric values replaced by text."),
    "free_text_values": DefectSpec("event", (("STD04", -1),), "Structured values recorded as free text."),
    "drop_timestamps": DefectSpec("event", (("CNF03", -1),), "Event timestamps missing."),
    "drop_outcome": DefectSpec("encounter", (("CMP04", -1),), "Discharge outcome not recorded."),
    "drop_demographics": DefectSpec("encounter", (("CMP03", -1),), "Age and sex not recorded."),
}

_EVENT_FN: Dict[str, Callable] = {
    "drop_vitals": _d_drop_vitals, "drop_labs": _d_drop_labs, "group_lab_gap": _d_group_lab_gap,
    "delay_entry": _d_delay_entry, "strip_units": _d_strip_units, "strip_codes": _d_strip_codes,
    "local_codes": _d_local_codes, "heap_values": _d_heap_values, "unit_scaling": _d_unit_scaling,
    "duplicate": _d_duplicate, "coarsen_time": _d_coarsen_time, "unverify": _d_unverify,
    "unlink_orders": _d_unlink_orders, "device_to_manual": _d_device_to_manual, "shift_time": _d_shift_time,
    "corrupt_values": _d_corrupt_values, "free_text_values": _d_free_text_values,
    "drop_timestamps": _d_drop_timestamps,
}
_ENC_FN: Dict[str, Callable] = {"drop_outcome": _e_drop_outcome, "drop_demographics": _e_drop_demographics}


def _as_defects(defects) -> List[Defect]:
    if defects is None:
        # every defect that needs no target population
        return [Defect(name) for name in DEFECTS if name != "group_lab_gap"]
    out = []
    for d in defects:
        if isinstance(d, Defect):
            out.append(d)
        elif isinstance(d, str):
            out.append(Defect(d))
        elif isinstance(d, Mapping):
            out.append(Defect(**d))
        else:
            raise TypeError(f"Cannot interpret defect {d!r}")
    return out


class _Injector:
    """Applies a list of defects to encounters and event chunks."""

    def __init__(self, defects: Sequence[Defect], encounters: pd.DataFrame, seed: int = 0) -> None:
        self.defects = list(defects)
        self.seed = seed
        self._targets: Dict[int, Optional[pd.Index]] = {}
        for i, d in enumerate(self.defects):
            if d.sites is None and d.groups is None:
                self._targets[i] = None
                continue
            mask = np.ones(len(encounters), dtype=bool)
            if d.sites is not None:
                mask &= encounters["site_id"].astype(str).isin(d.sites).to_numpy()
            if d.groups is not None:
                mask &= encounters["group"].astype(str).isin(d.groups).to_numpy()
            self._targets[i] = pd.Index(encounters.loc[mask, "encounter_id"])
        self._chunk = 0

    def _target(self, i: int, ids: pd.Series) -> np.ndarray:
        idx = self._targets[i]
        if idx is None:
            return np.ones(len(ids), dtype=bool)
        return ids.isin(idx).to_numpy()

    def encounters(self, enc: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng([self.seed, 0])
        for i, d in enumerate(self.defects):
            fn = _ENC_FN.get(d.name)
            if fn is not None:
                enc = fn(enc, self._target(i, enc["encounter_id"]), d, rng)
        return enc

    def chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        self._chunk += 1
        rng = np.random.default_rng([self.seed, self._chunk])
        out = None
        for i, d in enumerate(self.defects):
            fn = _EVENT_FN.get(d.name)
            if fn is None:
                continue
            if out is None:
                out = chunk.copy()
            target = self._target(i, out["encounter_id"])
            out = fn(out, target, d, rng)
            out = out.reset_index(drop=True)
        return chunk if out is None else out


class PerturbedSource(DataSource):
    """A data source with defects injected on the fly."""

    name = "perturbed"

    def __init__(self, source: DataSource, defects, seed: int = 0) -> None:
        self.source = source
        self.defects = _as_defects(defects)
        self.seed = seed
        self.title = f"{getattr(source, 'title', 'source')} with injected defects"
        self._enc: Optional[pd.DataFrame] = None
        self._injector: Optional[_Injector] = None

    def _ensure(self) -> None:
        if self._enc is None:
            base = self.source.encounters().copy()
            self._injector = _Injector(self.defects, base, self.seed)
            self._enc = self._injector.encounters(base)

    def encounters(self) -> pd.DataFrame:
        self._ensure()
        return self._enc

    def sites(self):
        return self.source.sites()

    def iter_events(self) -> Iterator[pd.DataFrame]:
        self._ensure()
        self._injector._chunk = 0
        for chunk in self.source.iter_events():
            yield self._injector.chunk(chunk)

    def describe(self):
        info = dict(self.source.describe())
        info["defects"] = [d.label for d in self.defects]
        return info


@dataclass
class ResponsivenessResult:
    """Outcome of :func:`responsiveness`.

    Attributes
    ----------
    summary:
        One row per defect and expected indicator: mean change, share of
        affected groups in which the indicator moved in the expected direction
        by more than the tolerance, and an overall pass flag.
    detail:
        Per group values before and after injection.
    matrix:
        Mean change in score of every scored indicator for every defect
        (on-target and off-target responses).
    results:
        The audit results of the baseline and of every defect.
    """

    summary: pd.DataFrame
    detail: pd.DataFrame
    matrix: pd.DataFrame
    results: Dict[str, object] = field(repr=False, default_factory=dict)


def responsiveness(source: DataSource, defects=None, audit=None, tolerance: float = 0.005, seed: int = 0,
                   **audit_kwargs) -> ResponsivenessResult:
    """Inject each defect separately and check that its target indicators respond.

    Parameters
    ----------
    source:
        Any data source.
    defects:
        Defects to test (names, :class:`Defect` objects or mappings). By
        default every defect with its default rate.
    audit:
        A configured :class:`~dhmaudit.audit.MaturityAudit`; otherwise one is
        built from ``audit_kwargs``.
    tolerance:
        Minimum absolute change in the indicator value that counts as a
        response.
    """
    from .audit import MaturityAudit

    runner = audit if audit is not None else MaturityAudit(**audit_kwargs)
    items = _as_defects(defects)
    base_enc = source.encounters()
    variants = {"baseline": (None, None)}
    for k, d in enumerate(items):
        inj = _Injector([d], base_enc, seed + k + 1)
        enc_fn = inj.encounters if d.name in _ENC_FN else None
        chunk_fn = inj.chunk if d.name in _EVENT_FN else None
        variants[f"{k:02d} {d.label}"] = (enc_fn, chunk_fn)
    results = runner.run_variants(source, variants)
    base = results["baseline"]
    cols = base.group_cols
    rows, matrix_rows = [], []
    base_ind = base.indicators.set_index(cols + ["indicator"])
    for k, d in enumerate(items):
        name = f"{k:02d} {d.label}"
        res = results[name]
        cur = res.indicators.set_index(cols + ["indicator"])
        after = cur[["value", "score"]].rename(columns={"value": "value_defect", "score": "score_defect"})
        joined = base_ind[["value", "score", "scored"]].join(after, how="inner").reset_index()
        if d.sites:
            joined_aff = joined[joined["site_id"].astype(str).isin(d.sites)] if "site_id" in cols else joined
        else:
            joined_aff = joined
        delta = (joined_aff["score_defect"] - joined_aff["score"]).where(joined_aff["scored"])
        mrow = joined_aff.assign(delta=delta).groupby("indicator")["delta"].mean()
        matrix_rows.append(mrow.rename(d.label))
        for ind, direction in DEFECTS[d.name].expected:
            part = joined_aff[joined_aff["indicator"] == ind]
            change = (part["value_defect"] - part["value"]).to_numpy(dtype=float)
            for (_, prow), ch in zip(part.iterrows(), change):
                rows.append({"defect": d.label, "indicator": ind, **{c: prow[c] for c in cols},
                             "value_before": prow["value"], "value_after": prow["value_defect"], "change": ch,
                             "expected_direction": direction})
    detail = pd.DataFrame(rows)
    summary = _summarise_detail(detail, items, tolerance)
    matrix = pd.DataFrame(matrix_rows)
    return ResponsivenessResult(summary=summary, detail=detail, matrix=matrix, results=results)


def _summarise_detail(detail: pd.DataFrame, items: Sequence[Defect], tolerance: float) -> pd.DataFrame:
    out = []
    for d in items:
        for ind, direction in DEFECTS[d.name].expected:
            part = detail[(detail["defect"] == d.label) & (detail["indicator"] == ind)] if len(detail) else detail
            change = part["change"].to_numpy(dtype=float) if len(part) else np.array([])
            before = part["value_before"].to_numpy(dtype=float) if len(part) else np.array([])
            valid = np.isfinite(change)
            # a group can only respond if its baseline leaves room to move in the expected direction
            room = (before > tolerance) if direction < 0 else np.ones(before.shape, dtype=bool)
            if direction > 0 and CATALOGUE_BY_ID[ind].unit == "proportion":
                room = before < 1 - tolerance
            eligible = valid & room
            moved = eligible & (np.sign(change) == direction) & (np.abs(change) > tolerance)
            share = float(moved.sum() / eligible.sum()) if eligible.any() else np.nan
            out.append({
                "defect": d.label, "defect_name": d.name, "description": DEFECTS[d.name].description,
                "indicator": ind, "expected_direction": "increase" if direction > 0 else "decrease",
                "groups_assessable": int(valid.sum()), "groups_eligible": int(eligible.sum()),
                "mean_change": float(change[valid].mean()) if valid.any() else np.nan,
                "share_responding": share, "responds": bool(eligible.any() and share >= 0.5),
            })
    return pd.DataFrame(out)
