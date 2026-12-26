"""Adapter for HL7 FHIR R4 data (Bulk Data NDJSON exports or JSON Bundles).

Encounters are ``Encounter`` resources and sites are the organisations in
``Encounter.serviceProvider`` (or a fixed ``site_id``). Clinical events are
read from ``Observation`` (including blood pressure panels expressed as
components), ``MedicationAdministration``, ``MedicationRequest``,
``Condition`` and ``Procedure`` resources.

FHIR carries several elements that make digital maturity directly
measurable:

* ``Observation.issued`` versus ``effective[x]`` gives result availability
  latency,
* ``Observation.device`` versus ``performer`` separates device capture from
  manual documentation,
* coding system URIs reveal the use of LOINC, SNOMED CT, RxNorm and ICD,
* ``valueQuantity.system`` reveals UCUM-coded units, and
* ``MedicationAdministration.request`` links administrations to orders.

Resources that do not reference an encounter are linked to the patient's
encounter whose period contains the event time (``link_by_time=True``).
"""

from __future__ import annotations

import gzip
import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import file_fingerprint, hours_between, to_datetime
from ..schema import NO_LINK, STANDARD_CODE_SYSTEMS, harmonise_group, normalise_code_system
from .base import DataSource, make_events

log = logging.getLogger("dhmaudit")

try:  # optional fast JSON parser
    import orjson as _fastjson

    def _loads(text):
        return _fastjson.loads(text)
except ImportError:  # pragma: no cover
    def _loads(text):
        return json.loads(text)

CLINICAL_TYPES = ("Observation", "MedicationAdministration", "MedicationRequest", "Condition", "Procedure")
CONTEXT_TYPES = ("Patient", "Encounter")
_UCUM = "http://unitsofmeasure.org"
_CLOCK_RE = re.compile(r"T(\d{2}):(\d{2})(?::(\d{2}))?")

_OBS_STATUS = {"final": "done", "amended": "done", "corrected": "done", "preliminary": "in_progress",
               "registered": "in_progress", "cancelled": "cancelled", "entered-in-error": "error"}
_MED_STATUS = {"completed": "done", "stopped": "done", "in-progress": "in_progress", "on-hold": "in_progress",
               "not-done": "not_done", "entered-in-error": "error", "active": "in_progress", "cancelled": "cancelled",
               "draft": "in_progress", "unknown": "unknown"}


def _ref_id(ref: Optional[dict]) -> Optional[str]:
    if not isinstance(ref, dict):
        return None
    text = ref.get("reference")
    if not text:
        return None
    return text.rsplit("/", 1)[-1] if "/" in text and not text.startswith("urn:") else text.replace("urn:uuid:", "")


def _ref_type(ref: Optional[dict]) -> Optional[str]:
    if not isinstance(ref, dict) or not ref.get("reference"):
        return ref.get("type") if isinstance(ref, dict) else None
    text = ref["reference"]
    return text.split("/")[-2] if text.count("/") >= 1 and not text.startswith("urn:") else ref.get("type")


def _best_coding(concept: Optional[dict]):
    """(code, system_key, display) of the most standard coding of a CodeableConcept."""
    if not isinstance(concept, dict):
        return None, None, None
    codings = concept.get("coding") or []
    best = None
    for coding in codings:
        system = normalise_code_system(coding.get("system"))
        if best is None:
            best = (coding.get("code"), system, coding.get("display"))
        if system in STANDARD_CODE_SYSTEMS:
            best = (coding.get("code"), system, coding.get("display"))
            break
    if best is None:
        return None, None, concept.get("text")
    code, system, display = best
    return code, system, display or concept.get("text")


def _time_of(resource: dict, *fields: str) -> Optional[str]:
    for f in fields:
        value = resource.get(f)
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and isinstance(value.get("start"), str):
            return value["start"]
    return None


def _iter_resources(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    lower = path.name.lower()
    with opener(path, "rt", encoding="utf-8") as fh:
        if ".ndjson" in lower or ".jsonl" in lower:
            for line in fh:
                line = line.strip()
                if line:
                    yield _loads(line)
            return
        data = _loads(fh.read())
    items: Iterable = data if isinstance(data, list) else [data]
    for item in items:
        if isinstance(item, dict) and item.get("resourceType") == "Bundle":
            for entry in item.get("entry") or []:
                res = entry.get("resource")
                if isinstance(res, dict):
                    yield res
        elif isinstance(item, dict):
            yield item


def _hint(path: Path) -> Optional[str]:
    name = path.name.lower()
    for rtype in CLINICAL_TYPES + CONTEXT_TYPES + ("Organization", "Location"):
        if name.startswith(rtype.lower()):
            return rtype
    return None


class FHIRAdapter(DataSource):
    """FHIR R4 adapter for Bulk Data exports (NDJSON) and Bundles (JSON)."""

    name = "fhir"
    title = "HL7 FHIR R4"

    def __init__(self, root, site_id: Optional[str] = None, chunksize: int = 200_000, link_by_time: bool = True,
                 use_meta_last_updated: bool = False, encounter_ids=None, sample_encounters: Optional[int] = None,
                 seed: int = 0, verbose: bool = False) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"FHIR folder or file not found: {self.root}")
        self.site_id = site_id
        self.chunksize = int(chunksize)
        self.link_by_time = link_by_time
        self.use_meta_last_updated = use_meta_last_updated
        self.encounter_ids = None if encounter_ids is None else set(encounter_ids)
        self.sample_encounters = sample_encounters
        self.seed = seed
        self.verbose = verbose
        self._files = self._discover()
        self._encounters: Optional[pd.DataFrame] = None
        self._counts: Dict[str, int] = {}

    def _discover(self) -> List[Path]:
        if self.root.is_file():
            return [self.root]
        files = [p for p in self.root.rglob("*") if p.is_file() and
                 p.name.lower().endswith((".ndjson", ".ndjson.gz", ".json", ".json.gz", ".jsonl"))]
        return sorted(files)

    # ------------------------------------------------------------------
    def encounters(self) -> pd.DataFrame:
        if self._encounters is not None:
            return self._encounters
        patients: Dict[str, dict] = {}
        encs: List[dict] = []
        for path in self._files:
            hint = _hint(path)
            if hint is not None and hint not in CONTEXT_TYPES:
                continue
            for res in _iter_resources(path):
                rtype = res.get("resourceType")
                if rtype == "Patient":
                    patients[res.get("id")] = res
                elif rtype == "Encounter":
                    encs.append(res)
        rows = []
        for e in encs:
            period = e.get("period") or {}
            start, end = period.get("start"), period.get("end")
            pid = _ref_id(e.get("subject"))
            site = self.site_id or _ref_id(e.get("serviceProvider")) or (e.get("meta") or {}).get("source") or "unknown"
            disp = ((e.get("hospitalization") or {}).get("dischargeDisposition") or {})
            disp_code, _, _ = _best_coding(disp)
            died = np.nan
            if disp_code is not None:
                died = 1.0 if str(disp_code).lower() in ("exp", "expired", "died", "20") else 0.0
            cls = e.get("class")
            unit = cls.get("code") if isinstance(cls, dict) else None
            clock = _CLOCK_RE.search(start or "")
            rows.append({
                "encounter_id": e.get("id"), "patient_id": pid, "site_id": site, "unit_id": unit,
                "_start": start, "_end": end, "died": died,
                "t0_clock_min": (int(clock.group(1)) * 60 + int(clock.group(2))) if clock else np.nan,
            })
        enc = pd.DataFrame(rows, columns=["encounter_id", "patient_id", "site_id", "unit_id", "_start", "_end", "died",
                                          "t0_clock_min"])
        enc = enc.dropna(subset=["encounter_id"]).drop_duplicates("encounter_id")
        start = to_datetime(enc["_start"])
        end = to_datetime(enc["_end"])
        enc["los_h"] = hours_between(end, start)
        enc["period"] = start.dt.year.astype("Int64").astype(str).where(start.notna(), np.nan).to_numpy()
        if patients:
            pinfo = pd.DataFrame([
                {
                    "patient_id": pid, "sex": p.get("gender"), "_birth": p.get("birthDate"),
                    "_deceased": p.get("deceasedDateTime"), "group": self._race(p),
                }
                for pid, p in patients.items()
            ])
            enc = enc.merge(pinfo, on="patient_id", how="left")
            birth = to_datetime(enc["_birth"])
            enc["age"] = (start.reset_index(drop=True) - birth.reset_index(drop=True)).dt.days.to_numpy() / 365.25
            deceased = to_datetime(enc["_deceased"])
            rel = hours_between(deceased, start.reset_index(drop=True))
            died_patient = np.isfinite(rel) & (rel <= enc["los_h"].to_numpy() + 24)
            enc.loc[died_patient, "died"] = 1.0
            enc["group"] = harmonise_group(enc["group"]).to_numpy()
            enc = enc.drop(columns=["_birth", "_deceased"])
        self._start = pd.Series(start.to_numpy(), index=enc["encounter_id"].to_numpy())
        self._by_patient = pd.DataFrame({
            "patient_id": enc["patient_id"].to_numpy(), "encounter_id": enc["encounter_id"].to_numpy(),
            "start": start.to_numpy(), "end": end.to_numpy(),
        }).dropna(subset=["patient_id", "start"]).sort_values("start")
        enc = enc.drop(columns=["_start", "_end"])
        if self.encounter_ids is not None:
            enc = enc[enc["encounter_id"].isin(self.encounter_ids)]
        if self.sample_encounters is not None and len(enc) > self.sample_encounters:
            enc = enc.sample(n=int(self.sample_encounters), random_state=self.seed)
        self._encounters = enc.reset_index(drop=True)
        self._selected = set(self._encounters["encounter_id"])
        return self._encounters

    @staticmethod
    def _race(patient: dict) -> Optional[str]:
        for ext in patient.get("extension") or []:
            if "race" in str(ext.get("url", "")).lower():
                for sub in ext.get("extension") or []:
                    if sub.get("url") == "text" and sub.get("valueString"):
                        return sub["valueString"]
                    coding = sub.get("valueCoding")
                    if isinstance(coding, dict) and coding.get("display"):
                        return coding["display"]
        return None

    def sites(self) -> Optional[pd.DataFrame]:
        return None

    # ------------------------------------------------------------------
    def iter_events(self) -> Iterator[pd.DataFrame]:
        self.encounters()
        buffer: List[dict] = []
        for path in self._files:
            hint = _hint(path)
            if hint is not None and hint not in CLINICAL_TYPES:
                continue
            for res in _iter_resources(path):
                rtype = res.get("resourceType")
                if rtype not in CLINICAL_TYPES:
                    continue
                self._counts[rtype] = self._counts.get(rtype, 0) + 1
                buffer.extend(self._rows(res, rtype))
                if len(buffer) >= self.chunksize:
                    yield self._frame(buffer)
                    buffer = []
        if buffer:
            yield self._frame(buffer)

    def _rows(self, res: dict, rtype: str) -> List[dict]:
        enc = _ref_id(res.get("encounter") or res.get("context"))
        pid = _ref_id(res.get("subject") or res.get("patient"))
        meta = res.get("meta") or {}
        updated = meta.get("lastUpdated") if self.use_meta_last_updated else None
        base = {"encounter_id": enc, "patient_id": pid, "source_table": rtype, "t_update": updated}
        if rtype == "Observation":
            return self._observation(res, base)
        if rtype == "MedicationAdministration":
            code, system, display = _best_coding(res.get("medicationCodeableConcept"))
            performer = (res.get("performer") or [{}])[0].get("actor") if res.get("performer") else None
            request = _ref_id(res.get("request"))
            return [dict(base, domain="med_admin", variable=display or code, code=code, code_system=system,
                         t_event=_time_of(res, "effectiveDateTime", "effectivePeriod"), stream="charted",
                         user_id=_ref_id(performer), status=_MED_STATUS.get(str(res.get("status")), "unknown"),
                         order_ref=request or NO_LINK)]
        if rtype == "MedicationRequest":
            code, system, display = _best_coding(res.get("medicationCodeableConcept"))
            return [dict(base, domain="medication", variable=display or code, code=code, code_system=system,
                         t_event=res.get("authoredOn"), stream="order", user_id=_ref_id(res.get("requester")),
                         status=_MED_STATUS.get(str(res.get("status")), "unknown"))]
        if rtype == "Condition":
            code, system, display = _best_coding(res.get("code"))
            return [dict(base, domain="diagnosis", variable=display or code, code=code, code_system=system,
                         t_event=_time_of(res, "onsetDateTime", "onsetPeriod") or res.get("recordedDate"),
                         t_entry=res.get("recordedDate"), stream="charted", user_id=_ref_id(res.get("recorder")))]
        if rtype == "Procedure":
            code, system, display = _best_coding(res.get("code"))
            return [dict(base, domain="procedure", variable=display or code, code=code, code_system=system,
                         t_event=_time_of(res, "performedDateTime", "performedPeriod"), stream="charted")]
        return []

    def _observation(self, res: dict, base: dict) -> List[dict]:
        cats = [c.get("code") for cat in res.get("category") or [] for c in (cat.get("coding") or [])]
        if "vital-signs" in cats:
            domain = "vital"
        elif "laboratory" in cats:
            domain = "lab"
        else:
            domain = "assessment"
        t_event = _time_of(res, "effectiveDateTime", "effectiveInstant", "effectivePeriod")
        device = _ref_id(res.get("device"))
        performers = res.get("performer") or []
        user = next((_ref_id(p) for p in performers if _ref_type(p) in ("Practitioner", "PractitionerRole")), None)
        stream = "device" if device else ("interface" if domain == "lab" else ("charted" if performers else "unknown"))
        common = dict(base, domain=domain, t_event=t_event, t_entry=res.get("issued"), stream=stream, user_id=user,
                      status=_OBS_STATUS.get(str(res.get("status")), "unknown"))
        rows = []
        components = res.get("component") or []
        has_value = any(k.startswith("value") for k in res)
        if components and not has_value:
            for comp in components:
                rows.append(self._valued(dict(common), comp))
        else:
            rows.append(self._valued(dict(common), res))
        return rows

    @staticmethod
    def _valued(row: dict, element: dict) -> dict:
        code, system, display = _best_coding(element.get("code"))
        row.update(variable=display or code, code=code, code_system=system)
        if system == "loinc" and code in C.LOINC_TO_CONCEPT:
            row["concept"] = C.LOINC_TO_CONCEPT[code]
        else:
            row["concept"] = C.match_label(display) if display else None
        q = element.get("valueQuantity")
        if isinstance(q, dict):
            row["value_num"] = q.get("value")
            ucum = q.get("system") == _UCUM and q.get("code")
            row["unit"] = q.get("code") if ucum else q.get("unit")
            row["unit_std"] = 1.0 if ucum else (0.0 if q.get("unit") else np.nan)
        elif "valueInteger" in element or "valueDecimal" in element:
            row["value_num"] = element.get("valueInteger", element.get("valueDecimal"))
        elif isinstance(element.get("valueCodeableConcept"), dict):
            vcode, _, vdisplay = _best_coding(element["valueCodeableConcept"])
            row["value_text"] = vdisplay or vcode
            row["value_code"] = True
        elif "valueString" in element:
            row["value_text"] = element["valueString"]
        elif "valueBoolean" in element:
            row["value_num"] = 1.0 if element["valueBoolean"] else 0.0
        if row.get("concept") is not None and C.CONCEPT_BY_KEY[row["concept"]].domain == "vital":
            row["domain"] = "vital"
        return row

    def _frame(self, rows: List[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        for col in ("encounter_id", "patient_id", "t_event", "t_entry", "t_update", "concept", "value_num",
                    "value_text", "unit", "unit_std", "code", "code_system", "user_id", "status", "order_ref"):
            if col not in df.columns:
                df[col] = np.nan
        if self.link_by_time:
            df = self._link(df)
        df = df[df["encounter_id"].notna()]
        if self.encounter_ids is not None or self.sample_encounters is not None:
            df = df[df["encounter_id"].isin(self._selected)]
        if df.empty:
            return df
        t0 = pd.Series(self._start.reindex(df["encounter_id"].to_numpy()).to_numpy())
        ev = to_datetime(df["t_event"].reset_index(drop=True))
        res = np.where(df["t_event"].astype(str).str.contains("T").to_numpy(), 1.0, 1440.0)
        res = np.where(df["t_event"].isna().to_numpy(), np.nan, res)
        out = make_events(
            len(df), encounter_id=df["encounter_id"].to_numpy(), domain=df["domain"].to_numpy(),
            variable=df["variable"].to_numpy(), concept=df["concept"].to_numpy(),
            value_num=pd.to_numeric(df["value_num"], errors="coerce").to_numpy(dtype=float),
            value_text=df["value_text"].to_numpy(), unit=df["unit"].to_numpy(),
            unit_std=pd.to_numeric(df["unit_std"], errors="coerce").to_numpy(dtype=float),
            code=df["code"].to_numpy(), code_system=df["code_system"].to_numpy(),
            t_event_h=hours_between(ev, t0), t_entry_h=hours_between(to_datetime(df["t_entry"].reset_index(drop=True)), t0),
            t_update_h=hours_between(to_datetime(df["t_update"].reset_index(drop=True)), t0),
            time_res_min=res, stream=df["stream"].to_numpy(), user_id=df["user_id"].to_numpy(),
            status=df["status"].to_numpy(), order_ref=df["order_ref"].to_numpy(),
            source_table=df["source_table"].to_numpy(),
        )
        return out

    def _link(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = df["encounter_id"].isna() & df["patient_id"].notna() & df["t_event"].notna()
        if not missing.any() or self._by_patient.empty:
            return df
        sub = df.loc[missing, ["patient_id", "t_event"]].copy()
        sub["_t"] = to_datetime(sub["t_event"]).to_numpy()
        sub["_row"] = sub.index
        sub = sub.dropna(subset=["_t"]).sort_values("_t")
        if sub.empty:
            return df
        ref = self._by_patient.rename(columns={"start": "_t"})
        merged = pd.merge_asof(sub, ref, on="_t", by="patient_id", direction="backward")
        ok = merged["encounter_id"].notna() & (merged["end"].isna() | (merged["_t"] <= merged["end"]))
        merged = merged[ok]
        df = df.copy()
        df.loc[merged["_row"].to_numpy(), "encounter_id"] = merged["encounter_id"].to_numpy()
        return df

    def describe(self) -> Dict[str, object]:
        manifest = []
        for p in self._files:
            try:
                manifest.append(file_fingerprint(p))
            except OSError:
                manifest.append({"path": str(p)})
        return {"adapter": self.name, "title": self.title, "root": str(self.root), "resources": dict(self._counts),
                "manifest": manifest}
