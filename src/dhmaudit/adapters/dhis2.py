"""Adapter for DHIS2 tracker and event data.

DHIS2 is the health information platform used by ministries of health in
many low- and middle-income countries. Tracker and event exports record when
an event occurred (``occurredAt`` / ``eventDate``), when each data value was
created and updated (``createdAt`` / ``updatedAt``), who stored it
(``storedBy``) and the organisation unit (``orgUnit``), so completeness,
data entry timeliness and back-entry can be measured per facility without any
survey.

Input: one or more JSON files exported from ``/api/tracker/events`` (new API,
top-level ``instances``) or ``/api/events`` (older API, top-level
``events``). Encounters are enrolments when present (tracker programmes) and
otherwise single events (event programmes). Sites are organisation units.

Data elements are identified by UIDs. Pass ``data_elements`` (a mapping from
UID to a dict with optional ``name``, ``concept``, ``domain``, ``code`` and
``code_system``) or the metadata JSON of the programme (``metadata``) to map
data elements onto core concepts and domains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import file_fingerprint, hours_between, parse_numeric, to_datetime
from .base import DataSource, make_events

_STATUS = {"COMPLETED": "done", "ACTIVE": "in_progress", "SCHEDULE": "in_progress", "OVERDUE": "not_done",
           "SKIPPED": "not_done", "VISITED": "done", "CANCELLED": "cancelled"}


def _first(d: dict, *keys):
    for k in keys:
        v = d.get(k)
        if v not in (None, ""):
            return v
    return None


def _user(value) -> Optional[str]:
    if isinstance(value, dict):
        return value.get("username") or value.get("uid")
    return value


class DHIS2Adapter(DataSource):
    """DHIS2 tracker/event export adapter (organisation units as sites)."""

    name = "dhis2"
    title = "DHIS2 tracker and event data"

    def __init__(self, paths: Union[str, Path, Sequence[Union[str, Path]]],
                 data_elements: Optional[Dict[str, dict]] = None, metadata: Optional[Union[str, Path]] = None,
                 chunksize: int = 200_000, encounter_ids=None, sample_encounters: Optional[int] = None,
                 seed: int = 0) -> None:
        if isinstance(paths, (str, Path)):
            p = Path(paths)
            paths = sorted(p.glob("*.json")) if p.is_dir() else [p]
        self.paths = [Path(p) for p in paths]
        missing = [str(p) for p in self.paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"DHIS2 export files not found: {missing}")
        self.data_elements = dict(data_elements or {})
        if metadata is not None:
            self.data_elements = {**self._load_metadata(Path(metadata)), **self.data_elements}
        self.chunksize = int(chunksize)
        self.encounter_ids = None if encounter_ids is None else set(encounter_ids)
        self.sample_encounters = sample_encounters
        self.seed = seed
        self._events: Optional[List[dict]] = None
        self._encounters: Optional[pd.DataFrame] = None

    @staticmethod
    def _load_metadata(path: Path) -> Dict[str, dict]:
        meta = json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, dict] = {}
        for de in meta.get("dataElements", []):
            name = de.get("displayName") or de.get("name") or de.get("shortName")
            entry = {"name": name}
            if de.get("code"):
                entry["code"] = de["code"]
            out[de.get("id")] = entry
        return out

    def _load(self) -> List[dict]:
        if self._events is None:
            events: List[dict] = []
            for path in self.paths:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    items = data.get("instances") or data.get("events") or []
                else:
                    items = data
                events.extend(items)
            self._events = events
        return self._events

    def encounters(self) -> pd.DataFrame:
        if self._encounters is not None:
            return self._encounters
        rows = []
        for ev in self._load():
            occurred = _first(ev, "occurredAt", "eventDate", "dueDate", "scheduledAt")
            rows.append({
                "encounter_id": _first(ev, "enrollment", "event"),
                "patient_id": _first(ev, "trackedEntity", "trackedEntityInstance"),
                "site_id": _first(ev, "orgUnit"),
                "unit_id": _first(ev, "program"),
                "_t": occurred,
                "_completed": _first(ev, "completedAt", "completedDate"),
            })
        df = pd.DataFrame(rows, columns=["encounter_id", "patient_id", "site_id", "unit_id", "_t", "_completed"])
        df = df.dropna(subset=["encounter_id"])
        df["_t"] = to_datetime(df["_t"]).to_numpy()
        df["_completed"] = to_datetime(df["_completed"]).to_numpy()
        g = df.groupby("encounter_id", sort=False)
        enc = g.agg(patient_id=("patient_id", "first"), site_id=("site_id", "first"), unit_id=("unit_id", "first"),
                    start=("_t", "min"), end=("_t", "max"), completed=("_completed", "max")).reset_index()
        end = enc["end"].where(enc["completed"].isna() | (enc["completed"] < enc["end"]), enc["completed"])
        enc["los_h"] = hours_between(end, enc["start"])
        enc["period"] = enc["start"].dt.year.astype("Int64").astype(str).where(enc["start"].notna(), np.nan)
        enc["site_id"] = enc["site_id"].fillna("unknown")
        self._start = pd.Series(enc["start"].to_numpy(), index=enc["encounter_id"].to_numpy())
        enc = enc.drop(columns=["start", "end", "completed"])
        if self.encounter_ids is not None:
            enc = enc[enc["encounter_id"].isin(self.encounter_ids)]
        if self.sample_encounters is not None and len(enc) > self.sample_encounters:
            enc = enc.sample(n=int(self.sample_encounters), random_state=self.seed)
        self._encounters = enc.reset_index(drop=True)
        self._selected = set(self._encounters["encounter_id"])
        return self._encounters

    def iter_events(self) -> Iterator[pd.DataFrame]:
        self.encounters()
        rows: List[dict] = []
        for ev in self._load():
            enc_id = _first(ev, "enrollment", "event")
            if enc_id not in self._selected:
                continue
            occurred = _first(ev, "occurredAt", "eventDate")
            ev_created = _first(ev, "createdAt", "created", "createdAtClient")
            ev_updated = _first(ev, "updatedAt", "lastUpdated")
            ev_user = _user(_first(ev, "storedBy", "createdBy"))
            status = _STATUS.get(str(ev.get("status", "")).upper(), "unknown")
            for dv in ev.get("dataValues") or []:
                de = dv.get("dataElement")
                info = self.data_elements.get(de, {})
                rows.append({
                    "encounter_id": enc_id, "variable": info.get("name") or de, "value": dv.get("value"),
                    "t_event": occurred, "t_entry": _first(dv, "createdAt", "created") or ev_created,
                    "t_update": _first(dv, "updatedAt", "lastUpdated") or ev_updated,
                    "user_id": _user(_first(dv, "storedBy", "createdBy")) or ev_user, "status": status,
                    "concept": info.get("concept") or (C.match_label(info.get("name")) if info.get("name") else None),
                    "domain": info.get("domain"), "code": info.get("code"), "code_system": info.get("code_system"),
                    "elsewhere": bool(dv.get("providedElsewhere")),
                })
                if len(rows) >= self.chunksize:
                    yield self._frame(rows)
                    rows = []
        if rows:
            yield self._frame(rows)

    def _frame(self, rows: List[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        t0 = pd.Series(self._start.reindex(df["encounter_id"].to_numpy()).to_numpy())
        vnum = parse_numeric(df["value"])
        numeric_text = df["value"].astype(str).str.fullmatch(r"\s*[-+]?\d*\.?\d+\s*")
        vnum = vnum.where(numeric_text, np.nan)
        concept = df["concept"]
        domain = df["domain"].where(df["domain"].notna(), concept.map(
            lambda k: C.CONCEPT_BY_KEY[k].domain if isinstance(k, str) and k in C.CONCEPT_BY_KEY else "assessment"))
        t_event = df["t_event"].astype(object)
        res = np.where(t_event.astype(str).str.contains(r"T00:00:00(?:\.000)?(?:Z|[+-]00:?00)?$", regex=True),
                       1440.0, 1.0)
        res = np.where(t_event.isna().to_numpy(), np.nan, res)
        return make_events(
            len(df), encounter_id=df["encounter_id"].to_numpy(), domain=domain.to_numpy(),
            variable=df["variable"].to_numpy(), concept=concept.to_numpy(), value_num=vnum.to_numpy(dtype=float),
            value_text=df["value"].where(vnum.isna(), np.nan).to_numpy(), code=df["code"].to_numpy(),
            code_system=df["code_system"].to_numpy(),
            t_event_h=hours_between(to_datetime(t_event.reset_index(drop=True)), t0),
            t_entry_h=hours_between(to_datetime(df["t_entry"].reset_index(drop=True)), t0),
            t_update_h=hours_between(to_datetime(df["t_update"].reset_index(drop=True)), t0),
            time_res_min=res, stream="charted", user_id=df["user_id"].to_numpy(), status=df["status"].to_numpy(),
        )

    def describe(self) -> Dict[str, object]:
        return {"adapter": self.name, "title": self.title,
                "manifest": [file_fingerprint(p) for p in self.paths],
                "n_data_element_mappings": len(self.data_elements)}
