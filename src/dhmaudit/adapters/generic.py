"""Adapters for data that is already tabular in memory or on disk.

* :class:`FrameSource` wraps canonical pandas DataFrames.
* :class:`GenericAdapter` maps any long-format event table (one row per
  recorded value) onto the canonical schema with a column mapping. This is the
  quickest way to audit a hospital data warehouse extract, a registry or a
  research database for which no dedicated adapter exists.
* :class:`CanonicalSource` reads a folder written by :func:`export_canonical`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Optional, Union

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import PathLike, clock_minutes, file_fingerprint, hours_between, iter_table, parse_numeric, read_table, to_datetime
from ..schema import EVENT_COLUMNS, normalise_code_system, validate_encounters
from .base import DataSource, make_events

TableLike = Union[pd.DataFrame, PathLike]


def _load(table: Optional[TableLike]) -> Optional[pd.DataFrame]:
    if table is None:
        return None
    if isinstance(table, pd.DataFrame):
        return table
    return read_table(table)


class FrameSource(DataSource):
    """Canonical events and encounters held in memory.

    ``events`` may be a DataFrame or any iterable of DataFrames (for example a
    generator that yields chunks).
    """

    name = "frame"
    title = "In-memory data"

    def __init__(self, events: Union[pd.DataFrame, Iterable[pd.DataFrame]], encounters: pd.DataFrame,
                 sites: Optional[pd.DataFrame] = None, chunksize: int = 500_000, title: Optional[str] = None) -> None:
        self._events = events
        self._enc = validate_encounters(encounters)
        self._sites = sites
        self.chunksize = int(chunksize)
        if title:
            self.title = title

    def encounters(self) -> pd.DataFrame:
        return self._enc

    def sites(self) -> Optional[pd.DataFrame]:
        return self._sites

    def iter_events(self) -> Iterator[pd.DataFrame]:
        if isinstance(self._events, pd.DataFrame):
            n = len(self._events)
            for start in range(0, n, self.chunksize):
                yield self._events.iloc[start:start + self.chunksize]
        else:
            yield from self._events


class GenericAdapter(DataSource):
    """Map an arbitrary long-format event table onto the canonical schema.

    Parameters
    ----------
    events, encounters, sites:
        DataFrames or paths to CSV/Parquet files.
    mapping:
        Canonical event column -> source column, for example
        ``{"encounter_id": "visit_id", "variable": "item_name", "value_num":
        "result", "unit": "units", "t_event_h": "taken_at", "t_entry_h":
        "verified_at", "user_id": "entered_by"}``. The extra key ``value``
        maps a mixed result column that holds both numbers and text.
    encounter_mapping:
        Canonical encounter column -> source column. Use the special keys
        ``start`` and ``end`` for datetime columns from which ``los_h`` and
        ``t0_clock_min`` are derived.
    time_unit:
        ``"hours"`` or ``"minutes"`` (offsets from encounter start) or
        ``"datetime"`` (absolute timestamps; requires ``start`` in
        ``encounter_mapping``).
    defaults:
        Constant values for canonical columns missing from the source, for
        example ``{"domain": "lab", "stream": "interface"}``.
    match_labels:
        Map ``variable`` values onto core concepts by name when no
        ``concept`` column is mapped.
    context_column:
        Optional source column (specimen, category) used to reject blood
        laboratory concepts measured in other fluids.
    """

    name = "generic"
    title = "Generic event table"

    def __init__(self, events: TableLike, encounters: TableLike, sites: Optional[TableLike] = None,
                 mapping: Optional[Mapping[str, str]] = None, encounter_mapping: Optional[Mapping[str, str]] = None,
                 time_unit: str = "hours", defaults: Optional[Mapping[str, object]] = None,
                 match_labels: bool = True, context_column: Optional[str] = None, chunksize: int = 500_000,
                 title: Optional[str] = None) -> None:
        if time_unit not in ("hours", "minutes", "datetime"):
            raise ValueError("time_unit must be 'hours', 'minutes' or 'datetime'")
        self._events_src = events
        self._enc_src = encounters
        self._sites_src = sites
        self.mapping = dict(mapping or {})
        self.encounter_mapping = dict(encounter_mapping or {})
        self.time_unit = time_unit
        self.defaults = dict(defaults or {})
        self.match = match_labels
        self.context_column = context_column
        self.chunksize = int(chunksize)
        if title:
            self.title = title
        unknown = set(self.mapping) - set(EVENT_COLUMNS) - {"value"}
        if unknown:
            raise ValueError(f"Unknown canonical event columns in mapping: {sorted(unknown)}")
        self._enc: Optional[pd.DataFrame] = None

    def encounters(self) -> pd.DataFrame:
        if self._enc is not None:
            return self._enc
        raw = _load(self._enc_src)
        m = self.encounter_mapping
        enc = pd.DataFrame(index=raw.index)
        for canonical in ("encounter_id", "site_id", "patient_id", "unit_id", "period", "los_h", "t0_clock_min",
                          "age", "sex", "group", "died", "expected_risk"):
            src = m.get(canonical, canonical)
            if src in raw.columns:
                enc[canonical] = raw[src].to_numpy()
        if "site_id" not in enc.columns:
            enc["site_id"] = self.defaults.get("site_id", "site")
        start = to_datetime(raw[m["start"]]) if "start" in m and m["start"] in raw.columns else None
        if start is not None:
            if "end" in m and m["end"] in raw.columns and "los_h" not in enc.columns:
                enc["los_h"] = hours_between(to_datetime(raw[m["end"]]), start)
            if "t0_clock_min" not in enc.columns:
                enc["t0_clock_min"] = clock_minutes(start)
            if "period" not in enc.columns:
                enc["period"] = start.dt.year.astype("Int64").astype(str).where(start.notna(), np.nan).to_numpy()
        elif self.time_unit == "datetime":
            raise ValueError("time_unit='datetime' requires encounter_mapping['start']")
        self._enc = validate_encounters(enc)
        if start is not None:
            self._start = pd.Series(start.to_numpy(), index=self._enc["encounter_id"].to_numpy())
        return self._enc

    def sites(self) -> Optional[pd.DataFrame]:
        return _load(self._sites_src)

    def _chunks(self) -> Iterator[pd.DataFrame]:
        src = self._events_src
        if isinstance(src, pd.DataFrame):
            for start in range(0, len(src), self.chunksize):
                yield src.iloc[start:start + self.chunksize]
        else:
            yield from iter_table(src, chunksize=self.chunksize)

    def iter_events(self) -> Iterator[pd.DataFrame]:
        self.encounters()
        m = self.mapping
        for raw in self._chunks():
            raw = raw.rename(columns=str.lower) if not isinstance(self._events_src, pd.DataFrame) else raw
            cols: Dict[str, object] = {}
            n = len(raw)
            for canonical in EVENT_COLUMNS:
                src = m.get(canonical, canonical)
                if src in raw.columns:
                    cols[canonical] = raw[src]
                elif canonical in self.defaults:
                    cols[canonical] = self.defaults[canonical]
            if "encounter_id" not in cols:
                raise ValueError("The event mapping must provide 'encounter_id'")
            if "domain" not in cols:
                cols["domain"] = self.defaults.get("domain", "other")
            for tcol in ("t_event_h", "t_entry_h", "t_update_h"):
                if tcol in cols and isinstance(cols[tcol], pd.Series):
                    cols[tcol] = self._to_hours(cols[tcol], raw[m.get("encounter_id", "encounter_id")])
            if "value" in m and m["value"] in raw.columns:
                # one mixed result column: numbers go to value_num, everything else to value_text
                mixed = raw[m["value"]]
                num = parse_numeric(mixed)
                cols.setdefault("value_num", num)
                cols.setdefault("value_text", mixed.where(num.isna(), np.nan))
            if "value_num" in cols and isinstance(cols["value_num"], pd.Series):
                cols["value_num"] = parse_numeric(cols["value_num"]).to_numpy()
            if "code_system" in cols and isinstance(cols["code_system"], pd.Series):
                cols["code_system"] = cols["code_system"].map(normalise_code_system).to_numpy()
            if "concept" not in cols and self.match and isinstance(cols.get("variable"), pd.Series):
                ctx = raw[self.context_column] if self.context_column and self.context_column in raw else None
                cols["concept"] = C.match_labels(cols["variable"], context=ctx).to_numpy()
            yield make_events(n, **{k: (v.to_numpy() if isinstance(v, pd.Series) else v) for k, v in cols.items()})

    def _to_hours(self, values: pd.Series, encounter: pd.Series) -> np.ndarray:
        if self.time_unit == "hours":
            return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        if self.time_unit == "minutes":
            return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float) / 60.0
        t0 = pd.Series(self._start.reindex(encounter.to_numpy()).to_numpy())
        return hours_between(to_datetime(values.reset_index(drop=True)), t0)

    def describe(self) -> Dict[str, object]:
        info: Dict[str, object] = {"adapter": self.name, "title": self.title, "mapping": self.mapping,
                                   "time_unit": self.time_unit}
        if not isinstance(self._events_src, pd.DataFrame):
            try:
                info["manifest"] = [file_fingerprint(self._events_src)]
            except OSError:
                pass
        return info


class CanonicalSource(DataSource):
    """Read canonical data written by :func:`export_canonical`."""

    name = "canonical"
    title = "Canonical export"

    def __init__(self, root: PathLike, chunksize: int = 1_000_000) -> None:
        self.root = Path(root)
        if not (self.root / "encounters.parquet").exists() and not (self.root / "encounters.csv").exists():
            raise FileNotFoundError(f"No canonical export found in {self.root}")
        self.chunksize = chunksize

    def encounters(self) -> pd.DataFrame:
        p = self.root / "encounters.parquet"
        enc = pd.read_parquet(p) if p.exists() else pd.read_csv(self.root / "encounters.csv")
        return validate_encounters(enc)

    def sites(self) -> Optional[pd.DataFrame]:
        p = self.root / "sites.parquet"
        if p.exists():
            return pd.read_parquet(p)
        p = self.root / "sites.csv"
        return pd.read_csv(p) if p.exists() else None

    def iter_events(self) -> Iterator[pd.DataFrame]:
        folder = self.root / "events"
        for f in sorted(folder.glob("*.parquet")) + sorted(folder.glob("*.csv")):
            for ch in iter_table(f, chunksize=self.chunksize):
                yield ch

    def describe(self) -> Dict[str, object]:
        return {"adapter": self.name, "title": self.title, "root": str(self.root),
                "manifest": [file_fingerprint(self.root / "events")]}


def export_canonical(source: DataSource, out_dir: PathLike, fmt: str = "parquet") -> Path:
    """Write any source to disk in the canonical format.

    The export is a portable interchange format: other tools can produce it
    directly and :class:`CanonicalSource` reads it back much faster than the
    original source files.
    """
    out = Path(out_dir)
    (out / "events").mkdir(parents=True, exist_ok=True)
    enc = source.encounters()
    sites = source.sites()
    if fmt == "parquet":
        enc.to_parquet(out / "encounters.parquet", index=False)
        if sites is not None:
            sites.to_parquet(out / "sites.parquet", index=False)
    else:
        enc.to_csv(out / "encounters.csv", index=False)
        if sites is not None:
            sites.to_csv(out / "sites.csv", index=False)
    for i, chunk in enumerate(source.iter_events()):
        chunk = chunk.copy()
        for col in ("domain", "stream", "concept"):
            if col in chunk.columns:
                chunk[col] = chunk[col].astype(object)
        for col in chunk.columns:
            if chunk[col].dtype == object:
                chunk[col] = chunk[col].where(chunk[col].isna(), chunk[col].astype(str))
        if fmt == "parquet":
            chunk.to_parquet(out / "events" / f"part-{i:05d}.parquet", index=False)
        else:
            chunk.to_csv(out / "events" / f"part-{i:05d}.csv", index=False)
    return out
