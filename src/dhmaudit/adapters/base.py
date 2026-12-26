"""Base classes shared by all data source adapters."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import PathLike, file_fingerprint, find_table, iter_table, read_table
from ..schema import DOMAINS, DOMAIN_INDEX, STREAMS, validate_encounters

log = logging.getLogger("dhmaudit")


class DataSource(ABC):
    """Interface implemented by every adapter.

    A data source exposes an encounter table, an optional site table and a
    stream of canonical event chunks. Sources never need to fit in memory:
    :meth:`iter_events` yields one chunk at a time.
    """

    #: Short registry name, for example ``"mimic-iv"``.
    name: str = "source"
    #: Human readable description.
    title: str = "Data source"

    @abstractmethod
    def encounters(self) -> pd.DataFrame:
        """Encounter table in the canonical schema."""

    def sites(self) -> Optional[pd.DataFrame]:
        """Optional site attribute table (one row per ``site_id``)."""
        return None

    @abstractmethod
    def iter_events(self) -> Iterator[pd.DataFrame]:
        """Yield canonical event chunks."""

    def describe(self) -> Dict[str, object]:
        """Metadata recorded in the audit provenance."""
        return {"adapter": self.name, "title": self.title}


def make_events(n: int, **columns) -> pd.DataFrame:
    """Build a canonical event frame of length ``n`` from arrays or scalars.

    ``domain`` and ``stream`` may be given as a single string, which is
    broadcast as a memory-efficient categorical. ``concept`` may be an array
    of concept keys (or ``None``) or an array of integer codes.
    """
    data: Dict[str, object] = {}
    for key, value in columns.items():
        if value is None:
            continue
        if key == "domain":
            data[key] = _categorical(value, DOMAINS, n)
        elif key == "stream":
            data[key] = _categorical(value, STREAMS, n)
        elif key == "concept":
            arr = value
            if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.integer):
                data[key] = pd.Categorical.from_codes(arr.astype(np.int16), categories=list(C.CONCEPT_KEYS))
            else:
                data[key] = C.to_concept_categorical(pd.Series(arr, copy=False).astype(object))
        elif np.isscalar(value):
            data[key] = np.full(n, value, dtype=object if isinstance(value, str) else float)
        else:
            data[key] = np.asarray(value) if not isinstance(value, (pd.Series, pd.Categorical)) else value
    frame = pd.DataFrame({k: (v.to_numpy() if isinstance(v, pd.Series) else v) for k, v in data.items()})
    return frame


def _categorical(value, categories, n) -> pd.Categorical:
    if isinstance(value, str):
        code = categories.index(value)
        return pd.Categorical.from_codes(np.full(n, code, dtype=np.int8), categories=list(categories))
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
        return pd.Categorical.from_codes(value.astype(np.int8), categories=list(categories))
    return pd.Categorical(pd.Series(value, copy=False).astype(object), categories=list(categories))


def lookup_array(mapping: Mapping[int, str], keys: Sequence[str], size: Optional[int] = None) -> np.ndarray:
    """Dense integer lookup table from numeric source codes to category codes."""
    index = {k: i for i, k in enumerate(keys)}
    top = int(max(mapping)) + 1 if mapping else 1
    size = max(size or 0, top)
    lut = np.full(size, -1, dtype=np.int16)
    for code, key in mapping.items():
        if key in index:
            lut[int(code)] = index[key]
    return lut


def apply_lookup(lut: np.ndarray, values: pd.Series) -> np.ndarray:
    """Vectorised lookup of integer-like codes (missing or out of range -> -1)."""
    arr = pd.to_numeric(pd.Series(values, copy=False), errors="coerce").to_numpy(dtype=float)
    out = np.full(arr.shape, -1, dtype=np.int16)
    ok = np.isfinite(arr) & (arr >= 0) & (arr < lut.size)
    out[ok] = lut[arr[ok].astype(np.int64)]
    return out


def as_id(values: pd.Series) -> pd.Series:
    """Normalise identifier columns read as float or text to strings."""
    s = pd.Series(values, copy=False)
    if pd.api.types.is_float_dtype(s):
        mask = s.notna()
        out = pd.Series(np.nan, index=s.index, dtype=object)
        out[mask] = s[mask].astype(np.int64).astype(str)
        return out
    out = s.astype(object)
    return out.where(s.notna(), np.nan)


class TableAdapter(DataSource):
    """Base class for adapters that read a collection of tables from disk.

    Parameters
    ----------
    root:
        Folder containing the source tables.
    extra_roots:
        Additional folders searched before ``root`` (for example a folder of
        Parquet conversions of the same tables).
    tables:
        Event tables to read. ``None`` uses the adapter defaults, ``"all"``
        reads every supported table.
    chunksize:
        Rows per chunk when streaming large tables.
    event_window_hours:
        If set, events later than this many hours after encounter start (or
        more than ``pre_window_hours`` before it) are dropped while reading.
        Useful to keep very large databases fast on modest hardware.
    sample_encounters:
        Audit a random subset of this many encounters (pilot runs).
    encounter_ids:
        Audit only these encounters.
    seed:
        Random seed used for ``sample_encounters``.
    """

    default_tables: Sequence[str] = ()
    optional_tables: Sequence[str] = ()
    subdirs: Sequence[str] = ("",)

    def __init__(
        self,
        root: PathLike,
        extra_roots: Sequence[PathLike] = (),
        tables: Union[None, str, Sequence[str]] = None,
        chunksize: int = 500_000,
        event_window_hours: Optional[float] = None,
        pre_window_hours: float = 72.0,
        sample_encounters: Optional[int] = None,
        encounter_ids: Optional[Iterable] = None,
        seed: int = 0,
        encoding: Optional[str] = None,
        prefer: str = "parquet",
        verbose: bool = False,
    ) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Data folder not found: {self.root}")
        self.roots: List[Path] = [Path(r) for r in extra_roots] + [self.root]
        if tables is None:
            self.tables = list(self.default_tables)
        elif isinstance(tables, str):
            self.tables = list(self.default_tables) + list(self.optional_tables) if tables == "all" else [tables]
        else:
            self.tables = list(tables)
        unknown = [t for t in self.tables if t not in tuple(self.default_tables) + tuple(self.optional_tables)]
        if unknown:
            raise ValueError(f"{self.name}: unsupported tables {unknown}. "
                             f"Supported: {list(self.default_tables) + list(self.optional_tables)}")
        self.chunksize = int(chunksize)
        self.event_window_hours = event_window_hours
        self.pre_window_hours = float(pre_window_hours)
        self.sample_encounters = sample_encounters
        self.encounter_ids = None if encounter_ids is None else list(encounter_ids)
        self.seed = seed
        self.encoding = encoding
        self.prefer = prefer
        self.verbose = verbose
        self._encounters: Optional[pd.DataFrame] = None
        self._used_paths: Dict[str, Path] = {}
        self._missing_tables: List[str] = []
        self._rows_read: Dict[str, int] = {}

    # -- file helpers -----------------------------------------------------
    def path(self, table: str, required: bool = False) -> Optional[Path]:
        p = find_table(self.roots, table, subdirs=self.subdirs, prefer=self.prefer)
        if p is None:
            if required:
                raise FileNotFoundError(
                    f"{self.title}: table '{table}' not found under {[str(r) for r in self.roots]} "
                    f"(searched sub-folders {list(self.subdirs)})"
                )
            if table not in self._missing_tables:
                self._missing_tables.append(table)
            return None
        self._used_paths[table] = p
        return p

    def read_small(self, table: str, columns: Sequence[str], dtypes: Optional[Mapping[str, str]] = None,
                   required: bool = True) -> Optional[pd.DataFrame]:
        p = self.path(table, required=required)
        if p is None:
            return None
        return read_table(p, columns=columns, dtypes=dtypes, encoding=self.encoding)

    def stream(self, table: str, columns: Sequence[str], dtypes: Optional[Mapping[str, str]] = None
               ) -> Iterator[pd.DataFrame]:
        p = self.path(table)
        if p is None:
            log.warning("%s: table '%s' not found, skipped", self.title, table)
            return
        yield from iter_table(p, columns=columns, dtypes=dtypes, chunksize=self.chunksize, encoding=self.encoding)

    # -- encounter selection ---------------------------------------------
    def encounters(self) -> pd.DataFrame:
        if self._encounters is None:
            enc = validate_encounters(self.build_encounters())
            if self.encounter_ids is not None:
                wanted = set(self.encounter_ids)
                enc = enc[enc["encounter_id"].isin(wanted)].reset_index(drop=True)
            if self.sample_encounters is not None and len(enc) > self.sample_encounters:
                enc = enc.sample(n=int(self.sample_encounters), random_state=self.seed).reset_index(drop=True)
            self._encounters = enc
            self._selected = pd.Index(enc["encounter_id"])
            self._restricted = self.encounter_ids is not None or self.sample_encounters is not None
        return self._encounters

    @abstractmethod
    def build_encounters(self) -> pd.DataFrame:
        """Build the encounter table from source files."""

    # -- event streaming ---------------------------------------------------
    def iter_events(self) -> Iterator[pd.DataFrame]:
        self.encounters()
        for table in self.tables:
            handler: Callable[[], Iterator[pd.DataFrame]] = getattr(self, f"events_{table}")
            started = time.time()
            rows = 0
            for chunk in handler():
                if chunk is None or len(chunk) == 0:
                    continue
                chunk = self._post_process(chunk, table)
                if len(chunk) == 0:
                    continue
                rows += len(chunk)
                yield chunk
            self._rows_read[table] = self._rows_read.get(table, 0) + rows
            if self.verbose:
                log.info("%s: %s produced %s events in %.1fs", self.name, table, f"{rows:,}", time.time() - started)

    def _post_process(self, chunk: pd.DataFrame, table: str) -> pd.DataFrame:
        if self._restricted:
            chunk = chunk[chunk["encounter_id"].isin(self._selected)]
        if self.event_window_hours is not None and "t_event_h" in chunk.columns:
            t = chunk["t_event_h"].to_numpy(dtype=float)
            keep = np.isnan(t) | ((t >= -self.pre_window_hours) & (t <= self.event_window_hours))
            chunk = chunk[keep]
        if "source_table" not in chunk.columns:
            chunk = chunk.assign(source_table=table)
        return chunk

    def describe(self) -> Dict[str, object]:
        manifest = []
        for table, p in sorted(self._used_paths.items()):
            try:
                fp = file_fingerprint(p)
            except OSError:
                fp = {"path": str(p)}
            fp["table"] = table
            fp["rows_emitted"] = self._rows_read.get(table)
            manifest.append(fp)
        return {
            "adapter": self.name,
            "title": self.title,
            "root": str(self.root),
            "tables_requested": list(self.tables),
            "tables_missing": list(self._missing_tables),
            "event_window_hours": self.event_window_hours,
            "sample_encounters": self.sample_encounters,
            "manifest": manifest,
        }


def concept_domain_codes(concept_codes: np.ndarray, default_domain: str) -> np.ndarray:
    """Domain codes derived from concept codes, falling back to a default."""
    lut = np.array([DOMAIN_INDEX[c.domain if c.domain in DOMAIN_INDEX else "other"] for c in C.CONCEPTS],
                   dtype=np.int8)
    out = np.full(concept_codes.shape, DOMAIN_INDEX[default_domain], dtype=np.int8)
    ok = concept_codes >= 0
    out[ok] = lut[concept_codes[ok]]
    return out
