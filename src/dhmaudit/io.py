"""File discovery and memory-bounded table readers.

Clinical databases are distributed in many layouts. :func:`find_table`
resolves a logical table name (``"chartevents"``) to a file regardless of
whether it is stored as

* ``chartevents.parquet`` (file or partitioned directory),
* ``chartevents.csv`` or ``chartevents.csv.gz``,
* a folder named ``chartevents.csv`` that contains the actual CSV file
  (a layout produced by some download and extraction tools), or
* any of the above inside sub-folders such as ``hosp`` and ``icu``,

using case-insensitive matching. :func:`iter_table` then streams the table
in chunks with only the requested columns, so that tables with hundreds of
millions of rows can be audited on an ordinary laptop.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

PathLike = Union[str, os.PathLike]

_CSV_SUFFIXES = (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt", ".csv.zip", ".csv.bz2")
_PARQUET_SUFFIXES = (".parquet", ".pq")
_dir_cache: Dict[str, Dict[str, Path]] = {}


def _listing(directory: Path) -> Dict[str, Path]:
    key = str(directory)
    if key not in _dir_cache:
        try:
            _dir_cache[key] = {p.name.lower(): p for p in directory.iterdir()}
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            _dir_cache[key] = {}
    return _dir_cache[key]


def clear_cache() -> None:
    """Forget cached directory listings (useful after files were added)."""
    _dir_cache.clear()


def _inside(folder: Path, name: str) -> Optional[Path]:
    """Return the data file stored inside a folder named after a table."""
    entries = _listing(folder)
    for suffix in _PARQUET_SUFFIXES + _CSV_SUFFIXES:
        hit = entries.get(f"{name}{suffix}")
        if hit is not None and hit.is_file():
            return hit
    parquet_parts = [p for n, p in entries.items() if n.endswith(_PARQUET_SUFFIXES) and p.is_file()]
    if parquet_parts:
        return folder
    csv_files = sorted(p for n, p in entries.items() if n.endswith(_CSV_SUFFIXES) and p.is_file())
    if len(csv_files) == 1:
        return csv_files[0]
    return None


def find_table(
    roots: Union[PathLike, Sequence[PathLike]],
    name: str,
    subdirs: Sequence[str] = ("",),
    prefer: str = "parquet",
) -> Optional[Path]:
    """Locate the file that stores a logical table.

    Parameters
    ----------
    roots:
        One or more root folders. Earlier roots take precedence, which makes
        it easy to put a folder of converted Parquet files in front of the
        original CSV release.
    name:
        Logical table name, matched case-insensitively.
    subdirs:
        Sub-folders to search inside each root (``""`` is the root itself).
    prefer:
        ``"parquet"`` or ``"csv"``: which format wins when both exist in the
        same folder.
    """
    if isinstance(roots, (str, os.PathLike)):
        roots = [roots]
    lname = name.lower()
    order = (_PARQUET_SUFFIXES + _CSV_SUFFIXES) if prefer == "parquet" else (_CSV_SUFFIXES + _PARQUET_SUFFIXES)
    for root in roots:
        root = Path(root)
        for sub in subdirs:
            folder = root / sub if sub else root
            entries = _listing(folder)
            if not entries:
                continue
            for suffix in order:
                hit = entries.get(f"{lname}{suffix}")
                if hit is None:
                    continue
                if hit.is_file():
                    return hit
                if hit.is_dir():
                    inner = _inside(hit, lname)
                    if inner is not None:
                        return inner
            hit = entries.get(lname)
            if hit is not None and hit.is_dir():
                inner = _inside(hit, lname)
                if inner is not None:
                    return inner
    return None


def detect_encoding(path: PathLike, sample_bytes: int = 1 << 20) -> str:
    """Best-effort text encoding detection for CSV files.

    UTF-8 (with or without byte order mark) is tried first, then GB18030
    (a superset of GBK/GB2312 used by many Chinese hospital systems), then
    Latin-1, which never fails.
    """
    path = Path(path)
    if str(path).lower().endswith((".gz", ".zip", ".bz2")):
        return "utf-8"
    with open(path, "rb") as fh:
        raw = fh.read(sample_bytes)
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    for enc in ("utf-8", "gb18030"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError as exc:
            # A multi-byte character may be cut at the end of the sample.
            if exc.start >= len(raw) - 4:
                return enc
    return "latin-1"


def _is_parquet(path: Path) -> bool:
    if path.is_dir():
        return True
    return path.name.lower().endswith(_PARQUET_SUFFIXES)


def _separator(path: Path) -> str:
    return "\t" if ".tsv" in path.name.lower() else ","


def read_columns(path: PathLike, encoding: Optional[str] = None) -> List[str]:
    """Column names of a table file (original spelling)."""
    path = Path(path)
    if _is_parquet(path):
        import pyarrow.parquet as pq
        import pyarrow.dataset as ds

        if path.is_dir():
            return list(ds.dataset(str(path), format="parquet").schema.names)
        return list(pq.ParquetFile(str(path)).schema_arrow.names)
    enc = encoding or detect_encoding(path)
    header = pd.read_csv(path, nrows=0, encoding=enc, sep=_separator(path))
    return [str(c) for c in header.columns]


def _resolve_columns(available: Sequence[str], wanted: Optional[Sequence[str]]) -> Dict[str, str]:
    """Map lower-case wanted names to the spelling used in the file."""
    lower = {c.lower().strip(): c for c in available}
    if wanted is None:
        return {c.lower().strip(): c for c in available}
    out = {}
    for w in wanted:
        actual = lower.get(w.lower())
        if actual is not None:
            out[w.lower()] = actual
    return out


_DTYPE_ALIASES = {"str": str, "string": str, "text": str, "float": "float64", "int": "float64", "num": "float64"}


def iter_table(
    path: PathLike,
    columns: Optional[Sequence[str]] = None,
    dtypes: Optional[Mapping[str, str]] = None,
    chunksize: int = 500_000,
    encoding: Optional[str] = None,
    na_values: Optional[Sequence[str]] = None,
) -> Iterator[pd.DataFrame]:
    """Stream a CSV or Parquet table in chunks.

    Column names are matched case-insensitively and returned in lower case.
    Requested columns that do not exist are silently skipped; callers check
    for the columns they need. ``dtypes`` maps lower-case column names to
    ``"str"`` or ``"float"``.
    """
    path = Path(path)
    dtypes = {k.lower(): _DTYPE_ALIASES.get(v, v) for k, v in (dtypes or {}).items()}
    if _is_parquet(path):
        yield from _iter_parquet(path, columns, dtypes, chunksize)
        return
    enc = encoding or detect_encoding(path)
    available = read_columns(path, enc)
    mapping = _resolve_columns(available, columns)
    if not mapping:
        return
    actual_cols = list(mapping.values())
    dtype_actual = {mapping[k]: v for k, v in dtypes.items() if k in mapping}
    rename = {v: k for k, v in mapping.items()}
    reader = pd.read_csv(
        path,
        usecols=actual_cols,
        dtype=dtype_actual or None,
        chunksize=chunksize,
        encoding=enc,
        sep=_separator(path),
        na_values=list(na_values) if na_values else None,
        keep_default_na=True,
        low_memory=False,
        on_bad_lines="warn",
    )
    with reader:
        for chunk in reader:
            yield chunk.rename(columns=rename)


def _iter_parquet(path: Path, columns, dtypes, chunksize) -> Iterator[pd.DataFrame]:
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:  # pragma: no cover - dependency declared in pyproject
        raise ImportError("Reading Parquet files requires pyarrow (pip install pyarrow)") from exc
    dataset = ds.dataset(str(path), format="parquet")
    mapping = _resolve_columns(dataset.schema.names, columns)
    if not mapping:
        return
    rename = {v: k for k, v in mapping.items()}
    scanner = dataset.scanner(columns=list(mapping.values()), batch_size=chunksize)
    for batch in scanner.to_batches():
        if batch.num_rows == 0:
            continue
        frame = batch.to_pandas().rename(columns=rename)
        for col, kind in dtypes.items():
            if col not in frame.columns:
                continue
            series = frame[col]
            if kind is str:
                if (pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_object_dtype(series)
                        or pd.api.types.is_string_dtype(series)):
                    continue
                mask = series.notna()
                if pd.api.types.is_float_dtype(series) and np.allclose(series[mask], np.round(series[mask])):
                    frame[col] = series.astype("Int64").astype(str).where(mask, np.nan)
                else:
                    frame[col] = series.astype(str).where(mask, np.nan)
            elif kind == "float64":
                frame[col] = pd.to_numeric(series, errors="coerce").astype("float64")
        yield frame


def read_table(path: PathLike, columns=None, dtypes=None, encoding=None, na_values=None) -> pd.DataFrame:
    """Read a whole (small) table into memory."""
    parts = list(iter_table(path, columns, dtypes, chunksize=1_000_000, encoding=encoding, na_values=na_values))
    if not parts:
        cols = [c.lower() for c in columns] if columns else []
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)


def file_fingerprint(path: PathLike, full: bool = False, block: int = 1 << 16) -> Dict[str, object]:
    """Reproducibility fingerprint of an input file.

    By default the SHA-256 digest covers the file size, the first and last
    64 KiB, which detects almost every change at negligible cost. With
    ``full=True`` the whole file is hashed.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file())
        digest = hashlib.sha256()
        size = 0
        for f in files:
            sub = file_fingerprint(f, full=full, block=block)
            digest.update(str(sub["sha256"]).encode())
            size += int(sub["size"])
        return {"path": str(path), "size": size, "sha256": digest.hexdigest(), "scope": "directory"}
    stat = path.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode())
    with open(path, "rb") as fh:
        if full:
            for piece in iter(lambda: fh.read(1 << 20), b""):
                digest.update(piece)
        else:
            digest.update(fh.read(block))
            if stat.st_size > 2 * block:
                fh.seek(-block, os.SEEK_END)
                digest.update(fh.read(block))
    return {
        "path": str(path),
        "size": int(stat.st_size),
        "sha256": digest.hexdigest(),
        "scope": "full" if full else "head-tail",
    }


# ---------------------------------------------------------------------------
# Value parsing helpers used by adapters
# ---------------------------------------------------------------------------

_NUMBER_RE = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"


def parse_numeric(values: pd.Series) -> pd.Series:
    """Parse numbers from text, tolerating ``"<0.1"``, ``"1,234"`` or ``" 12 "``.

    Pure numeric strings take a fast path; only the remaining strings are
    parsed with a regular expression.
    """
    s = pd.Series(values, copy=False)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    out = pd.to_numeric(s, errors="coerce")
    todo = out.isna() & s.notna()
    if todo.any():
        sub = s[todo].astype(str).str.replace(",", "", regex=False)
        extracted = sub.str.extract(_NUMBER_RE, expand=False)
        out.loc[todo] = pd.to_numeric(extracted, errors="coerce")
    return out.astype("float64")


def to_datetime(values: pd.Series, fmt: Optional[str] = None) -> pd.Series:
    """Robust datetime parsing (already-parsed values are passed through)."""
    s = pd.Series(values, copy=False)
    if pd.api.types.is_datetime64_any_dtype(s):
        if getattr(s.dt, "tz", None) is not None:
            return s.dt.tz_convert("UTC").dt.tz_localize(None)
        return s
    if fmt is not None:
        out = pd.to_datetime(s, format=fmt, errors="coerce")
        if out.notna().sum() >= 0.5 * s.notna().sum():
            return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = pd.to_datetime(s, errors="coerce", utc=True)
    return out.dt.tz_localize(None)


def hours_between(later: pd.Series, earlier: pd.Series) -> np.ndarray:
    """Difference of two datetime series in hours (NaN where either is missing)."""
    a = pd.to_datetime(pd.Series(later).reset_index(drop=True))
    b = pd.to_datetime(pd.Series(earlier).reset_index(drop=True))
    return ((a - b).dt.total_seconds() / 3600.0).to_numpy(dtype=float)


def clock_minutes(values: pd.Series) -> np.ndarray:
    """Minutes after midnight of datetime values."""
    s = pd.Series(values)
    return (s.dt.hour * 60 + s.dt.minute + s.dt.second / 60.0).to_numpy(dtype=float)


def infer_time_resolution_by_spacing(hours, groups, share: float = 0.9) -> float:
    """Infer the resolution (in minutes) of offsets from the spacing of distinct times within groups.

    Offsets computed from dates without a time of day differ by whole days within a
    patient even when the offsets themselves carry fractions of an hour, which
    :func:`infer_time_resolution` cannot see. Returns 1440 when at least ``share`` of
    the gaps between consecutive distinct times in a group are whole days, 60 when
    they are whole hours, and otherwise the result of :func:`infer_time_resolution`.
    """
    t = pd.to_numeric(pd.Series(hours, copy=False), errors="coerce").to_numpy(dtype=float)
    frame = pd.DataFrame({"g": np.asarray(groups, dtype=object), "t": np.round(t, 4)}).dropna()
    if frame.empty:
        return float("nan")
    frame = frame.drop_duplicates().sort_values(["g", "t"])
    gap = frame.groupby("g", sort=False)["t"].diff().to_numpy(dtype=float)
    gap = gap[np.isfinite(gap) & (gap > 0.01)]
    if gap.size >= 20:
        for res_h, res_min in ((24.0, 1440.0), (1.0, 60.0)):
            m = gap / res_h
            if np.mean(np.abs(m - np.round(m)) * res_h <= 0.02) >= share:
                return res_min
    return infer_time_resolution(pd.Series(t))


def infer_time_resolution(hours: pd.Series) -> float:
    """Infer the resolution (in minutes) of offsets expressed in hours.

    Returns 60 when all offsets are whole hours, 1 when they fall on whole
    minutes, 1/60 when seconds are present and NaN when nothing is known.
    """
    h = pd.Series(hours, copy=False).dropna().to_numpy(dtype=float)
    if h.size == 0:
        return float("nan")
    h = h[: 200_000]
    minutes = h * 60.0
    if np.allclose(h, np.round(h), atol=1e-6):
        return 60.0
    if np.allclose(minutes, np.round(minutes), atol=1e-3):
        return 1.0
    return 1.0 / 60.0
