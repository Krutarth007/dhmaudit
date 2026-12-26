"""Run an audit: stream a data source, accumulate, aggregate, score."""

from __future__ import annotations

import datetime as _dt
import logging
import platform
import time
from typing import Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ._version import CATALOGUE_VERSION, __version__
from .accumulate import Accumulator
from .adapters.base import DataSource
from .config import AuditConfig, load_overrides
from .indicators import encounter_values, group_values, with_overrides
from .profiles import Profile, resolve_profiles
from .results import AuditResult, build_tables
from .schema import validate_encounters
from .stats import summarise_groups

log = logging.getLogger("dhmaudit")

_ENC_ATTRS = ("patient_id", "unit_id", "period", "los_h", "age", "sex", "group", "died", "expected_risk")

#: A variant transforms the encounter table and each event chunk. It is used
#: to audit several versions of the same data in a single pass (for example
#: the original data and data with injected defects).
ChunkFn = Callable[[pd.DataFrame], pd.DataFrame]
EncounterFn = Callable[[pd.DataFrame], pd.DataFrame]
Variant = Tuple[Optional[EncounterFn], Optional[ChunkFn]]


class MaturityAudit:
    """Configure and run a data-derived digital maturity audit.

    Example
    -------
    >>> from dhmaudit import MaturityAudit, open_source
    >>> source = open_source("eicu", "/data/eicu-2.0")
    >>> result = MaturityAudit(window_hours=24, group_by=["site_id"]).run(source)
    >>> result.stages.head()

    Parameters
    ----------
    config:
        An :class:`AuditConfig`. Keyword arguments override its fields.
    indicator_overrides:
        Threshold overrides, for example ``{"TML02": {"floor": 0.4}}``.
    profiles:
        Additional or replacement fitness-for-purpose profiles.
    config_file:
        JSON or YAML file with ``audit``, ``indicators`` and ``profiles``
        sections.
    """

    def __init__(self, config: Optional[AuditConfig] = None,
                 indicator_overrides: Optional[Mapping[str, Mapping[str, object]]] = None,
                 profiles: Optional[Mapping[str, Union[Profile, Mapping[str, object]]]] = None,
                 config_file=None, **kwargs) -> None:
        file_cfg = load_overrides(config_file)
        base = config.to_dict() if config is not None else {}
        merged = {**base, **dict(file_cfg.get("audit", {}) or {}), **kwargs}
        self.config = AuditConfig(**merged)
        overrides = {**dict(file_cfg.get("indicators", {}) or {}), **dict(indicator_overrides or {})}
        self.overrides = overrides
        self.catalogue = with_overrides(overrides)
        custom = dict(file_cfg.get("profiles", {}) or {})
        prof_objects: Dict[str, Profile] = {}
        for name, spec in dict(profiles or {}).items():
            if isinstance(spec, Profile):
                prof_objects[name] = spec
            else:
                custom[name] = spec
        self.profiles = {**resolve_profiles(custom), **prof_objects}

    # ------------------------------------------------------------------
    def run(self, source: DataSource) -> AuditResult:
        """Audit a data source and return an :class:`AuditResult`."""
        return self.run_variants(source, {"original": (None, None)})["original"]

    def run_variants(self, source: DataSource, variants: Mapping[str, Variant]) -> Dict[str, AuditResult]:
        """Audit several transformed versions of one source in a single pass.

        The source is read once; each chunk is passed through every variant's
        chunk function before accumulation. This keeps sensitivity and
        defect-injection analyses affordable on large databases.
        """
        cfg = self.config
        started = time.time()
        base_enc = validate_encounters(source.encounters())
        if base_enc.empty:
            raise ValueError("The data source returned no encounters")
        sites = source.sites()
        states = {}
        for name, (enc_fn, chunk_fn) in variants.items():
            enc = validate_encounters(enc_fn(base_enc.copy())) if enc_fn is not None else base_enc
            states[name] = (enc, chunk_fn, Accumulator(enc, cfg))
        n_chunks = 0
        last_report = started
        for chunk in source.iter_events():
            for name, (_enc, chunk_fn, acc) in states.items():
                acc.update(chunk_fn(chunk) if chunk_fn is not None else chunk)
            n_chunks += 1
            if cfg.verbose and time.time() - last_report > 30:
                total = next(iter(states.values()))[2].total
                log.info("dhmaudit: %s events processed (%.0f events/s)", f"{total:,}",
                         total / max(time.time() - started, 1e-9))
                last_report = time.time()
            if cfg.max_chunks is not None and n_chunks >= cfg.max_chunks:
                log.warning("dhmaudit: stopped after max_chunks=%s; results cover part of the data", cfg.max_chunks)
                break
        try:
            describe = source.describe()
        except Exception as exc:  # describing the source must never fail an audit
            describe = {"error": str(exc)}
        results = {}
        for name, (enc, _fn, acc) in states.items():
            results[name] = self._finish(acc, enc, sites, describe, started, n_chunks,
                                         variant=None if len(states) == 1 else name)
        return results

    # ------------------------------------------------------------------
    def _finish(self, acc: Accumulator, enc: pd.DataFrame, sites: Optional[pd.DataFrame], describe: Dict,
                started: float, n_chunks: int, variant: Optional[str] = None) -> AuditResult:
        cfg = self.config
        stats = acc.finalize()
        enc_vals = encounter_values(stats, enc, self.catalogue)
        rng = np.random.default_rng(cfg.seed)
        G = len(stats.group_table)
        arrays = summarise_groups(enc_vals.to_numpy(dtype=float), stats.group_codes, G, cfg.bootstrap,
                                  cfg.ci_level, rng)
        gvals = group_values(stats, enc, enc_vals, cfg, rng)
        keep = ["encounter_id", *[c for c in cfg.group_by if c != "encounter_id"]]
        metrics = enc[keep].copy()
        for col in _ENC_ATTRS:
            if col in enc.columns and col not in metrics.columns:
                metrics[col] = enc[col].to_numpy()
        metrics = pd.concat([metrics.reset_index(drop=True), enc_vals.reset_index(drop=True)], axis=1)
        metrics["n_events"] = stats.counters["n_events"]
        indicators, groups = build_tables(stats, enc_vals, arrays, gvals, self.catalogue, cfg, sites)
        warnings: List[str] = []
        if stats.total_events == 0:
            warnings.append("No events were read; check the data folder and table names.")
        unlinked_share = stats.unlinked_events / stats.total_events if stats.total_events else 0.0
        if unlinked_share > 0.05:
            warnings.append(f"{unlinked_share:.1%} of events could not be linked to an encounter.")
        small = int((groups["n_encounters"] < cfg.min_encounters).sum())
        if small:
            warnings.append(f"{small} group(s) have fewer than {cfg.min_encounters} encounters; interpret with care.")
        summary = {
            "package": "dhmaudit", "package_version": __version__, "catalogue_version": CATALOGUE_VERSION,
            "run_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "runtime_seconds": round(time.time() - started, 2),
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "source": describe, "config": cfg.to_dict(), "indicator_overrides": self.overrides,
            "variant": variant, "n_encounters": int(len(enc)), "n_groups": int(G),
            "events_read": int(stats.total_events), "events_unlinked": int(stats.unlinked_events),
            "chunks": n_chunks, "events_by_table": {k: int(v) for k, v in stats.table_rows.items()},
            "events_by_stream": stats.stream_rows, "events_by_domain": stats.domain_rows, "warnings": warnings,
        }
        for w in warnings:
            log.warning("dhmaudit: %s", w)
        return AuditResult.from_parts(indicators=indicators, groups=groups, encounter_metrics=metrics,
                                      summary=summary, group_cols=list(cfg.group_by), catalogue=self.catalogue,
                                      profiles=self.profiles, config=cfg)


def audit(source: DataSource, **kwargs) -> AuditResult:
    """One-line audit: ``audit(open_source("eicu", path), window_hours=24)``."""
    return MaturityAudit(**kwargs).run(source)
