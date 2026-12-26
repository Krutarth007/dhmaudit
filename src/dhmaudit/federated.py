"""Aggregate-only sharing and network benchmarking.

Each organisation runs the audit locally and shares only an aggregate
summary: group sizes, indicator values with confidence intervals and the
sufficient statistics (count, mean, sum of squared deviations) needed to
estimate between-site variance. No encounter-level data leave the
organisation, small cells are suppressed, and summaries from many
organisations can be combined into one benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Union

import numpy as np
import pandas as pd

from ._version import CATALOGUE_VERSION, __version__
from .config import AuditConfig
from .indicators import with_overrides
from .profiles import resolve_profiles
from .stats import icc_from_moments

FORMAT = "dhmaudit-federated-summary"
FORMAT_VERSION = 1

_SHARED_SITE_ATTRS_EXCLUDE = {"n_encounters", "n_events"}


def _clean(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value if isinstance(value, (int, str, bool)) else str(value)


def to_federated(result, min_cell: int = 10, node: Optional[str] = None) -> Dict[str, object]:
    """Aggregate-only summary of an :class:`~dhmaudit.results.AuditResult`.

    Groups with fewer than ``min_cell`` encounters are removed, and indicator
    values computed from fewer than ``min_cell`` encounters are suppressed.
    """
    group_cols = list(result.group_cols)
    em = result.encounter_metrics
    groups_out: List[Dict[str, object]] = []
    suppressed = 0
    enc_ids = [i.id for i in result.catalogue if i.level == "encounter" and i.id in em.columns]
    if len(em):
        key_frame = em[group_cols].astype(object).where(em[group_cols].notna(), "(missing)").astype(str)
        em_keys = key_frame.agg("␟".join, axis=1) if len(group_cols) > 1 else key_frame[group_cols[0]]
    else:
        em_keys = pd.Series([], dtype=str)
    for _, grow in result.groups.iterrows():
        keys = {c: _clean(grow[c]) for c in group_cols}
        n = int(grow["n_encounters"])
        if n < min_cell:
            suppressed += 1
            continue
        key = "␟".join(str(grow[c]) if pd.notna(grow[c]) else "(missing)" for c in group_cols)
        mask = (em_keys == key).to_numpy() if len(em_keys) else np.zeros(0, dtype=bool)
        sub = result.indicators
        for c in group_cols:
            sub = sub[sub[c].astype(str) == str(grow[c])]
        indicators = {}
        for _, r in sub.iterrows():
            ok = bool(r["assessable"]) and int(r["n_encounters"]) >= min_cell
            entry = {
                "value": _clean(r["value"]) if ok else None,
                "ci_low": _clean(r["ci_low"]) if ok else None,
                "ci_high": _clean(r["ci_high"]) if ok else None,
                "n": int(r["n_encounters"]) if ok else 0,
                "reason": "" if ok else (r["reason"] or f"Fewer than {min_cell} encounters"),
            }
            if ok and r["indicator"] in enc_ids and mask.any():
                x = em.loc[mask, r["indicator"]].to_numpy(dtype=float)
                x = x[np.isfinite(x)]
                if x.size >= min_cell:
                    entry["moments"] = {"n": int(x.size), "mean": float(x.mean()),
                                        "ss": float(((x - x.mean()) ** 2).sum())}
            indicators[r["indicator"]] = entry
        attrs = {k: _clean(v) for k, v in grow.items() if k not in group_cols and k not in _SHARED_SITE_ATTRS_EXCLUDE}
        groups_out.append({"keys": keys, "n_encounters": n, "n_events": int(grow.get("n_events", 0) or 0),
                           "attributes": attrs, "indicators": indicators})
    source = result.summary.get("source", {}) or {}
    return {
        "format": FORMAT, "format_version": FORMAT_VERSION, "node": node or source.get("adapter", "node"),
        "package_version": __version__, "catalogue_version": result.summary.get("catalogue_version", CATALOGUE_VERSION),
        "created_utc": result.summary.get("run_utc"), "group_cols": group_cols, "min_cell": int(min_cell),
        "groups_suppressed": suppressed, "config": result.config.to_dict(),
        "indicator_overrides": result.summary.get("indicator_overrides") or {},
        "source": {"adapter": source.get("adapter"), "title": source.get("title")},
        "groups": groups_out,
    }


def save_federated(summary: Mapping[str, object], path: Union[str, Path]) -> Path:
    """Write a federated summary to JSON."""
    p = Path(path)
    p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_federated(path: Union[str, Path]) -> Dict[str, object]:
    """Read and check a federated summary."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a dhmaudit federated summary")
    if int(data.get("format_version", 0)) > FORMAT_VERSION:
        raise ValueError(f"{path} was written by a newer dhmaudit; please upgrade")
    return data


def combine_federated(summaries: Iterable[Union[Mapping[str, object], str, Path]],
                      indicator_overrides: Optional[Mapping[str, Mapping[str, object]]] = None,
                      profiles: Optional[Mapping[str, Mapping[str, object]]] = None,
                      min_encounters: int = 30):
    """Combine federated summaries from several organisations into one result.

    The combined :class:`~dhmaudit.results.AuditResult` has a ``node``
    grouping column in front of the original grouping columns. Scores,
    stages and profile verdicts are recomputed with one shared catalogue so
    that every node is judged by the same thresholds, and the between-group
    variance is estimated from the shared sufficient statistics.
    """
    from .results import AuditResult

    loaded = [load_federated(s) if isinstance(s, (str, Path)) else dict(s) for s in summaries]
    if not loaded:
        raise ValueError("No summaries to combine")
    versions = {d.get("catalogue_version") for d in loaded}
    names = []
    for i, d in enumerate(loaded):
        name = str(d.get("node") or f"node{i + 1}")
        while name in names:
            name = f"{name}-{i + 1}"
        names.append(name)
    base_cols = list(loaded[0]["group_cols"])
    group_cols = ["node"] + base_cols
    catalogue = with_overrides(indicator_overrides) if indicator_overrides else with_overrides(None)
    by_id = {i.id: i for i in catalogue}
    rows, grows, moments = [], [], []
    for name, d in zip(names, loaded):
        if list(d["group_cols"]) != base_cols:
            raise ValueError(f"Node {name} grouped by {d['group_cols']}, expected {base_cols}")
        for g in d["groups"]:
            keys = {"node": name, **{c: (None if g["keys"].get(c) is None else str(g["keys"].get(c)))
                                     for c in base_cols}}
            grows.append({**keys, "n_encounters": g["n_encounters"], "n_events": g.get("n_events", 0),
                          **{k: v for k, v in (g.get("attributes") or {}).items() if k not in keys}})
            for ind_id, e in g["indicators"].items():
                ind = by_id.get(ind_id)
                if ind is None:
                    continue
                value = e.get("value")
                ok = value is not None
                rows.append({**keys, "indicator": ind_id, "key": ind.key, "name": ind.name,
                             "dimension": ind.dimension, "value": float(value) if ok else np.nan,
                             "ci_low": float(e["ci_low"]) if e.get("ci_low") is not None else np.nan,
                             "ci_high": float(e["ci_high"]) if e.get("ci_high") is not None else np.nan,
                             "pooled": np.nan, "n_encounters": int(e.get("n", 0)), "denominator": np.nan,
                             "assessable": ok, "reason": "" if ok else e.get("reason", ""), "unit": ind.unit,
                             "direction": ind.direction})
                if e.get("moments"):
                    m = e["moments"]
                    moments.append({"indicator": ind_id, "n": m["n"], "mean": m["mean"], "ss": m["ss"]})
    indicators = pd.DataFrame(rows)
    groups = pd.DataFrame(grows)
    if moments:
        mf = pd.DataFrame(moments)
        variance = pd.DataFrame([
            {"indicator": k, **icc_from_moments(f["n"], f["mean"], f["ss"], min_encounters)}
            for k, f in mf.groupby("indicator", sort=False)
        ])
    else:
        variance = pd.DataFrame(columns=["indicator", "icc", "eta2", "n_groups", "n"])
    cfg_dict = dict(loaded[0].get("config") or {})
    cfg_dict["group_by"] = group_cols
    cfg = AuditConfig(**cfg_dict)
    profs = resolve_profiles(profiles)
    summary = {
        "package": "dhmaudit", "package_version": __version__, "catalogue_version": CATALOGUE_VERSION,
        "source": {"adapter": "federated", "nodes": names,
                   "node_catalogue_versions": sorted(v for v in versions if v)},
        "indicator_overrides": dict(indicator_overrides or {}), "n_encounters": int(groups["n_encounters"].sum()),
        "n_groups": int(len(groups)), "events_read": int(groups["n_events"].sum()), "warnings": [],
    }
    if len(versions) > 1:
        summary["warnings"].append(f"Nodes used different catalogue versions: {sorted(map(str, versions))}")
    em = pd.DataFrame(columns=group_cols)
    result = AuditResult.from_parts(indicators=indicators, groups=groups, encounter_metrics=em, summary=summary,
                                    group_cols=group_cols, catalogue=catalogue, profiles=profs, config=cfg)
    result.variance = variance
    return result


def network_position(result, measure: str = "profile:general") -> pd.DataFrame:
    """Percentile rank of each group within the network for one measure."""
    table = result.measure(measure).copy()
    col = measure
    table["rank"] = table[col].rank(ascending=False, method="min")
    table["percentile"] = table[col].rank(pct=True) * 100
    table["network_median"] = table[col].median()
    return table.sort_values("rank")
