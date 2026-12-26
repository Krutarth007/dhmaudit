"""Audit results: tidy tables, re-scoring, analyses, persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .accumulate import EncounterStats
from .config import AuditConfig
from .indicators import CATALOGUE, Indicator, catalogue_frame, with_overrides
from .profiles import Profile, profile_from_dict, resolve_profiles
from .scoring import dimension_scores, maturity_stages, profile_verdicts, score_indicators
from .stats import compare_groups, relate, variance_partition, weight_sensitivity


def build_tables(stats: EncounterStats, enc_vals: pd.DataFrame, arrays: Dict[str, np.ndarray],
                 gvals: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], catalogue: Sequence[Indicator],
                 config: AuditConfig, sites: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble the long indicator table and the group table."""
    group_cols = list(config.group_by)
    G = len(stats.group_table)
    codes = stats.group_codes
    n_enc = np.bincount(codes, minlength=G)
    n_events = np.bincount(codes, weights=stats.counters["n_events"], minlength=G)
    col_index = {c: i for i, c in enumerate(enc_vals.columns)}
    rows = []
    group_records = stats.group_table[group_cols].to_dict(orient="records")
    for ind in catalogue:
        if ind.level == "encounter":
            j = col_index[ind.id]
            value, lo, hi, n = arrays["mean"][:, j], arrays["lo"][:, j], arrays["hi"][:, j], arrays["n"][:, j]
        else:
            value, lo, hi = gvals[ind.id]
            n = n_enc
        if ind.numerator is not None:
            num = np.bincount(codes, weights=stats.counters[ind.numerator], minlength=G)
            den = np.bincount(codes, weights=stats.counters[ind.denominator], minlength=G)
            with np.errstate(invalid="ignore", divide="ignore"):
                pooled = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        else:
            pooled = np.full(G, np.nan)
            den = np.full(G, np.nan)
        for g in range(G):
            v = float(value[g])
            ok = np.isfinite(v)
            rows.append({
                **group_records[g],
                "indicator": ind.id, "key": ind.key, "name": ind.name, "dimension": ind.dimension,
                "value": v if ok else np.nan, "ci_low": float(lo[g]) if ok else np.nan,
                "ci_high": float(hi[g]) if ok else np.nan, "pooled": float(pooled[g]) if ok else np.nan,
                "n_encounters": int(n[g]) if ok else 0, "denominator": float(den[g]),
                "assessable": bool(ok), "reason": "" if ok else ind.na_reason,
                "unit": ind.unit, "direction": ind.direction,
            })
    indicators = pd.DataFrame(rows)
    groups = stats.group_table.copy()
    groups["n_encounters"] = n_enc
    groups["n_events"] = n_events.astype(np.int64)
    if sites is not None and "site_id" in group_cols and "site_id" in sites.columns:
        site_attrs = sites.copy()
        site_attrs["site_id"] = site_attrs["site_id"].astype(str)
        groups = groups.merge(site_attrs.drop_duplicates("site_id"), on="site_id", how="left")
    return indicators, groups


@dataclass
class AuditResult:
    """Everything an audit produces.

    Tables
    ------
    indicators:
        One row per group and indicator with value, bootstrap confidence
        interval, pooled event-level value, score, stage and the reason when
        the indicator is not assessable.
    dimensions:
        Mean score per group and dimension.
    stages:
        Cumulative maturity stage per group with stage scores and evidence notes.
    profiles:
        Fitness-for-purpose score and verdict per group and profile.
    variance:
        Share of encounter-level variance between groups per indicator.
    groups:
        Group sizes and site attributes.
    encounter_metrics:
        Encounter-level indicator values (stays on the machine that ran the
        audit; use :meth:`to_federated` to share aggregates only).
    summary:
        Provenance: versions, configuration, input fingerprints, counts, warnings.
    """

    indicators: pd.DataFrame
    dimensions: pd.DataFrame
    stages: pd.DataFrame
    profiles: pd.DataFrame
    variance: pd.DataFrame
    groups: pd.DataFrame
    encounter_metrics: pd.DataFrame
    summary: Dict[str, object]
    group_cols: List[str]
    catalogue: Tuple[Indicator, ...] = CATALOGUE
    profile_defs: Dict[str, Profile] = field(default_factory=resolve_profiles)
    config: AuditConfig = field(default_factory=AuditConfig)

    @classmethod
    def from_parts(cls, indicators: pd.DataFrame, groups: pd.DataFrame, encounter_metrics: pd.DataFrame,
                   summary: Dict[str, object], group_cols: Sequence[str], catalogue: Sequence[Indicator],
                   profiles: Mapping[str, Profile], config: AuditConfig) -> "AuditResult":
        group_cols = list(group_cols)
        scored = score_indicators(indicators, catalogue)
        dims = dimension_scores(scored, group_cols)
        stages = maturity_stages(scored, group_cols, config.stage_threshold, config.stage_min_assessable)
        prof = profile_verdicts(scored, group_cols, profiles)
        enc_cols = [i.id for i in catalogue if i.level == "encounter" and i.id in encounter_metrics.columns]
        if len(groups) >= 2 and enc_cols:
            codes = pd.MultiIndex.from_frame(
                encounter_metrics[group_cols].astype(object).where(encounter_metrics[group_cols].notna(), "(missing)")
            ).factorize()[0]
            variance = variance_partition(encounter_metrics[enc_cols], codes, config.min_encounters)
        else:
            variance = pd.DataFrame(columns=["indicator", "icc", "eta2", "n_groups", "n"])
        return cls(indicators=scored, dimensions=dims, stages=stages, profiles=prof, variance=variance, groups=groups,
                   encounter_metrics=encounter_metrics, summary=summary, group_cols=group_cols,
                   catalogue=tuple(catalogue), profile_defs=dict(profiles), config=config)

    # ------------------------------------------------------------------ views
    def __repr__(self) -> str:
        return (f"AuditResult(groups={len(self.groups)}, encounters={self.summary.get('n_encounters')}, "
                f"events={self.summary.get('events_read')}, group_by={self.group_cols})")

    def scorecard(self, values: str = "score") -> pd.DataFrame:
        """Wide table: one row per group, one column per indicator."""
        return self.indicators.pivot_table(index=self.group_cols, columns="indicator", values=values,
                                           aggfunc="first")

    def measure(self, measure: str = "profile:general") -> pd.DataFrame:
        """Group-level values of a maturity measure.

        ``measure`` may be ``"stage"``, ``"profile:<name>"``,
        ``"dimension:<name>"`` or an indicator id (value) / ``"<id>:score"``.
        """
        cols = self.group_cols
        if measure == "stage":
            return self.stages[cols + ["stage"]].rename(columns={"stage": measure})
        if measure.startswith("profile:"):
            name = measure.split(":", 1)[1]
            sub = self.profiles[self.profiles["profile"] == name]
            return sub[cols + ["score"]].rename(columns={"score": measure})
        if measure.startswith("dimension:"):
            name = measure.split(":", 1)[1]
            sub = self.dimensions[self.dimensions["dimension"] == name]
            return sub[cols + ["score"]].rename(columns={"score": measure})
        ind, _, what = measure.partition(":")
        sub = self.indicators[self.indicators["indicator"] == ind]
        if sub.empty:
            raise KeyError(f"Unknown measure '{measure}'")
        col = "score" if what == "score" else "value"
        return sub[cols + [col]].rename(columns={col: measure})

    def for_group(self, **keys) -> Dict[str, pd.DataFrame]:
        """All tables restricted to one group, e.g. ``for_group(site_id="73")``."""
        def pick(df):
            mask = np.ones(len(df), dtype=bool)
            for k, v in keys.items():
                mask &= df[k].astype(str).to_numpy() == str(v)
            return df[mask]
        return {name: pick(getattr(self, name)) for name in ("indicators", "dimensions", "stages", "profiles", "groups")}

    # ------------------------------------------------------------------ re-scoring
    def rescore(self, indicator_overrides: Optional[Mapping[str, Mapping[str, object]]] = None,
                profiles: Optional[Mapping[str, Mapping[str, object]]] = None,
                stage_threshold: Optional[float] = None) -> "AuditResult":
        """Apply new thresholds or profiles without re-reading the data."""
        catalogue = with_overrides(indicator_overrides) if indicator_overrides else self.catalogue
        profs = dict(self.profile_defs)
        for name, spec in (profiles or {}).items():
            profs[name] = spec if isinstance(spec, Profile) else profile_from_dict(name, spec)
        cfg = AuditConfig(**{**self.config.to_dict(), **({"stage_threshold": stage_threshold}
                                                        if stage_threshold is not None else {})})
        base_cols = [c for c in self.indicators.columns if c not in ("score", "scored", "stage", "floor", "target")]
        return AuditResult.from_parts(self.indicators[base_cols], self.groups, self.encounter_metrics, self.summary,
                                      self.group_cols, catalogue, profs, cfg)

    # ------------------------------------------------------------------ analyses
    def known_groups(self, attribute: str, measure: str = "profile:general") -> Dict[str, object]:
        """Compare a maturity measure across a site attribute (known-groups validity)."""
        table = self.measure(measure).merge(self.groups, on=self.group_cols, how="left")
        if attribute not in table.columns:
            raise KeyError(f"'{attribute}' is not a column of the group table")
        return compare_groups(table, measure, attribute)

    def relate(self, external: pd.DataFrame, metric: str, measure: str = "profile:general",
               method: str = "spearman", bootstrap: int = 1000, seed: int = 0) -> Dict[str, float]:
        """Associate a maturity measure with an external group-level metric.

        ``external`` must contain the grouping columns and ``metric``, for
        example the AUROC of a prediction model computed at each site.
        """
        ext = external.copy()
        for c in self.group_cols:
            ext[c] = ext[c].astype(str)
        table = self.measure(measure)
        for c in self.group_cols:
            table[c] = table[c].astype(str)
        merged = table.merge(ext, on=self.group_cols, how="inner")
        return relate(merged, measure, metric, method=method, bootstrap=bootstrap, seed=seed)

    def sensitivity(self, profile: str = "general", n_draws: int = 500, concentration: float = 5.0,
                    seed: int = 0) -> pd.DataFrame:
        """Robustness of profile scores and rankings to the profile weights."""
        return weight_sensitivity(self.indicators, self.group_cols, self.profile_defs[profile], n_draws=n_draws,
                                  concentration=concentration, seed=seed)

    def compare_periods(self, indicator: str, first, second, by: str = "period", bootstrap: int = 1000,
                        seed: int = 0, ci_level: float = 0.95, **filters) -> Dict[str, float]:
        """Difference in an encounter-level indicator between two periods.

        Works with any audit whose encounter metrics contain ``by`` (for
        example to detect the effect of an EHR upgrade or a barcode
        medication administration roll-out). Additional keyword filters
        restrict encounters, e.g. ``site_id="73"``.
        """
        em = self.encounter_metrics
        if indicator not in em.columns:
            raise KeyError(f"{indicator} is not an encounter-level indicator")
        mask = np.ones(len(em), dtype=bool)
        for k, v in filters.items():
            mask &= em[k].astype(str).to_numpy() == str(v)
        a = em.loc[mask & (em[by].astype(str) == str(first)).to_numpy(), indicator].dropna().to_numpy()
        b = em.loc[mask & (em[by].astype(str) == str(second)).to_numpy(), indicator].dropna().to_numpy()
        if a.size == 0 or b.size == 0:
            return {"indicator": indicator, "first": first, "second": second, "difference": np.nan,
                    "ci_low": np.nan, "ci_high": np.nan, "n_first": int(a.size), "n_second": int(b.size)}
        rng = np.random.default_rng(seed)
        diffs = np.array([rng.choice(b, b.size).mean() - rng.choice(a, a.size).mean() for _ in range(bootstrap)])
        alpha = (1 - ci_level) / 2
        return {"indicator": indicator, "first": first, "second": second, "mean_first": float(a.mean()),
                "mean_second": float(b.mean()), "difference": float(b.mean() - a.mean()),
                "ci_low": float(np.quantile(diffs, alpha)), "ci_high": float(np.quantile(diffs, 1 - alpha)),
                "n_first": int(a.size), "n_second": int(b.size)}

    def quintuple_panel(self) -> pd.DataFrame:
        """Group-level panel aligned with the Quintuple Aim (see :mod:`dhmaudit.outcomes`)."""
        from .outcomes import quintuple_panel

        return quintuple_panel(self)

    # ------------------------------------------------------------------ outputs
    def card(self, path: Optional[Union[str, Path]] = None, fmt: str = "html", **keys) -> str:
        """One-page maturity card for one group (HTML or Markdown)."""
        from .report.card import render_card

        text = render_card(self, keys or None, fmt=fmt)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def benchmark_report(self, path: Optional[Union[str, Path]] = None) -> str:
        """Multi-group benchmark report (HTML)."""
        from .report.benchmark import render_benchmark

        text = render_benchmark(self)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_federated(self, min_cell: int = 10, node: Optional[str] = None) -> Dict[str, object]:
        """Aggregate-only summary safe to share across organisations."""
        from .federated import to_federated

        return to_federated(self, min_cell=min_cell, node=node)

    def save(self, folder: Union[str, Path], encounter_metrics: bool = True, cards: bool = False) -> Path:
        """Write all tables (CSV), the provenance (JSON) and optional reports."""
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("indicators", "dimensions", "stages", "profiles", "variance", "groups"):
            getattr(self, name).to_csv(out / f"{name}.csv", index=False)
        if encounter_metrics:
            try:
                self.encounter_metrics.to_parquet(out / "encounter_metrics.parquet", index=False)
            except (ImportError, ValueError):
                self.encounter_metrics.to_csv(out / "encounter_metrics.csv.gz", index=False)
        meta = {
            "summary": self.summary, "group_cols": self.group_cols, "config": self.config.to_dict(),
            "catalogue": catalogue_frame(self.catalogue).to_dict(orient="records"),
            "profiles": {k: {"title": p.title, "description": p.description, "weights": dict(p.weights),
                             "gates": dict(p.gates), "ready_threshold": p.ready_threshold,
                             "conditional_threshold": p.conditional_threshold,
                             "min_assessable_weight": p.min_assessable_weight}
                         for k, p in self.profile_defs.items()},
        }
        (out / "audit.json").write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
        self.benchmark_report(out / "benchmark.html")
        if cards:
            card_dir = out / "cards"
            card_dir.mkdir(exist_ok=True)
            for _, row in self.groups.iterrows():
                keys = {c: row[c] for c in self.group_cols}
                label = "_".join(str(v) for v in keys.values()).replace("/", "-").replace(" ", "_")
                self.card(card_dir / f"card_{label}.html", **keys)
        return out

    @classmethod
    def load(cls, folder: Union[str, Path]) -> "AuditResult":
        """Load results written by :meth:`save` (re-scoring works on loaded results)."""
        folder = Path(folder)
        meta = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        group_cols = meta["group_cols"]
        dtype = {c: str for c in group_cols}
        tables = {name: pd.read_csv(folder / f"{name}.csv", dtype=dtype, keep_default_na=True)
                  for name in ("indicators", "groups")}
        em_path = folder / "encounter_metrics.parquet"
        if em_path.exists():
            em = pd.read_parquet(em_path)
        elif (folder / "encounter_metrics.csv.gz").exists():
            em = pd.read_csv(folder / "encounter_metrics.csv.gz", dtype=dtype)
        else:
            em = pd.DataFrame(columns=group_cols)
        cfg = AuditConfig(**meta["config"])
        overrides = (meta.get("summary") or {}).get("indicator_overrides") or {}
        catalogue = with_overrides(overrides)
        profiles = {k: profile_from_dict(k, v) for k, v in meta.get("profiles", {}).items()}
        base_cols = [c for c in tables["indicators"].columns if c not in ("score", "scored", "stage", "floor", "target")]
        tables["indicators"]["assessable"] = tables["indicators"]["assessable"].astype(str).str.lower() == "true"
        tables["indicators"]["reason"] = tables["indicators"]["reason"].fillna("")
        return cls.from_parts(tables["indicators"][base_cols], tables["groups"], em, meta["summary"], group_cols,
                              catalogue, profiles or resolve_profiles(), cfg)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return str(obj)
