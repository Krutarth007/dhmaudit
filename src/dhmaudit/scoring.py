"""Scores, dimension summaries, maturity stages and profile verdicts.

All scoring operates on the tidy indicator table, so results can be re-scored
with different thresholds or profiles without re-reading the data.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd

from .indicators import CATALOGUE, DIMENSIONS, STAGE_LABELS, Indicator
from .profiles import Profile


def score_indicators(indicators: pd.DataFrame, catalogue: Iterable[Indicator] = CATALOGUE) -> pd.DataFrame:
    """Add ``score`` to an indicator table using the catalogue thresholds."""
    by_id = {i.id: i for i in catalogue}
    out = indicators.copy()
    out["score"] = [by_id[i].score(v) if i in by_id else np.nan for i, v in zip(out["indicator"], out["value"])]
    out["scored"] = [bool(by_id[i].scored) if i in by_id else False for i in out["indicator"]]
    out["stage"] = [by_id[i].stage if i in by_id else 0 for i in out["indicator"]]
    out["floor"] = [by_id[i].floor if i in by_id else np.nan for i in out["indicator"]]
    out["target"] = [by_id[i].target if i in by_id else np.nan for i in out["indicator"]]
    return out


def dimension_scores(scored: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Mean score of the assessable, scored indicators of each dimension."""
    sub = scored[scored["scored"]]
    rows = []
    for keys, frame in sub.groupby(list(group_cols), sort=False, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for dim in DIMENSIONS:
            part = frame[frame["dimension"] == dim]
            if part.empty:
                continue
            assessable = part["score"].notna()
            rows.append({
                **dict(zip(group_cols, keys)), "dimension": dim,
                "score": float(part.loc[assessable, "score"].mean()) if assessable.any() else np.nan,
                "n_indicators": int(len(part)), "n_assessable": int(assessable.sum()),
            })
    return pd.DataFrame(rows)


def maturity_stages(scored: pd.DataFrame, group_cols: Sequence[str], threshold: float = 0.6,
                    min_assessable: float = 0.5) -> pd.DataFrame:
    """Cumulative maturity stage per group.

    A stage is achieved when, for it and every lower stage, at least
    ``min_assessable`` of its scored indicators were assessable and their
    mean score is at least ``threshold``. If a stage cannot be assessed the
    evidence is reported as limited instead of counting the stage as failed.
    """
    rows = []
    sub = scored[scored["scored"]]
    for keys, frame in sub.groupby(list(group_cols), sort=False, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        record: Dict[str, object] = dict(zip(group_cols, keys))
        achieved = 1
        note = ""
        stopped = False
        for stage in (2, 3, 4, 5):
            part = frame[frame["stage"] == stage]
            n = len(part)
            assessable = part["score"].notna()
            share = float(assessable.mean()) if n else 0.0
            mean = float(part.loc[assessable, "score"].mean()) if assessable.any() else np.nan
            record[f"stage{stage}_score"] = mean
            record[f"stage{stage}_assessable"] = share
            if stopped:
                continue
            if n == 0 or share < min_assessable:
                note = f"Stage {stage} could not be assessed with the available data (assessable share {share:.0%})."
                stopped = True
                continue
            if mean >= threshold:
                achieved = stage
            else:
                note = f"Stage {stage} not reached (mean score {mean:.2f} < {threshold:.2f})."
                stopped = True
        record["stage"] = achieved
        record["stage_label"] = STAGE_LABELS[achieved]
        record["evidence_note"] = note or "All stages assessed."
        record["limited_evidence"] = note.startswith("Stage") and "could not be assessed" in note
        rows.append(record)
    return pd.DataFrame(rows)


def profile_verdicts(scored: pd.DataFrame, group_cols: Sequence[str], profiles: Mapping[str, Profile]
                     ) -> pd.DataFrame:
    """Weighted fitness-for-purpose score and verdict per group and profile."""
    rows = []
    for keys, frame in scored.groupby(list(group_cols), sort=False, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        scores = dict(zip(frame["indicator"], frame["score"]))
        for name, prof in profiles.items():
            rows.append({**dict(zip(group_cols, keys)), **evaluate_profile(scores, prof)})
    return pd.DataFrame(rows)


def evaluate_profile(scores: Mapping[str, float], profile: Profile) -> Dict[str, object]:
    total_w = float(sum(profile.weights.values()))
    num = den = 0.0
    eq_num = eq_den = 0.0
    for ind, w in profile.weights.items():
        s = scores.get(ind, np.nan)
        if s is not None and np.isfinite(s):
            num += w * s
            den += w
            eq_num += s
            eq_den += 1
    assessable = den / total_w if total_w else 0.0
    score = num / den if den else np.nan
    failed: List[str] = []
    for ind, minimum in profile.gates.items():
        s = scores.get(ind, np.nan)
        if s is not None and np.isfinite(s) and s < minimum:
            failed.append(f"{ind}<{minimum:g}")
    if assessable < profile.min_assessable_weight or not np.isfinite(score):
        verdict = "insufficient evidence"
    elif failed:
        verdict = "not ready"
    elif score >= profile.ready_threshold:
        verdict = "ready"
    elif score >= profile.conditional_threshold:
        verdict = "conditional"
    else:
        verdict = "not ready"
    return {
        "profile": profile.name, "profile_title": profile.title, "score": score,
        "score_equal_weights": eq_num / eq_den if eq_den else np.nan, "assessable_weight": assessable,
        "verdict": verdict, "failed_gates": ", ".join(failed),
    }


VERDICT_ORDER = {"insufficient evidence": -1, "not ready": 0, "conditional": 1, "ready": 2}
