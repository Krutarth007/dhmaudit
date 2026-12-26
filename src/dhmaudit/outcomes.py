"""Linking digital maturity to outcomes, cost, workforce and equity.

:func:`quintuple_panel` assembles one row per group with measures aligned
with the Quintuple Aim of health care (population health outcomes, cost,
clinician experience and health equity, with patient experience represented
by length of stay where no survey data are available). Together with
:func:`maturity_outcome_association` it lets an organisation ask whether
more digitally mature units also achieve better risk-adjusted outcomes, lower
documentation burden and smaller equity gaps.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import relate


def byar_interval(observed: float, expected: float, level: float = 0.95):
    """Byar's approximation to the Poisson confidence interval of O/E."""
    if not np.isfinite(observed) or not np.isfinite(expected) or expected <= 0:
        return np.nan, np.nan
    z = st.norm.ppf(1 - (1 - level) / 2)
    o = float(observed)
    lo = 0.0 if o == 0 else o * (1 - 1 / (9 * o) - z / (3 * np.sqrt(o))) ** 3
    o1 = o + 1
    hi = o1 * (1 - 1 / (9 * o1) + z / (3 * np.sqrt(o1))) ** 3
    return lo / expected, hi / expected


def quintuple_panel(result) -> pd.DataFrame:
    """One row per group with maturity, outcome, cost, workforce and equity measures."""
    cols = list(result.group_cols)
    em = result.encounter_metrics
    if em.empty:
        raise ValueError("Encounter-level metrics are required (not available for federated results)")
    keys = em[cols].astype(object).where(em[cols].notna(), "(missing)")
    rows = []
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(keys))
    for g, k in enumerate(uniques):
        k = k if isinstance(k, tuple) else (k,)
        sub = em.loc[codes == g]
        died = sub["died"].to_numpy(dtype=float) if "died" in sub else np.full(len(sub), np.nan)
        risk = sub["expected_risk"].to_numpy(dtype=float) if "expected_risk" in sub else np.full(len(sub), np.nan)
        both = np.isfinite(died) & np.isfinite(risk)
        obs = float(died[both].sum()) if both.any() else np.nan
        exp = float(risk[both].sum()) if both.any() else np.nan
        lo, hi = byar_interval(obs, exp)
        los = sub["los_h"].to_numpy(dtype=float) if "los_h" in sub else np.full(len(sub), np.nan)
        rows.append({
            **dict(zip(cols, k)), "n_encounters": int(len(sub)),
            "mortality_observed": float(np.nanmean(died)) if np.isfinite(died).any() else np.nan,
            "mortality_expected": float(risk[both].mean()) if both.any() else np.nan,
            "oe_ratio": obs / exp if both.any() and exp > 0 else np.nan, "oe_ci_low": lo, "oe_ci_high": hi,
            "n_risk_adjusted": int(both.sum()),
            "los_median_h": float(np.nanmedian(los)) if np.isfinite(los).any() else np.nan,
        })
    panel = pd.DataFrame(rows)
    for c in cols:
        panel[c] = panel[c].astype(str)

    def attach(measure: str, name: str):
        nonlocal panel
        try:
            m = result.measure(measure)
        except KeyError:
            return
        m = m.copy()
        for c in cols:
            m[c] = m[c].astype(str)
        panel = panel.merge(m.rename(columns={measure: name}), on=cols, how="left")

    attach("stage", "maturity_stage")
    attach("profile:general", "maturity_score")
    for ind, name in (("WRK01", "charted_entries_per_day"), ("WRK02", "documenters_per_day"),
                      ("AUT04", "redundant_capture"), ("TML02", "late_documentation"),
                      ("EQT01", "sex_completeness_gap"), ("EQT02", "group_completeness_gap"),
                      ("EQT03", "lab_intensity_ratio")):
        attach(ind, name)
    panel.attrs["aims"] = {
        "population_health": ["oe_ratio", "mortality_observed"],
        "cost_and_experience": ["los_median_h"],
        "clinician_experience": ["charted_entries_per_day", "documenters_per_day", "redundant_capture",
                                 "late_documentation"],
        "equity": ["sex_completeness_gap", "group_completeness_gap", "lab_intensity_ratio"],
    }
    return panel


def maturity_outcome_association(result, outcomes: Sequence[str] = ("oe_ratio", "los_median_h",
                                                                    "charted_entries_per_day",
                                                                    "group_completeness_gap"),
                                 measure: str = "maturity_score", min_encounters: int = 30,
                                 bootstrap: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Rank correlation between maturity and each outcome across groups."""
    panel = quintuple_panel(result)
    panel = panel[panel["n_encounters"] >= min_encounters]
    rows = []
    for out in outcomes:
        if out not in panel.columns:
            continue
        res: Dict[str, float] = relate(panel, measure, out, method="spearman", bootstrap=bootstrap, seed=seed)
        rows.append({"outcome": out, "measure": measure, **res})
    return pd.DataFrame(rows)
