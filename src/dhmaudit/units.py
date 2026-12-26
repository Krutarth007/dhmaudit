"""Unit normalisation and conversion.

Units are recorded in many spellings (``mg/dL``, ``MG/DL``, ``mg/dl``,
``K/mcL``, ``10^9/L``, ``℃``, ``次/分`` ...). :func:`normalise_units` maps them
to a compact token close to UCUM so that the engine can

* decide whether a unit is recognised at all,
* find the dominant unit of a concept at a site, and
* convert values to the canonical unit of a concept before checking
  physiological plausibility.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

_MISSING_TOKENS = {"", "nan", "none", "null", "na", "n/a", "unk", "unknown", "-", ".", "--"}

# Spelling variants mapped to canonical tokens (keys are already lower-cased
# and stripped of spaces).
_ALIASES: Dict[str, str] = {
    # temperature
    "c": "cel", "degc": "cel", "degreec": "cel", "degreesc": "cel", "celsius": "cel", "cel": "cel",
    "degcel": "cel", "℃": "cel", "°c": "cel", "deg.c": "cel",
    "f": "[degf]", "degf": "[degf]", "degreef": "[degf]", "fahrenheit": "[degf]", "[degf]": "[degf]",
    "°f": "[degf]", "℉": "[degf]",
    # rates
    "bpm": "/min", "beats/min": "/min", "beat/min": "/min", "breaths/min": "/min", "breath/min": "/min",
    "insp/min": "/min", "rpm": "/min", "/min": "/min", "1/min": "/min", "min-1": "/min", "次/分": "/min",
    "次/min": "/min", "次/分钟": "/min", "/minute": "/min", "perminute": "/min", "{beats}/min": "/min",
    "{breaths}/min": "/min",
    # pressure
    "mmhg": "mm[hg]", "mm[hg]": "mm[hg]", "mmofhg": "mm[hg]", "kpa": "kpa", "cmh2o": "cm[h2o]",
    "cm[h2o]": "cm[h2o]",
    # percent
    "%": "%", "percent": "%", "pct": "%",
    # chemistry
    "mg/dl": "mg/dl", "mmol/l": "mmol/l", "meq/l": "meq/l", "umol/l": "umol/l", "nmol/l": "nmol/l",
    "pmol/l": "pmol/l", "g/dl": "g/dl", "g/l": "g/l", "mg/l": "mg/l", "ug/l": "ug/l", "ng/ml": "ng/ml",
    "ng/l": "ng/l", "pg/ml": "pg/ml", "ug/dl": "ug/dl", "mosm/kg": "mosm/kg", "mmol/mol": "mmol/mol",
    "u/l": "u/l", "iu/l": "[iu]/l", "[iu]/l": "[iu]/l", "mu/l": "mu/l", "miu/ml": "m[iu]/ml",
    "ph": "[ph]", "[ph]": "[ph]", "units": "u", "u": "u",
    # cell counts (10^9/L and 10^3/uL are numerically identical)
    "k/ul": "10*3/ul", "k/mm3": "10*3/ul", "thou/ul": "10*3/ul", "10*3/ul": "10*3/ul",
    "10*9/l": "10*3/ul", "10e9/l": "10*3/ul", "x10*9/l": "10*3/ul", "x10e9/l": "10*3/ul",
    "10^9/l": "10*3/ul", "x10^9/l": "10*3/ul", "x10^3/ul": "10*3/ul", "10^3/ul": "10*3/ul",
    "g/l(10*9)": "10*3/ul", "/nl": "10*3/ul", "10*12/l": "10*6/ul", "10^12/l": "10*6/ul",
    "m/ul": "10*6/ul", "10*6/ul": "10*6/ul", "/ul": "/ul", "cells/ul": "/ul", "/mm3": "/ul",
    # volumes, masses, flows
    "ml": "ml", "l": "l", "cc": "ml", "ml/h": "ml/h", "ml/hr": "ml/h", "ml/hour": "ml/h", "l/min": "l/min",
    "mg": "mg", "g": "g", "kg": "kg", "ug": "ug", "mcg": "ug", "ug/kg/min": "ug/kg/min",
    "mcg/kg/min": "ug/kg/min", "mg/h": "mg/h", "mg/hr": "mg/h", "u/h": "u/h", "units/hr": "u/h",
    "cm": "cm", "mm": "mm", "s": "s", "sec": "s", "seconds": "s", "fl": "fl", "pg": "pg",
    "ratio": "{ratio}", "{ratio}": "{ratio}", "score": "{score}", "{score}": "{score}", "points": "{score}",
    "mm/h": "mm/h", "mm/hr": "mm/h", "ml/min": "ml/min", "ml/min/1.73m2": "ml/min/1.73m2",
}

#: Tokens considered recognised (UCUM-like) units.
KNOWN_UNITS = frozenset(set(_ALIASES.values()))

_RE_SPACES = re.compile(r"\s+")


def normalise_unit(unit: object) -> Optional[str]:
    """Normalise one unit string. Returns ``None`` for missing units.

    Unrecognised spellings are returned in a cleaned form (lower case,
    without spaces) so that they can still be counted.
    """
    if unit is None:
        return None
    if isinstance(unit, float) and np.isnan(unit):
        return None
    text = str(unit).strip()
    if text.lower() in _MISSING_TOKENS:
        return None
    text = (
        text.replace("µ", "u").replace("μ", "u").replace("×", "x")
        .replace("（", "(").replace("）", ")").replace("／", "/")
    )
    text = _RE_SPACES.sub("", text.lower())
    text = text.replace("mcl", "ul").replace("mcmol", "umol")
    if text in _ALIASES:
        return _ALIASES[text]
    stripped = text.lstrip("x*")
    if stripped in _ALIASES:
        return _ALIASES[stripped]
    variant = stripped.replace("^", "*").replace("e9", "*9").replace("e3", "*3")
    if variant in _ALIASES:
        return _ALIASES[variant]
    return text


def normalise_units(values: pd.Series) -> pd.Series:
    """Vectorised :func:`normalise_unit` (computed once per distinct value)."""
    s = pd.Series(values, copy=False)
    if s.empty:
        return s.astype(object)
    uniq = pd.unique(s.dropna())
    lookup = {u: normalise_unit(u) for u in uniq}
    out = s.map(lookup)
    return out.astype(object)


def is_recognised(tokens: pd.Series) -> np.ndarray:
    """Boolean array: True when a normalised unit token is a known unit."""
    s = pd.Series(tokens, copy=False)
    return s.isin(KNOWN_UNITS).to_numpy()


# Linear conversions to the canonical unit of each concept:
# canonical_value = value * scale + offset
_FAHRENHEIT = (5.0 / 9.0, -32.0 * 5.0 / 9.0)
_KPA_TO_MMHG = (7.50062, 0.0)

CONVERSIONS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "heart_rate": {"/min": (1.0, 0.0)},
    "resp_rate": {"/min": (1.0, 0.0)},
    "spo2": {"%": (1.0, 0.0)},
    "sbp": {"mm[hg]": (1.0, 0.0), "kpa": _KPA_TO_MMHG},
    "dbp": {"mm[hg]": (1.0, 0.0), "kpa": _KPA_TO_MMHG},
    "map": {"mm[hg]": (1.0, 0.0), "kpa": _KPA_TO_MMHG},
    "temperature": {"cel": (1.0, 0.0), "[degf]": _FAHRENHEIT},
    "gcs_total": {"{score}": (1.0, 0.0)},
    "gcs_eye": {"{score}": (1.0, 0.0)},
    "gcs_verbal": {"{score}": (1.0, 0.0)},
    "gcs_motor": {"{score}": (1.0, 0.0)},
    "urine_output": {"ml": (1.0, 0.0), "l": (1000.0, 0.0)},
    "creatinine": {"mg/dl": (1.0, 0.0), "umol/l": (1 / 88.42, 0.0), "mmol/l": (1000 / 88.42, 0.0)},
    "lactate": {"mmol/l": (1.0, 0.0), "meq/l": (1.0, 0.0), "mg/dl": (1 / 9.008, 0.0)},
    "sodium": {"mmol/l": (1.0, 0.0), "meq/l": (1.0, 0.0)},
    "potassium": {"mmol/l": (1.0, 0.0), "meq/l": (1.0, 0.0)},
    "chloride": {"mmol/l": (1.0, 0.0), "meq/l": (1.0, 0.0)},
    "bicarbonate": {"mmol/l": (1.0, 0.0), "meq/l": (1.0, 0.0)},
    "bun": {"mg/dl": (1.0, 0.0), "mmol/l": (2.801, 0.0)},
    "glucose": {"mg/dl": (1.0, 0.0), "mmol/l": (18.016, 0.0)},
    "haemoglobin": {"g/dl": (1.0, 0.0), "g/l": (0.1, 0.0), "mmol/l": (1.611, 0.0)},
    "wbc": {"10*3/ul": (1.0, 0.0), "/ul": (0.001, 0.0)},
    "platelets": {"10*3/ul": (1.0, 0.0), "/ul": (0.001, 0.0)},
    "bilirubin": {"mg/dl": (1.0, 0.0), "umol/l": (1 / 17.104, 0.0)},
    "ph": {"[ph]": (1.0, 0.0)},
    "pao2": {"mm[hg]": (1.0, 0.0), "kpa": _KPA_TO_MMHG},
    "paco2": {"mm[hg]": (1.0, 0.0), "kpa": _KPA_TO_MMHG},
}


def conversion_frame() -> pd.DataFrame:
    """All conversions as a tidy table (concept, unit, scale, offset)."""
    rows = [
        (concept, unit, scale, offset)
        for concept, units in CONVERSIONS.items()
        for unit, (scale, offset) in units.items()
    ]
    return pd.DataFrame(rows, columns=["concept", "unit", "scale", "offset"])
