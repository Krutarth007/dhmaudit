"""Core clinical concepts used by the completeness, continuity and
plausibility indicators.

Each concept carries a canonical unit, a broad plausibility range in that
unit, reference LOINC codes and label synonyms (including common
abbreviations and Chinese labels) so that sources without standard codes can
still be mapped. Source-specific item mappings (for example MIMIC-IV item
identifiers) live in the adapters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Concept:
    key: str
    label: str
    domain: str
    unit: str
    low: float
    high: float
    loinc: Tuple[str, ...] = ()
    synonyms: Tuple[str, ...] = ()
    integer_valued: bool = False
    group: Optional[str] = None


CONCEPTS: Tuple[Concept, ...] = (
    # vital signs ----------------------------------------------------------
    Concept("heart_rate", "Heart rate", "vital", "/min", 1, 300, ("8867-4",),
            ("heart rate", "hr", "pulse", "pulse rate", "heartrate", "heart_rate", "心率", "脉搏"),
            True, "core_vital"),
    Concept("resp_rate", "Respiratory rate", "vital", "/min", 1, 80, ("9279-1",),
            ("respiratory rate", "resp rate", "rr", "respiration", "breathing", "breath rate", "呼吸",
             "呼吸频率", "resp_rate"), True, "core_vital"),
    Concept("spo2", "Oxygen saturation (pulse oximetry)", "vital", "%", 10, 100, ("59408-5", "2708-6", "2710-2"),
            ("spo2", "sao2", "o2 saturation", "oxygen saturation", "blood oxygen saturation", "pulse oximetry",
             "o2 sat", "血氧饱和度", "血氧"), True, "core_vital"),
    Concept("sbp", "Systolic blood pressure", "vital", "mm[hg]", 20, 300, ("8480-6",),
            ("systolic blood pressure", "sbp", "systolic", "nibp systolic", "abp systolic", "blood pressure high",
             "blood_pressure_high", "收缩压"), True, "core_vital"),
    Concept("temperature", "Body temperature", "vital", "cel", 25, 45, ("8310-5", "8331-1", "8332-9"),
            ("temperature", "temp", "body temperature", "体温"), False, "core_vital"),
    Concept("dbp", "Diastolic blood pressure", "vital", "mm[hg]", 5, 200, ("8462-4",),
            ("diastolic blood pressure", "dbp", "diastolic", "nibp diastolic", "blood pressure low",
             "blood_pressure_low", "舒张压"), True),
    Concept("map", "Mean arterial pressure", "vital", "mm[hg]", 10, 250, ("8478-0",),
            ("mean arterial pressure", "map", "mean bp", "mean blood pressure", "平均动脉压"), True),
    Concept("gcs_total", "Glasgow Coma Scale total", "vital", "{score}", 3, 15, ("9269-2",),
            ("gcs", "gcs total", "glasgow coma scale", "glasgow coma score", "格拉斯哥昏迷评分"), True),
    Concept("gcs_eye", "GCS eye response", "vital", "{score}", 1, 4, ("9267-6",), ("gcs eye", "eye opening")),
    Concept("gcs_verbal", "GCS verbal response", "vital", "{score}", 1, 5, ("9270-0",), ("gcs verbal",)),
    Concept("gcs_motor", "GCS motor response", "vital", "{score}", 1, 6, ("9268-4",), ("gcs motor",)),
    Concept("urine_output", "Urine output", "fluid", "ml", 0, 5000, ("9187-6",),
            ("urine output", "urine", "urine volume", "尿量"), False),
    # laboratory -----------------------------------------------------------
    Concept("creatinine", "Creatinine", "lab", "mg/dl", 0.05, 30, ("2160-0", "38483-4", "14682-9"),
            ("creatinine", "crea", "cre", "cr", "scr", "creat", "肌酐", "血肌酐"), False, "core_lab"),
    Concept("sodium", "Sodium", "lab", "mmol/l", 90, 200, ("2951-2", "2947-0"),
            ("sodium", "na", "na+", "钠", "血钠"), False, "core_lab"),
    Concept("potassium", "Potassium", "lab", "mmol/l", 1, 12, ("2823-3", "6298-4"),
            ("potassium", "k", "k+", "钾", "血钾"), False, "core_lab"),
    Concept("haemoglobin", "Haemoglobin", "lab", "g/dl", 2, 25, ("718-7", "30313-1"),
            ("hemoglobin", "haemoglobin", "hgb", "hb", "血红蛋白"), False, "core_lab"),
    Concept("wbc", "White blood cell count", "lab", "10*3/ul", 0.05, 500, ("6690-2", "26464-8"),
            ("wbc", "white blood cell", "white blood cells", "white cell count", "leukocytes", "wbc x 1000",
             "白细胞", "白细胞计数"), False, "core_lab"),
    Concept("platelets", "Platelet count", "lab", "10*3/ul", 1, 2000, ("777-3", "26515-7"),
            ("platelets", "platelet", "plt", "platelet count", "platelets x 1000", "血小板", "血小板计数"),
            False, "core_lab"),
    Concept("glucose", "Glucose", "lab", "mg/dl", 10, 2000, ("2345-7", "2339-0", "41653-7"),
            ("glucose", "glu", "blood glucose", "bedside glucose", "blood sugar", "葡萄糖", "血糖"),
            False, "core_lab"),
    Concept("lactate", "Lactate", "lab", "mmol/l", 0.1, 30, ("2524-7", "32693-4", "2518-9"),
            ("lactate", "lac", "lactic acid", "乳酸"), False),
    Concept("chloride", "Chloride", "lab", "mmol/l", 50, 160, ("2075-0",), ("chloride", "cl", "cl-", "氯", "血氯")),
    Concept("bicarbonate", "Bicarbonate", "lab", "mmol/l", 2, 60, ("1963-8", "1959-6"),
            ("bicarbonate", "hco3", "hco3-", "碳酸氢根")),
    Concept("bun", "Urea nitrogen", "lab", "mg/dl", 1, 300, ("3094-0", "6299-2"),
            ("bun", "urea nitrogen", "blood urea nitrogen", "urea", "serum urea", "尿素", "尿素氮")),
    Concept("bilirubin", "Total bilirubin", "lab", "mg/dl", 0.05, 80, ("1975-2",),
            ("total bilirubin", "bilirubin", "tbil", "t-bil", "bilirubin, total", "总胆红素")),
    Concept("ph", "pH (blood gas)", "lab", "[ph]", 6.5, 8.0, ("2744-1", "11558-4"),
            ("ph", "ph value", "blood ph", "酸碱度")),
    Concept("pao2", "Partial pressure of oxygen", "lab", "mm[hg]", 10, 800, ("2703-7", "11556-8"),
            ("po2", "pao2", "partial pressure of oxygen", "oxygen partial pressure", "氧分压")),
    Concept("paco2", "Partial pressure of carbon dioxide", "lab", "mm[hg]", 5, 200, ("2019-8", "11557-6"),
            ("pco2", "paco2", "partial pressure of carbon dioxide", "carbon dioxide partial pressure", "二氧化碳分压")),
)

CONCEPT_BY_KEY: Dict[str, Concept] = {c.key: c for c in CONCEPTS}
CONCEPT_KEYS: Tuple[str, ...] = tuple(c.key for c in CONCEPTS)
CONCEPT_INDEX: Dict[str, int] = {k: i for i, k in enumerate(CONCEPT_KEYS)}

CORE_VITALS: Tuple[str, ...] = tuple(c.key for c in CONCEPTS if c.group == "core_vital")
CORE_LABS: Tuple[str, ...] = tuple(c.key for c in CONCEPTS if c.group == "core_lab")
#: Default feature set used to judge whether an encounter is model ready.
AI_FEATURES: Tuple[str, ...] = CORE_VITALS + CORE_LABS
#: Concepts whose hourly presence is tracked per encounter.
TRACKED_CONCEPTS: Tuple[str, ...] = CORE_VITALS + CORE_LABS + ("dbp", "map", "gcs_total", "lactate", "urine_output")
INTEGER_VALUED: Tuple[str, ...] = tuple(c.key for c in CONCEPTS if c.integer_valued)

LOINC_TO_CONCEPT: Dict[str, str] = {code: c.key for c in CONCEPTS for code in c.loinc}

#: Specimen or context words that rule out a blood laboratory concept.
NON_BLOOD_CONTEXT = (
    "urine", "urinary", "尿", "csf", "cerebrospinal", "脑脊液", "stool", "faeces", "feces", "粪",
    "pleural", "胸水", "ascites", "腹水", "peritoneal", "drain", "引流", "bronch", "bal", "sputum", "痰",
    "joint fluid", "articular", "synovial", "body fluid", "体液", "dialysate", "透析液",
)

_PUNCT = re.compile(r"[\s_]+")


def _clean_label(text: str) -> str:
    text = str(text).strip().lower()
    text = _PUNCT.sub(" ", text)
    return text.strip(" .:;,()[]")


#: Short synonyms that are unambiguous enough to match as whole words inside longer labels.
_SHORT_WHOLE_WORDS = frozenset({"urea"})
_EXACT: Dict[str, str] = {}
_LONG: Tuple[Tuple[re.Pattern, str], ...]
_long = []
for _c in CONCEPTS:
    _EXACT[_clean_label(_c.key)] = _c.key
    _EXACT[_clean_label(_c.label)] = _c.key
    for _syn in _c.synonyms:
        _EXACT.setdefault(_clean_label(_syn), _c.key)
        cleaned = _clean_label(_syn)
        if (len(cleaned) >= 5 or cleaned in _SHORT_WHOLE_WORDS) and not re.search(r"[一-鿿]", cleaned):
            _long.append((re.compile(r"(?<![a-z])" + re.escape(cleaned) + r"(?![a-z])"), _c.key))
_long.sort(key=lambda item: -len(item[0].pattern))
_LONG = tuple(_long)
_CJK = tuple(
    sorted(
        ((syn, c.key) for c in CONCEPTS for syn in c.synonyms if re.search(r"[一-鿿]", syn) and len(syn) >= 2),
        key=lambda item: -len(item[0]),
    )
)
#: Words that describe metadata about a measurement rather than the
#: measurement itself (alarm limits, measurement site, device settings).
EXCLUDED_LABEL_WORDS = (
    "alarm", "limit", "location", "site", "source", "method", "route", "target", "goal", "setting",
    "threshold", "range", "comment", "flag", "type", "device", "报警", "部位", "方式",
)
_EXCLUDED_RE = re.compile(r"(?<![a-z])(" + "|".join(re.escape(w) for w in EXCLUDED_LABEL_WORDS) + r")(?![a-z])")
#: For laboratory labels only metadata words apply ("creatinine (enzymatic method)" is a result).
LAB_METADATA_WORDS = ("alarm", "limit", "target", "goal", "setting", "threshold", "range", "comment", "flag", "报警")
_LAB_META_RE = re.compile(r"(?<![a-z])(" + "|".join(re.escape(w) for w in LAB_METADATA_WORDS) + r")(?![a-z])")
_LAB_KEYS = frozenset(c.key for c in CONCEPTS if c.domain == "lab")
#: Words that mark a different analyte or a derived quantity when a laboratory
#: label only contains a concept name (red cell indices, platelet indices,
#: glycated haemoglobin, lactate dehydrogenase, ratios, clearances, excretion).
LAB_EXCLUDED_WORDS = (
    "dehydrogenase", "corpuscular", "glycated", "glycosylated", "a1c", "fetal", "distribution width", "width",
    "volume", "plateletcrit", "aggregation", "smear", "antibod", "ratio", "clearance", "excretion",
    "tolerance", "24h", "24 h", "24 hour", "24-hour", "erythrocyte", "red cell", "interleukin", "esterase",
    "index", "large cell", "fraction", "percent", "%", "mean", "average", "red blood cell", "rbc", "content",
    "free",
    # blood gas oximetry fractions and derived quantities
    "oxygenated", "oxyhemoglobin", "oxyhaemoglobin", "reduced", "deoxy", "carboxy", "methemoglobin",
    "methaemoglobin", "fo2hb", "fhhb", "fcohb", "fmethb", "saturation", "difference", "gradient", "alveolar",
    "standard", "corrected", "body temperature",
    # bilirubin fractions and platelet indices
    "direct", "indirect", "conjugated", "unconjugated", "hematocrit", "haematocrit",
    "脱氢酶", "平均", "糖化", "红细胞血红蛋白", "胎儿", "游离", "分布宽度", "体积", "压积", "聚集", "抗体", "比值",
    "比率", "清除率", "排泄", "24小时", "糖耐量", "介素", "酯酶", "大型", "红细胞内", "百分比",
    "氧合", "还原", "碳氧", "高铁", "饱和度", "肺泡", "分压差", "标准", "校正", "直接", "间接", "结合", "体温",
)



def _has_token(text: str, tokens) -> bool:
    """Whole-word match for Latin tokens, substring match for CJK tokens."""
    for tok in tokens:
        if re.search(r"[一-鿿]", tok):
            if tok in text:
                return True
        elif re.search(r"(?<![a-z])" + re.escape(tok) + r"(?![a-z])", text):
            return True
    return False


def match_label(label: object) -> Optional[str]:
    """Map one free-text label to a concept key, or ``None``.

    Exact matches against names, synonyms and abbreviations are tried first;
    then whole-word matches of longer synonyms (for example ``"creatinine,
    serum"`` matches *creatinine*). Short abbreviations only match exactly.
    Labels describing alarm limits, measurement sites or settings, and blood
    laboratory concepts measured in other specimens (``"urine creatinine"``),
    are not matched.
    """
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return None
    text = _clean_label(label)
    if not text:
        return None
    if text in _EXACT:
        return _EXACT[text]
    key: Optional[str] = None
    for pattern, candidate in _LONG:
        if pattern.search(text):
            key = candidate
            break
    if key is None:
        for cjk, candidate in _CJK:
            if cjk in text:
                key = candidate
                break
    if key is None:
        return None
    if key in _LAB_KEYS:
        if _LAB_META_RE.search(text) or any(w in text for w in LAB_EXCLUDED_WORDS):
            return None
        # urea (尿素) contains the character for urine; it does not mark a urine specimen
        if _has_token(text.replace("尿素", ""), NON_BLOOD_CONTEXT):
            return None
    elif _EXCLUDED_RE.search(text):
        return None
    return key


def match_labels(labels: pd.Series, context: Optional[pd.Series] = None,
                 allowed: Optional[Iterable[str]] = None) -> pd.Series:
    """Vectorised label matching with optional specimen context.

    ``context`` (for example a specimen or category column) is used to
    reject blood laboratory concepts measured in urine, CSF, drains and
    similar fluids. ``allowed`` restricts the result to some concept keys.
    """
    labs = pd.Series(labels, copy=False)
    allowed_set = set(allowed) if allowed is not None else None
    uniq = pd.unique(labs.dropna())
    lookup = {}
    for u in uniq:
        key = match_label(u)
        if allowed_set is not None and key not in allowed_set:
            key = None
        lookup[u] = key
    out = labs.map(lookup).astype(object)
    if context is not None:
        ctx = pd.Series(context, copy=False).astype(object)
        ctx_uniq = pd.unique(ctx.dropna())
        bad = {u for u in ctx_uniq if _has_token(str(u).lower(), NON_BLOOD_CONTEXT)}
        if bad:
            lab_keys = {c.key for c in CONCEPTS if c.domain == "lab"}
            reject = ctx.isin(bad).to_numpy() & out.isin(lab_keys).to_numpy()
            out = out.where(~reject, None)
    return out


def concept_codes(values: Optional[pd.Series], n: int) -> np.ndarray:
    """Integer concept codes (index into :data:`CONCEPT_KEYS`, -1 if none)."""
    if values is None:
        return np.full(n, -1, dtype=np.int16)
    s = pd.Series(values, copy=False)
    if isinstance(s.dtype, pd.CategoricalDtype) and tuple(s.cat.categories) == CONCEPT_KEYS:
        return s.cat.codes.to_numpy().astype(np.int16)
    return pd.Categorical(s.astype(object), categories=list(CONCEPT_KEYS)).codes.astype(np.int16)


def to_concept_categorical(values: Sequence[object]) -> pd.Categorical:
    """Build the memory-efficient categorical used for the ``concept`` column."""
    return pd.Categorical(values, categories=list(CONCEPT_KEYS))


def concept_table() -> pd.DataFrame:
    """The concept dictionary as a DataFrame (for documentation and reports)."""
    return pd.DataFrame(
        [
            {
                "concept": c.key, "label": c.label, "domain": c.domain, "unit": c.unit,
                "plausible_low": c.low, "plausible_high": c.high, "loinc": ", ".join(c.loinc),
                "group": c.group or "", "integer_valued": c.integer_valued,
            }
            for c in CONCEPTS
        ]
    )
