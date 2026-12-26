"""Adapter for the Zigong Fourth People's Hospital critical care database
of patients with infection (PhysioNet, version 1.1).

The release contains one hospital admission per patient. All times are
offsets in hours from hospital admission. The nursing chart is a wide table
in which every column is a charted item; it is converted to the long
canonical format here. Missing values are written as ``NA`` or empty
strings, GCS components are written as ``"<score>→<label>"`` and some text
fields are in Chinese, so files are decoded as UTF-8 with a GB18030 fallback.

The release has no entry/storage timestamps and no user identifiers, so
documentation timeliness and workforce indicators are reported as not
assessable for this source.
"""

from __future__ import annotations

from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import infer_time_resolution_by_spacing, parse_numeric
from ..schema import DOMAIN_INDEX, detect_icd_system
from .base import TableAdapter, make_events

#: Numeric nursing chart columns: (concept or None, unit or None, domain).
NURSING_NUMERIC: Dict[str, Tuple[Optional[str], Optional[str], str]] = {
    "temperature": ("temperature", "Cel", "vital"),
    "heart_rate": ("heart_rate", "/min", "vital"),
    "breathing": ("resp_rate", "/min", "vital"),
    "blood_oxygen_saturation": ("spo2", "%", "vital"),
    "blood_pressure_high": ("sbp", "mmHg", "vital"),
    "blood_pressure_low": ("dbp", "mmHg", "vital"),
    "invasive_sbp": ("sbp", None, "vital"),
    "invasive_diastolic_blood_pressure": ("dbp", None, "vital"),
    "central_venous_pressure": (None, None, "vital"),
    "blood_sugar": ("glucose", "mmol/L", "lab"),
    "oxygen_flow": (None, None, "assessment"),
    "vt_setting": (None, None, "assessment"),
    "vt_supervisor": (None, None, "assessment"),
    "left_pupil_size": (None, None, "assessment"),
    "right_pupil_size": (None, None, "assessment"),
    "pressure_ulcer_risk_assessment": (None, None, "assessment"),
    "catheter_drop_assessment": (None, None, "assessment"),
    "fall_bed_assessment": (None, None, "assessment"),
    "rass_sedation_score": (None, None, "assessment"),
    "nrs_pain_score": (None, None, "assessment"),
    "cpot_pain_score": (None, None, "assessment"),
    "airbag_pressure": (None, None, "assessment"),
    "endotracheal_intubation_depth": (None, None, "assessment"),
    "urine_volume": ("urine_output", None, "fluid"),
    "milk": (None, None, "fluid"), "rice": (None, None, "fluid"), "rice_noodles": (None, None, "fluid"),
    "soup": (None, None, "fluid"), "traditional_chinese_medicine": (None, None, "fluid"),
    "soft_food": (None, None, "fluid"), "the_rice_soup": (None, None, "fluid"), "warm_water": (None, None, "fluid"),
    "fruit_juice": (None, None, "fluid"), "shit": (None, None, "fluid"), "gastric_juice": (None, None, "fluid"),
    "sputum_volume": (None, None, "fluid"),
}
#: GCS components written as "<score>→<label>".
NURSING_GCS: Dict[str, str] = {"open_one's_eyes": "gcs_eye", "motion": "gcs_motor", "language": "gcs_verbal"}
#: Free-text or status nursing chart columns: domain.
NURSING_TEXT: Dict[str, str] = {
    "oxygen_inhalation_mode": "assessment", "breathing_pattern": "assessment", "consciousness": "assessment",
    "cvc": "assessment", "picc": "assessment", "endotracheal_intubation": "assessment",
    "gastric_tube": "assessment", "medium_length_catheter": "assessment", "hemodialysis_tube": "assessment",
    "basic_nursing": "assessment", "skin_care": "assessment", "acral_circulation": "assessment",
    "extubation": "assessment", "nursing_desc": "note",
}
_GCS_RE = r"^\s*([1-6])\s*(?:\D|$)"
#: Department names that denote an intensive care unit.
_ICU_RE = r"icu|intensive\s*care|重症|监护"
_EMPTY_TEXT = ("false", "0", "no", "none", "nan", "na", "null")
_LAB_CONCEPTS = tuple(c.key for c in C.CONCEPTS if c.domain == "lab")


def _is_icu(names: pd.Series) -> np.ndarray:
    return pd.Series(names, dtype=object).astype(str).str.contains(_ICU_RE, case=False, regex=True, na=False).to_numpy()


class ZigongAdapter(TableAdapter):
    """Zigong Fourth People's Hospital ICU infection database adapter."""

    name = "zigong"
    title = "Zigong Fourth People's Hospital critical care database"
    default_tables = ("dtnursingchart", "dtlab", "dtdrugs", "dticd", "dttransfer")
    death_tolerance_hours = 24.0

    def __init__(self, root, site_id: str = "zigong", anchor: str = "icu", hosp_pre_hours: float = 24.0,
                 hosp_post_hours: float = 1.0, outcome: str = "discharge_status", **kwargs) -> None:
        """``anchor="icu"`` starts each encounter at ICU entry (from the admitting
        department or the first transfer to an ICU) so that it is an ICU episode;
        ``anchor="hospital"`` keeps hospital admission as time zero. With the ICU
        anchor, hospital-wide rows (laboratory, orders, transfers) are kept from
        ``hosp_pre_hours`` before ICU entry to ``hosp_post_hours`` after ICU
        discharge.

        ``outcome="discharge_status"`` takes in-hospital death from the discharge
        status of the diagnoses (``Status_Discharge`` in dtICD); ``outcome="death_record"``
        counts a death recorded in dtOutcome up to 24 h after hospital discharge.
        Both are returned (``died`` holds the chosen one and ``died_within_24h_of_discharge``
        the wider definition)."""
        super().__init__(root, **kwargs)
        if anchor not in ("icu", "hospital"):
            raise ValueError("anchor must be 'icu' or 'hospital'")
        if outcome not in ("discharge_status", "death_record"):
            raise ValueError("outcome must be 'discharge_status' or 'death_record'")
        self.outcome = outcome
        self.outcome_used = outcome
        self.site_id = site_id
        self.anchor = anchor
        self.hosp_pre_hours = float(hosp_pre_hours)
        self.hosp_post_hours = float(hosp_post_hours)
        self._patient_to_stay: Optional[pd.Series] = None
        self._t0: Optional[pd.Series] = None
        self._los: Optional[pd.Series] = None
        self.anchor_summary: Dict[str, int] = {}

    # ------------------------------------------------------------------
    def build_encounters(self) -> pd.DataFrame:
        base = self.read_small(
            "dtbaseline",
            ["patient_id", "inp_no", "age", "sex", "admitdept", "icu_discharge_time", "discharge_date_time"],
            {"patient_id": "str", "inp_no": "str", "age": "str", "sex": "str", "admitdept": "str",
             "icu_discharge_time": "str", "discharge_date_time": "str"},
        )
        base = base.dropna(subset=["inp_no"]).drop_duplicates("inp_no")
        stay_ids = base["inp_no"].astype(str).str.strip().to_numpy()
        hosp_los = parse_numeric(base["discharge_date_time"]).to_numpy(dtype=float)
        icu_end = parse_numeric(base["icu_discharge_time"]).to_numpy(dtype=float)
        unit = base["admitdept"].to_numpy(dtype=object).copy()
        t0 = np.zeros(len(base))
        source = np.full(len(base), "hospital admission", dtype=object)
        if self.anchor == "icu":
            direct = _is_icu(base["admitdept"])
            source[direct] = "admitted to an ICU"
            tr = self.read_small("dttransfer", ["inp_no", "transferdept", "starttime"],
                                 {"inp_no": "str", "transferdept": "str", "starttime": "str"}, required=False)
            if tr is not None and len(tr):
                tr = tr[tr["inp_no"].notna()]
                tr = tr.assign(_stay=tr["inp_no"].astype(str).str.strip(), _t=parse_numeric(tr["starttime"]))
                tr = tr[_is_icu(tr["transferdept"]) & np.isfinite(tr["_t"].to_numpy(dtype=float))]
                first = tr.sort_values("_t").drop_duplicates("_stay").set_index("_stay")
                ft = first["_t"].reindex(stay_ids).to_numpy(dtype=float)
                fd = first["transferdept"].reindex(stay_ids).to_numpy(dtype=object)
                ok_t = np.isfinite(ft) & (ft >= 0) & (~np.isfinite(hosp_los) | (ft < hosp_los))
                use = ~direct & ok_t
                t0[use] = ft[use]
                unit[use] = fd[use]
                source[use] = "transfer to an ICU"
            source[(source == "hospital admission")] = "hospital admission (no ICU entry recorded)"
            end = np.where(np.isfinite(icu_end) & (icu_end > t0), icu_end, hosp_los)
        else:
            end = hosp_los
        self.anchor_summary = pd.Series(source).value_counts().to_dict()
        los = end - t0
        enc = pd.DataFrame(
            {
                "encounter_id": stay_ids,
                "site_id": self.site_id,
                "patient_id": base["patient_id"].astype(str).to_numpy(),
                "unit_id": unit,
                "los_h": los,
                "age": parse_numeric(base["age"]).to_numpy(),
                "sex": base["sex"].to_numpy(),
            }
        )
        record = np.full(len(enc), np.nan)
        out = self.read_small("dtoutcome", ["patient_id", "death_date"], {"patient_id": "str", "death_date": "str"},
                              required=False)
        if out is not None and len(out):
            death = parse_numeric(out["death_date"])
            death_by_patient = pd.Series(death.to_numpy(), index=out["patient_id"].astype(str).to_numpy())
            death_by_patient = death_by_patient[~death_by_patient.index.duplicated()]
            d = death_by_patient.reindex(enc["patient_id"].to_numpy()).to_numpy()
            # judged against hospital discharge, whatever the time origin
            record = np.where(np.isfinite(d) & (d <= hosp_los + self.death_tolerance_hours), 1.0, 0.0)
            record[~np.isfinite(hosp_los) & ~np.isfinite(d)] = 0.0
        status = self._discharge_status(stay_ids) if self.outcome == "discharge_status" else None
        if status is None:
            self.outcome_used = "death_record"
            died = record
        else:
            died = status
        enc["died"] = died
        enc["died_within_24h_of_discharge"] = np.where(np.isnan(record), died, np.fmax(record, np.nan_to_num(died)))
        self._patient_to_stay = pd.Series(enc["encounter_id"].to_numpy(), index=enc["patient_id"].to_numpy())
        self._patient_to_stay = self._patient_to_stay[~self._patient_to_stay.index.duplicated()]
        self._t0 = pd.Series(t0, index=stay_ids)
        self._los = pd.Series(los, index=stay_ids)
        return enc

    def _discharge_status(self, stay_ids: np.ndarray) -> Optional[np.ndarray]:
        """1 when any diagnosis of the admission is coded as dead at discharge, NaN without diagnoses."""
        try:
            icd = self.read_small("dticd", ["inp_no", "status_discharge"], {"inp_no": "str", "status_discharge": "str"},
                                  required=False)
        except (KeyError, ValueError):
            return None
        if icd is None or not len(icd) or "status_discharge" not in icd.columns:
            return None
        icd = icd[icd["inp_no"].notna()]
        status = icd["status_discharge"].astype(str).str.strip().str.lower()
        dead = status.isin(["dead", "death", "died", "死亡"]).to_numpy()
        per_stay = pd.Series(dead, index=icd["inp_no"].astype(str).str.strip().to_numpy()).groupby(level=0).any()
        return per_stay.reindex(stay_ids).map({True: 1.0, False: 0.0}).to_numpy(dtype=float)

    def _relative(self, stay: np.ndarray, t, hospital_wide: bool):
        """Event times relative to the encounter origin, and the rows to keep."""
        t = np.asarray(t, dtype=float)
        if self._t0 is None:
            self.encounters()
        off = self._t0.reindex(stay).to_numpy(dtype=float)
        rel = t - np.nan_to_num(off, nan=0.0)
        keep = np.ones(rel.shape, dtype=bool)
        if hospital_wide and self.anchor == "icu":
            los = self._los.reindex(stay).to_numpy(dtype=float)
            upper = np.where(np.isfinite(los), los, np.inf) + self.hosp_post_hours
            keep = np.isnan(rel) | ((rel >= -self.hosp_pre_hours) & (rel <= upper))
        return rel, keep

    def describe(self) -> Dict[str, object]:
        out = super().describe()
        out["time_origin"] = "ICU entry" if self.anchor == "icu" else "hospital admission"
        out["outcome"] = {"discharge_status": "death at hospital discharge (Status_Discharge)",
                          "death_record": "death recorded up to 24 h after hospital discharge"}[self.outcome_used]
        out["anchor_summary"] = {str(k): int(v) for k, v in self.anchor_summary.items()}
        return out

    def sites(self) -> pd.DataFrame:
        return pd.DataFrame({"site_id": [self.site_id], "country": ["China"], "setting": ["tertiary hospital"]})

    # ------------------------------------------------------------------
    def events_dtnursingchart(self) -> Iterator[pd.DataFrame]:
        wanted = ["inp_no", "charttime"] + list(NURSING_NUMERIC) + list(NURSING_GCS) + list(NURSING_TEXT)
        dtypes = {c: "str" for c in wanted}
        for ch in self.stream("dtnursingchart", wanted, dtypes):
            ch = ch[ch["inp_no"].notna()]
            if ch.empty:
                continue
            stay = ch["inp_no"].astype(str).str.strip().to_numpy()
            t_raw = parse_numeric(ch["charttime"]).to_numpy()
            res = infer_time_resolution_by_spacing(t_raw, stay)
            t, _ = self._relative(stay, t_raw, hospital_wide=False)
            parts = []
            numeric_cols = [c for c in NURSING_NUMERIC if c in ch.columns]
            if numeric_cols:
                values = np.column_stack([parse_numeric(ch[c]).to_numpy() for c in numeric_cols])
                rows, cols = np.nonzero(np.isfinite(values))
                if rows.size:
                    meta = [NURSING_NUMERIC[c] for c in numeric_cols]
                    concept = np.array([C.CONCEPT_INDEX[m[0]] if m[0] else -1 for m in meta], dtype=np.int16)[cols]
                    unit = np.array([m[1] if m[1] else np.nan for m in meta], dtype=object)[cols]
                    domain = np.array([DOMAIN_INDEX[m[2]] for m in meta], dtype=np.int8)[cols]
                    parts.append(make_events(
                        rows.size, encounter_id=stay[rows], domain=domain,
                        variable=np.asarray(numeric_cols, dtype=object)[cols], concept=concept,
                        value_num=values[rows, cols], unit_implied=unit, t_event_h=t[rows], time_res_min=res,
                        stream="charted",
                    ))
            for col, key in NURSING_GCS.items():
                if col not in ch.columns:
                    continue
                raw = ch[col]
                has = raw.notna() & raw.astype(str).str.contains(r"\w", regex=True)
                if not has.any():
                    continue
                sub = raw[has]
                score = pd.to_numeric(sub.astype(str).str.extract(_GCS_RE, expand=False), errors="coerce")
                idx = np.flatnonzero(has.to_numpy())
                parts.append(make_events(
                    idx.size, encounter_id=stay[idx], domain="vital", variable=col,
                    concept=np.full(idx.size, C.CONCEPT_INDEX[key], dtype=np.int16), value_num=score.to_numpy(),
                    value_text=sub.where(score.isna(), np.nan).to_numpy(), t_event_h=t[idx], time_res_min=res,
                    stream="charted",
                ))
            for col, domain in NURSING_TEXT.items():
                if col not in ch.columns:
                    continue
                raw = ch[col]
                text = raw.astype(str).str.strip().str.lower()
                has = raw.notna() & text.str.contains(r"\w", regex=True) & ~text.isin(_EMPTY_TEXT)
                if not has.any():
                    continue
                idx = np.flatnonzero(has.to_numpy())
                parts.append(make_events(
                    idx.size, encounter_id=stay[idx], domain=domain, variable=col,
                    value_text=raw[has].to_numpy(), t_event_h=t[idx], time_res_min=res, stream="charted",
                ))
            if parts:
                yield pd.concat(parts, ignore_index=True)

    def events_dtlab(self) -> Iterator[pd.DataFrame]:
        cols = ["inp_no", "labtime", "category", "item", "labvalue", "unit", "ref"]
        dtypes = {c: "str" for c in cols}
        for ch in self.stream("dtlab", cols, dtypes):
            ch = ch[ch["inp_no"].notna()]
            if ch.empty:
                continue
            t = parse_numeric(ch["labtime"])
            res = infer_time_resolution_by_spacing(t, ch["inp_no"].astype(str).str.strip().to_numpy())
            stay = ch["inp_no"].astype(str).str.strip().to_numpy()
            rel, keep = self._relative(stay, t.to_numpy(), hospital_wide=True)
            if not keep.all():
                ch, stay, rel = ch[keep], stay[keep], rel[keep]
                if ch.empty:
                    continue
            value = ch["labvalue"]
            placeholder = value.astype(str).str.fullmatch(r"[.*\s]+")
            value = value.where(~placeholder, np.nan)
            vnum = parse_numeric(value)
            category = ch["category"] if "category" in ch else None
            concept = C.match_labels(ch["item"], context=category, allowed=_LAB_CONCEPTS)
            variable = (ch["category"].astype(str) + "|" + ch["item"].astype(str)) if "category" in ch else ch["item"]
            # test names come from the laboratory information system catalogue and act as local codes
            item = ch["item"].astype(str).str.strip()
            has_item = ch["item"].notna() & (item != "")
            yield make_events(
                len(ch), encounter_id=stay, domain="lab",
                variable=variable.to_numpy(), concept=concept.to_numpy(), value_num=vnum.to_numpy(),
                value_text=value.where(vnum.isna(), np.nan).to_numpy(), unit=ch.get("unit"),
                code=item.where(has_item, None).to_numpy(dtype=object),
                code_system=np.where(has_item.to_numpy(), "local", None).astype(object),
                t_event_h=rel, time_res_min=res, stream="interface",
            )

    def events_dtdrugs(self) -> Iterator[pd.DataFrame]:
        cols = ["patient_id", "drugname", "drug_time", "formula"]
        dtypes = {c: "str" for c in cols}
        for ch in self.stream("dtdrugs", cols, dtypes):
            stay = self._patient_to_stay.reindex(ch["patient_id"].astype(str).to_numpy()).to_numpy()
            keep = pd.notna(stay)
            if not keep.any():
                continue
            ch = ch[keep]
            stay = stay[keep]
            t = parse_numeric(ch["drug_time"])
            res = infer_time_resolution_by_spacing(t, stay)
            rel, inside = self._relative(stay, t.to_numpy(), hospital_wide=True)
            if not inside.all():
                ch, stay, rel = ch[inside], stay[inside], rel[inside]
                if ch.empty:
                    continue
            yield make_events(
                len(ch), encounter_id=stay, domain="medication", variable=ch["drugname"].to_numpy(),
                value_text=ch["formula"].to_numpy() if "formula" in ch else None, t_event_h=rel,
                time_res_min=res, stream="order",
            )

    def events_dticd(self) -> Iterator[pd.DataFrame]:
        cols = ["inp_no", "icd_code", "icd_desc", "diagnosis_seq"]
        dtypes = {c: "str" for c in cols}
        for ch in self.stream("dticd", cols, dtypes):
            ch = ch[ch["inp_no"].notna()]
            if ch.empty:
                continue
            code = ch["icd_code"].where(ch["icd_code"].astype(str).str.strip() != "", np.nan)
            yield make_events(
                len(ch), encounter_id=ch["inp_no"].astype(str).str.strip().to_numpy(), domain="diagnosis",
                variable=code.to_numpy(), value_text=ch["icd_desc"].to_numpy() if "icd_desc" in ch else None,
                code=code.to_numpy(), code_system=detect_icd_system(code, chinese_extension=True).to_numpy(),
                t_event_h=np.nan, stream="unknown",
            )

    def events_dttransfer(self) -> Iterator[pd.DataFrame]:
        cols = ["inp_no", "transferdept", "starttime", "stoptime"]
        dtypes = {c: "str" for c in cols}
        for ch in self.stream("dttransfer", cols, dtypes):
            ch = ch[ch["inp_no"].notna()]
            if ch.empty:
                continue
            t = parse_numeric(ch["starttime"])
            res = infer_time_resolution_by_spacing(t, ch["inp_no"].astype(str).str.strip().to_numpy())
            stay = ch["inp_no"].astype(str).str.strip().to_numpy()
            rel, keep = self._relative(stay, t.to_numpy(), hospital_wide=True)
            if not keep.all():
                ch, stay, rel = ch[keep], stay[keep], rel[keep]
                if ch.empty:
                    continue
            yield make_events(
                len(ch), encounter_id=stay, domain="transfer",
                variable=ch["transferdept"].to_numpy(), value_text=ch["transferdept"].to_numpy(),
                t_event_h=rel, time_res_min=res, stream="unknown",
            )
