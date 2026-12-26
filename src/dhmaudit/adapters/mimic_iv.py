"""Adapter for MIMIC-IV (versions 2.x and 3.x).

Encounters are ICU stays (``icustays.stay_id``). Events recorded at the
hospital admission level (laboratory results, medication administration,
prescriptions, microbiology) are attached to the ICU stay whose time window
contains them; diagnosis and procedure codes are attached to every ICU stay of
the admission.

Expected layout (any of these work, case-insensitively)::

    <root>/hosp/admissions.csv.gz            original release
    <root>/hosp/admissions.csv               decompressed
    <root>/hosp/admissions.csv/admissions.csv   folder per table
    <root>/hosp/admissions.parquet           converted

Medication barcode verification is derived from ``emar_detail``. Because
that table has no admission or time columns it must be joined to ``emar``;
the join runs out of core with DuckDB when DuckDB is installed (``pip install
duckdb``). Without DuckDB the verification indicator is reported as not
assessable.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterator, Optional

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import clock_minutes, hours_between, to_datetime
from ..schema import CODABLE_DOMAINS, DOMAIN_INDEX, NO_LINK, harmonise_group
from .base import TableAdapter, apply_lookup, as_id, lookup_array, make_events

_CODABLE_INDEX = np.array([DOMAIN_INDEX[d] for d in CODABLE_DOMAINS], dtype=np.int8)

log = logging.getLogger("dhmaudit")

_TS = "%Y-%m-%d %H:%M:%S"

#: ICU chart item identifiers (MetaVision) mapped to core concepts.
CHART_ITEMS: Dict[int, str] = {
    220045: "heart_rate",
    220210: "resp_rate", 224690: "resp_rate",
    220277: "spo2",
    220179: "sbp", 220050: "sbp", 225309: "sbp",
    220180: "dbp", 220051: "dbp", 225310: "dbp",
    220181: "map", 220052: "map", 225312: "map",
    223762: "temperature", 223761: "temperature",
    220739: "gcs_eye", 223900: "gcs_verbal", 223901: "gcs_motor",
    225664: "glucose", 220621: "glucose", 226537: "glucose",
}

#: Laboratory item identifiers mapped to core concepts.
LAB_ITEMS: Dict[int, str] = {
    50912: "creatinine",
    50983: "sodium", 50824: "sodium",
    50971: "potassium", 50822: "potassium",
    51222: "haemoglobin", 50811: "haemoglobin",
    51301: "wbc", 51300: "wbc",
    51265: "platelets",
    50931: "glucose", 50809: "glucose",
    50813: "lactate",
    50902: "chloride", 50806: "chloride",
    50882: "bicarbonate",
    51006: "bun",
    50885: "bilirubin",
    50820: "ph", 50821: "pao2", 50818: "paco2",
}

#: Output event item identifiers that record urine output.
URINE_ITEMS = (226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227489)

_PERIODS = ((2008, 2010), (2011, 2013), (2014, 2016), (2017, 2019), (2020, 2022))


def _period_label(year: float) -> object:
    if not np.isfinite(year):
        return np.nan
    year = min(max(year, _PERIODS[0][0]), _PERIODS[-1][1])
    for lo, hi in _PERIODS:
        if lo <= year <= hi:
            return f"{lo}-{hi}"
    return np.nan


def _emar_status(text: pd.Series) -> np.ndarray:
    t = text.astype(object).where(text.notna(), "").astype(str).str.lower()
    status = np.where(t == "", None, "done").astype(object)
    status[t.str.contains("not |not$|hold|refus|missed|not given", regex=True).to_numpy()] = "not_done"
    status[t.str.contains("delay|pending|due", regex=True).to_numpy()] = "in_progress"
    status[t.str.contains("error|wrong", regex=True).to_numpy()] = "error"
    return status


def _metavision_status(text: pd.Series) -> np.ndarray:
    t = text.astype(object).where(text.notna(), "").astype(str).str.lower()
    status = np.where(t == "", None, "done").astype(object)
    status[t.str.contains("rewritten").to_numpy()] = "error"
    status[t.str.contains("paused|changedose|change dose").to_numpy()] = "in_progress"
    status[t.str.contains("not ").to_numpy()] = "not_done"
    return status


class MimicIVAdapter(TableAdapter):
    """MIMIC-IV adapter (ICU stays as encounters)."""

    name = "mimic-iv"
    title = "MIMIC-IV"
    subdirs = ("", "hosp", "icu")
    default_tables = (
        "chartevents", "labevents", "outputevents", "inputevents", "procedureevents",
        "datetimeevents", "emar", "prescriptions", "diagnoses_icd", "procedures_icd", "microbiologyevents",
    )
    optional_tables = ()

    def __init__(self, root, site_id: str = "mimic-iv", hosp_pre_hours: float = 24.0,
                 hosp_post_hours: float = 1.0, emar_verification: bool = True, **kwargs) -> None:
        super().__init__(root, **kwargs)
        self.site_id = site_id
        self.hosp_pre_hours = float(hosp_pre_hours)
        self.hosp_post_hours = float(hosp_post_hours)
        self.emar_verification = emar_verification
        self._chart_concept_lut = lookup_array(CHART_ITEMS, C.CONCEPT_KEYS, size=240_000)
        self._lab_concept_lut = lookup_array(LAB_ITEMS, C.CONCEPT_KEYS, size=60_000)
        self._chart_domain_lut: Optional[np.ndarray] = None
        self._stays: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    def build_encounters(self) -> pd.DataFrame:
        icu = self.read_small(
            "icustays", ["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime"],
            {"subject_id": "float", "hadm_id": "float", "stay_id": "float", "first_careunit": "str",
             "intime": "str", "outtime": "str"},
        )
        pat = self.read_small(
            "patients", ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"],
            {"subject_id": "float", "gender": "str", "anchor_age": "float", "anchor_year": "float",
             "anchor_year_group": "str"},
        )
        adm = self.read_small(
            "admissions", ["hadm_id", "race", "ethnicity", "hospital_expire_flag"],
            {"hadm_id": "float", "race": "str", "ethnicity": "str", "hospital_expire_flag": "float"},
        )
        icu = icu.dropna(subset=["stay_id", "intime"]).copy()
        icu["intime"] = to_datetime(icu["intime"], _TS)
        icu["outtime"] = to_datetime(icu["outtime"], _TS)
        icu = icu.merge(pat, on="subject_id", how="left").merge(adm, on="hadm_id", how="left")
        race_col = "race" if "race" in icu.columns else "ethnicity"
        year = icu["intime"].dt.year.astype(float)
        lower = pd.to_numeric(icu["anchor_year_group"].astype(str).str[:4], errors="coerce")
        est_year = lower + 1 + (year - icu["anchor_year"])
        enc = pd.DataFrame(
            {
                "encounter_id": icu["stay_id"].astype(np.int64).to_numpy(),
                "site_id": self.site_id,
                "patient_id": icu["subject_id"].astype(np.int64).astype(str).to_numpy(),
                "unit_id": icu["first_careunit"].to_numpy(),
                "period": [_period_label(y) for y in est_year.to_numpy(dtype=float)],
                "los_h": hours_between(icu["outtime"], icu["intime"]),
                "t0_clock_min": clock_minutes(icu["intime"]),
                "age": (icu["anchor_age"] + (year - icu["anchor_year"])).to_numpy(dtype=float),
                "sex": icu["gender"].to_numpy(),
                "group": harmonise_group(icu[race_col]).to_numpy() if race_col in icu.columns else np.nan,
                "died": icu["hospital_expire_flag"].to_numpy(dtype=float),
                "hadm_id": icu["hadm_id"].to_numpy(dtype=float),
            }
        )
        stays = icu[["hadm_id", "stay_id", "intime", "outtime"]].copy()
        stays["stay_id"] = stays["stay_id"].astype(np.int64)
        stays["los_h"] = hours_between(stays["outtime"], stays["intime"])
        self._stays = stays
        self._intime = pd.Series(stays["intime"].to_numpy(), index=pd.Index(stays["stay_id"].to_numpy()))
        self._icu_hadm = pd.Index(stays["hadm_id"].dropna().unique())
        return enc

    def sites(self) -> pd.DataFrame:
        return pd.DataFrame({"site_id": [self.site_id], "country": ["United States"], "setting": ["academic"]})

    # ------------------------------------------------------------------
    def _icu_times(self, stay: pd.Series, *times: pd.Series):
        t0 = self._intime.reindex(stay.to_numpy()).reset_index(drop=True)
        return [hours_between(to_datetime(t, _TS), t0) for t in times]

    def _chart_domains(self) -> np.ndarray:
        if self._chart_domain_lut is None:
            lut = np.full(240_000, DOMAIN_INDEX["assessment"], dtype=np.int8)
            d_items = self.read_small("d_items", ["itemid", "category", "linksto"],
                                      {"itemid": "float", "category": "str", "linksto": "str"}, required=False)
            if d_items is not None and len(d_items):
                cat = d_items["category"].astype(str).str.lower()
                ids = d_items["itemid"].to_numpy(dtype=float)
                ok = np.isfinite(ids) & (ids < lut.size)
                vital = cat.str.contains("vital|hemodynamics|respiratory|neurolog").to_numpy()
                lab = cat.str.contains("^labs$|lab", regex=True).to_numpy()
                alarm = cat.str.contains("alarm").to_numpy()
                lut[ids[ok & vital].astype(int)] = DOMAIN_INDEX["vital"]
                lut[ids[ok & lab].astype(int)] = DOMAIN_INDEX["other"]
                lut[ids[ok & alarm].astype(int)] = DOMAIN_INDEX["other"]
            for item, key in CHART_ITEMS.items():
                concept = C.CONCEPT_BY_KEY[key]
                lut[item] = DOMAIN_INDEX[concept.domain]
            self._chart_domain_lut = lut
        return self._chart_domain_lut

    def _assign_by_time(self, hadm: pd.Series, when: pd.Series, extra: pd.DataFrame,
                        all_stays: bool = False) -> pd.DataFrame:
        """Attach admission-level rows to ICU stays.

        Returns ``extra`` restricted to matched rows with ``encounter_id`` and
        ``t_event_h`` columns added. With ``all_stays=True`` the row is
        attached to every stay of the admission (used for untimed codes).
        """
        frame = extra.drop(columns=[c for c in ("hadm_id", "stay_id") if c in extra.columns]).copy()
        frame["_hadm"] = pd.to_numeric(hadm, errors="coerce").to_numpy()
        frame["_when"] = to_datetime(when, _TS).to_numpy() if when is not None else pd.NaT
        frame["_row"] = np.arange(len(frame))
        frame = frame[frame["_hadm"].isin(self._icu_hadm)]
        if frame.empty:
            return frame.drop(columns=["_hadm", "_when", "_row"])
        merged = frame.merge(self._stays, left_on="_hadm", right_on="hadm_id", how="inner")
        rel = hours_between(merged["_when"], merged["intime"])
        merged["t_event_h"] = rel
        if not all_stays:
            ok = (rel >= -self.hosp_pre_hours) & (rel <= merged["los_h"].to_numpy() + self.hosp_post_hours)
            merged = merged[ok]
            merged = merged.sort_values(["_row", "intime"], ascending=[True, False]).drop_duplicates("_row")
        merged = merged.rename(columns={"stay_id": "encounter_id"})
        return merged.drop(columns=["_hadm", "_when", "_row", "hadm_id", "intime", "outtime", "los_h"])

    # ------------------------------------------------------------------ ICU
    def events_chartevents(self) -> Iterator[pd.DataFrame]:
        cols = ["stay_id", "caregiver_id", "charttime", "storetime", "itemid", "value", "valuenum", "valueuom"]
        dtypes = {"stay_id": "float", "caregiver_id": "float", "charttime": "str", "storetime": "str",
                  "itemid": "float", "value": "str", "valuenum": "float", "valueuom": "str"}
        dom_lut = self._chart_domains()
        for ch in self.stream("chartevents", cols, dtypes):
            ch = ch[ch["stay_id"].notna()]
            if ch.empty:
                continue
            t_ev, t_en = self._icu_times(ch["stay_id"], ch["charttime"], ch["storetime"])
            concept = apply_lookup(self._chart_concept_lut, ch["itemid"])
            domain = apply_lookup(dom_lut.astype(np.int16), ch["itemid"])
            domain[domain < 0] = DOMAIN_INDEX["assessment"]
            vnum = ch["valuenum"].to_numpy(dtype=float)
            vtext = ch["value"].where(ch["valuenum"].isna(), np.nan) if "value" in ch else None
            # item identifiers code laboratory, medication and procedure rows, as in the other event tables
            codable = np.isin(domain, _CODABLE_INDEX)
            itemid = ch["itemid"].to_numpy(dtype=float)
            yield make_events(
                len(ch), encounter_id=ch["stay_id"].astype(np.int64).to_numpy(), domain=domain.astype(np.int8),
                variable=itemid, concept=concept, value_num=vnum, value_text=vtext,
                code=np.where(codable, itemid, np.nan), code_system=np.where(codable, "local", None).astype(object),
                unit=ch.get("valueuom"), t_event_h=t_ev, t_entry_h=t_en, time_res_min=1.0, stream="charted",
                user_id=as_id(ch["caregiver_id"]) if "caregiver_id" in ch else None,
            )

    def events_outputevents(self) -> Iterator[pd.DataFrame]:
        cols = ["stay_id", "caregiver_id", "charttime", "storetime", "itemid", "value", "valueuom"]
        dtypes = {"stay_id": "float", "caregiver_id": "float", "charttime": "str", "storetime": "str",
                  "itemid": "float", "value": "float", "valueuom": "str"}
        urine = lookup_array({i: "urine_output" for i in URINE_ITEMS}, C.CONCEPT_KEYS, size=240_000)
        for ch in self.stream("outputevents", cols, dtypes):
            ch = ch[ch["stay_id"].notna()]
            if ch.empty:
                continue
            t_ev, t_en = self._icu_times(ch["stay_id"], ch["charttime"], ch["storetime"])
            yield make_events(
                len(ch), encounter_id=ch["stay_id"].astype(np.int64).to_numpy(), domain="fluid",
                variable=ch["itemid"].to_numpy(dtype=float), concept=apply_lookup(urine, ch["itemid"]),
                value_num=ch["value"].to_numpy(dtype=float), unit=ch.get("valueuom"), t_event_h=t_ev,
                t_entry_h=t_en, time_res_min=1.0, stream="charted", user_id=as_id(ch["caregiver_id"]),
            )

    def events_inputevents(self) -> Iterator[pd.DataFrame]:
        cols = ["stay_id", "caregiver_id", "starttime", "storetime", "itemid", "amount", "amountuom",
                "orderid", "statusdescription"]
        dtypes = {"stay_id": "float", "caregiver_id": "float", "starttime": "str", "storetime": "str",
                  "itemid": "float", "amount": "float", "amountuom": "str", "orderid": "float",
                  "statusdescription": "str"}
        for ch in self.stream("inputevents", cols, dtypes):
            ch = ch[ch["stay_id"].notna()]
            if ch.empty:
                continue
            t_ev, t_en = self._icu_times(ch["stay_id"], ch["starttime"], ch["storetime"])
            order = as_id(ch["orderid"]).fillna(NO_LINK).to_numpy() if "orderid" in ch else None
            yield make_events(
                len(ch), encounter_id=ch["stay_id"].astype(np.int64).to_numpy(), domain="med_admin",
                variable=ch["itemid"].to_numpy(dtype=float), value_num=ch["amount"].to_numpy(dtype=float),
                unit=ch.get("amountuom"), t_event_h=t_ev, t_entry_h=t_en, time_res_min=1.0, stream="charted",
                code=ch["itemid"].to_numpy(dtype=float), code_system="local",
                user_id=as_id(ch["caregiver_id"]), order_ref=order,
                status=_metavision_status(ch["statusdescription"]) if "statusdescription" in ch else None,
            )

    def events_procedureevents(self) -> Iterator[pd.DataFrame]:
        cols = ["stay_id", "caregiver_id", "starttime", "storetime", "itemid", "value", "valueuom",
                "statusdescription"]
        dtypes = {"stay_id": "float", "caregiver_id": "float", "starttime": "str", "storetime": "str",
                  "itemid": "float", "value": "float", "valueuom": "str", "statusdescription": "str"}
        for ch in self.stream("procedureevents", cols, dtypes):
            ch = ch[ch["stay_id"].notna()]
            if ch.empty:
                continue
            t_ev, t_en = self._icu_times(ch["stay_id"], ch["starttime"], ch["storetime"])
            yield make_events(
                len(ch), encounter_id=ch["stay_id"].astype(np.int64).to_numpy(), domain="procedure",
                variable=ch["itemid"].to_numpy(dtype=float), value_num=ch["value"].to_numpy(dtype=float),
                unit=ch.get("valueuom"), t_event_h=t_ev, t_entry_h=t_en, time_res_min=1.0, stream="charted",
                code=ch["itemid"].to_numpy(dtype=float), code_system="local",
                user_id=as_id(ch["caregiver_id"]),
                status=_metavision_status(ch["statusdescription"]) if "statusdescription" in ch else None,
            )

    def events_datetimeevents(self) -> Iterator[pd.DataFrame]:
        cols = ["stay_id", "caregiver_id", "charttime", "storetime", "itemid", "value"]
        dtypes = {"stay_id": "float", "caregiver_id": "float", "charttime": "str", "storetime": "str",
                  "itemid": "float", "value": "str"}
        for ch in self.stream("datetimeevents", cols, dtypes):
            ch = ch[ch["stay_id"].notna()]
            if ch.empty:
                continue
            t_ev, t_en = self._icu_times(ch["stay_id"], ch["charttime"], ch["storetime"])
            yield make_events(
                len(ch), encounter_id=ch["stay_id"].astype(np.int64).to_numpy(), domain="assessment",
                variable=ch["itemid"].to_numpy(dtype=float), value_text=ch["value"], t_event_h=t_ev,
                t_entry_h=t_en, time_res_min=1.0, stream="charted", user_id=as_id(ch["caregiver_id"]),
            )

    # ------------------------------------------------------------------ hosp
    def events_labevents(self) -> Iterator[pd.DataFrame]:
        cols = ["hadm_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom", "order_provider_id"]
        dtypes = {"hadm_id": "float", "itemid": "float", "charttime": "str", "storetime": "str", "value": "str",
                  "valuenum": "float", "valueuom": "str", "order_provider_id": "str"}
        for ch in self.stream("labevents", cols, dtypes):
            ch = ch[ch["hadm_id"].isin(self._icu_hadm)]
            if ch.empty:
                continue
            ch = ch.assign(_store=to_datetime(ch["storetime"], _TS))
            m = self._assign_by_time(ch["hadm_id"], ch["charttime"], ch)
            if m.empty:
                continue
            t0 = self._intime.reindex(m["encounter_id"].to_numpy()).reset_index(drop=True)
            t_en = hours_between(m["_store"].reset_index(drop=True), t0)
            yield make_events(
                len(m), encounter_id=m["encounter_id"].to_numpy(), domain="lab",
                variable=m["itemid"].to_numpy(dtype=float), concept=apply_lookup(self._lab_concept_lut, m["itemid"]),
                value_num=m["valuenum"].to_numpy(dtype=float),
                value_text=m["value"].where(m["valuenum"].isna(), np.nan).to_numpy(),
                unit=m["valueuom"].to_numpy(), t_event_h=m["t_event_h"].to_numpy(), t_entry_h=t_en,
                code=m["itemid"].to_numpy(dtype=float), code_system="local", time_res_min=1.0, stream="interface",
            )

    def events_microbiologyevents(self) -> Iterator[pd.DataFrame]:
        cols = ["hadm_id", "chartdate", "charttime", "storetime", "spec_type_desc", "test_name", "org_name"]
        dtypes = {c: "str" for c in cols}
        dtypes["hadm_id"] = "float"
        for ch in self.stream("microbiologyevents", cols, dtypes):
            ch = ch[ch["hadm_id"].isin(self._icu_hadm)]
            if ch.empty:
                continue
            when = ch["charttime"].fillna(ch["chartdate"]) if "chartdate" in ch else ch["charttime"]
            res = np.where(ch["charttime"].notna(), 1.0, 1440.0)
            ch = ch.assign(_res=res, _store=to_datetime(ch["storetime"], _TS))
            m = self._assign_by_time(ch["hadm_id"], when, ch)
            if m.empty:
                continue
            t0 = self._intime.reindex(m["encounter_id"].to_numpy()).reset_index(drop=True)
            yield make_events(
                len(m), encounter_id=m["encounter_id"].to_numpy(), domain="microbiology",
                variable=m["test_name"].to_numpy(), value_text=m["org_name"].to_numpy(),
                t_event_h=m["t_event_h"].to_numpy(), t_entry_h=hours_between(m["_store"].reset_index(drop=True), t0),
                time_res_min=m["_res"].to_numpy(), stream="interface",
            )

    def events_prescriptions(self) -> Iterator[pd.DataFrame]:
        cols = ["hadm_id", "starttime", "drug", "ndc", "formulary_drug_cd", "order_provider_id", "poe_id"]
        dtypes = {c: "str" for c in cols}
        dtypes["hadm_id"] = "float"
        for ch in self.stream("prescriptions", cols, dtypes):
            ch = ch[ch["hadm_id"].isin(self._icu_hadm)]
            if ch.empty:
                continue
            m = self._assign_by_time(ch["hadm_id"], ch["starttime"], ch)
            if m.empty:
                continue
            ndc = m["ndc"].astype(object) if "ndc" in m else pd.Series(np.nan, index=m.index)
            ndc_str = ndc.astype(str).str.strip()
            valid_ndc = ndc.notna() & ndc_str.str.fullmatch(r"\d{8,11}") & (ndc_str.str.strip("0") != "")
            code = np.where(valid_ndc, ndc_str, m.get("formulary_drug_cd", pd.Series(np.nan, index=m.index)))
            system = np.where(valid_ndc, "ndc", np.where(pd.notna(code), "local", None)).astype(object)
            yield make_events(
                len(m), encounter_id=m["encounter_id"].to_numpy(), domain="medication", variable=m["drug"].to_numpy(),
                value_text=m["drug"].to_numpy(), code=code, code_system=system, t_event_h=m["t_event_h"].to_numpy(),
                time_res_min=1.0, stream="order", user_id=m["order_provider_id"].to_numpy(),
            )

    def events_diagnoses_icd(self) -> Iterator[pd.DataFrame]:
        cols = ["hadm_id", "icd_code", "icd_version"]
        dtypes = {"hadm_id": "float", "icd_code": "str", "icd_version": "float"}
        for ch in self.stream("diagnoses_icd", cols, dtypes):
            ch = ch[ch["hadm_id"].isin(self._icu_hadm)]
            if ch.empty:
                continue
            m = self._assign_by_time(ch["hadm_id"], None, ch, all_stays=True)
            if m.empty:
                continue
            system = np.where(m["icd_version"].to_numpy() == 10, "icd10cm", "icd9cm").astype(object)
            yield make_events(
                len(m), encounter_id=m["encounter_id"].to_numpy(), domain="diagnosis", variable=m["icd_code"].to_numpy(),
                code=m["icd_code"].to_numpy(), code_system=system, t_event_h=np.nan, stream="unknown",
            )

    def events_procedures_icd(self) -> Iterator[pd.DataFrame]:
        cols = ["hadm_id", "chartdate", "icd_code", "icd_version"]
        dtypes = {"hadm_id": "float", "chartdate": "str", "icd_code": "str", "icd_version": "float"}
        for ch in self.stream("procedures_icd", cols, dtypes):
            ch = ch[ch["hadm_id"].isin(self._icu_hadm)]
            if ch.empty:
                continue
            m = self._assign_by_time(ch["hadm_id"], ch["chartdate"], ch, all_stays=True)
            if m.empty:
                continue
            system = np.where(m["icd_version"].to_numpy() == 10, "icd10pcs", "icd9cm").astype(object)
            yield make_events(
                len(m), encounter_id=m["encounter_id"].to_numpy(), domain="procedure", variable=m["icd_code"].to_numpy(),
                code=m["icd_code"].to_numpy(), code_system=system, t_event_h=m["t_event_h"].to_numpy(),
                time_res_min=1440.0, stream="unknown",
            )

    def events_emar(self) -> Iterator[pd.DataFrame]:
        detail = self.path("emar_detail") if self.emar_verification else None
        emar = self.path("emar")
        if emar is None:
            return
        frames = self._emar_duckdb(emar, detail) if detail is not None else None
        if frames is None:
            cols = ["hadm_id", "poe_id", "pharmacy_id", "enter_provider_id", "charttime", "storetime",
                    "event_txt", "medication"]
            dtypes = {c: "str" for c in cols}
            dtypes["hadm_id"] = "float"
            frames = (ch.assign(scanned=np.nan, noscan=np.nan) for ch in self.stream("emar", cols, dtypes))
        for ch in frames:
            ch = ch[pd.to_numeric(ch["hadm_id"], errors="coerce").isin(self._icu_hadm)]
            if ch.empty:
                continue
            ch = ch.assign(_store=to_datetime(ch["storetime"], _TS))
            m = self._assign_by_time(ch["hadm_id"], ch["charttime"], ch)
            if m.empty:
                continue
            t0 = self._intime.reindex(m["encounter_id"].to_numpy()).reset_index(drop=True)
            verified = np.where(pd.to_numeric(m["scanned"], errors="coerce") == 1, 1.0,
                                np.where(pd.to_numeric(m["noscan"], errors="coerce") == 1, 0.0, np.nan))
            order = m["poe_id"].where(m["poe_id"].notna(), m["pharmacy_id"])
            order = order.astype(object).where(order.notna(), NO_LINK)
            yield make_events(
                len(m), encounter_id=m["encounter_id"].to_numpy(), domain="med_admin",
                variable=m["medication"].to_numpy(), value_text=m["event_txt"].to_numpy(),
                t_event_h=m["t_event_h"].to_numpy(),
                t_entry_h=hours_between(m["_store"].reset_index(drop=True), t0), time_res_min=1.0,
                stream="charted", user_id=m["enter_provider_id"].to_numpy(), status=_emar_status(m["event_txt"]),
                verified=verified, order_ref=order.to_numpy(),
            )

    def _emar_duckdb(self, emar, detail):
        """Stream eMAR rows joined to barcode verification flags, or ``None``."""
        try:
            import duckdb
        except ImportError:
            log.warning("MIMIC-IV: duckdb is not installed; barcode verification will be reported as not "
                        "assessable (pip install duckdb)")
            return None

        def rel(path):
            p = str(path).replace("\\", "/").replace("'", "''")
            if path.is_dir():
                return f"read_parquet('{p}/**/*.parquet')"
            if str(path).lower().endswith((".parquet", ".pq")):
                return f"read_parquet('{p}')"
            return f"read_csv('{p}', header=true, all_varchar=true)"

        sql = f"""
            WITH d AS (
                SELECT CAST(subject_id AS BIGINT) AS subject_id, CAST(emar_seq AS BIGINT) AS emar_seq,
                       MAX(CASE WHEN barcode_type IS NOT NULL AND TRIM(CAST(barcode_type AS VARCHAR)) <> ''
                           THEN 1 ELSE 0 END) AS scanned,
                       MAX(CASE WHEN reason_for_no_barcode IS NOT NULL
                                AND TRIM(CAST(reason_for_no_barcode AS VARCHAR)) <> '' THEN 1 ELSE 0 END) AS noscan
                FROM {rel(detail)}
                GROUP BY 1, 2
            )
            SELECT CAST(e.hadm_id AS DOUBLE) AS hadm_id, CAST(e.poe_id AS VARCHAR) AS poe_id,
                   CAST(e.pharmacy_id AS VARCHAR) AS pharmacy_id,
                   CAST(e.enter_provider_id AS VARCHAR) AS enter_provider_id,
                   CAST(e.charttime AS VARCHAR) AS charttime, CAST(e.storetime AS VARCHAR) AS storetime,
                   CAST(e.event_txt AS VARCHAR) AS event_txt, CAST(e.medication AS VARCHAR) AS medication,
                   d.scanned, d.noscan
            FROM {rel(emar)} e
            JOIN icu_hadm h ON TRY_CAST(e.hadm_id AS DOUBLE) = h.hadm_id
            LEFT JOIN d ON TRY_CAST(e.subject_id AS BIGINT) = d.subject_id
                       AND TRY_CAST(e.emar_seq AS BIGINT) = d.emar_seq
        """
        con = duckdb.connect()
        try:
            con.register("icu_hadm", pd.DataFrame({"hadm_id": self._icu_hadm.to_numpy(dtype=float)}))
            relation = con.sql(sql)
            for method in ("to_arrow_reader", "fetch_arrow_reader", "record_batch"):
                if hasattr(relation, method):
                    reader = getattr(relation, method)(self.chunksize)
                    break
            else:
                reader = con.execute(sql).fetch_record_batch(self.chunksize)
        except Exception as exc:  # duckdb raises several error types
            con.close()
            log.warning("MIMIC-IV: eMAR verification join failed (%s); continuing without it", exc)
            return None

        def batches():
            try:
                for batch in reader:
                    frame = batch if isinstance(batch, pd.DataFrame) else batch.to_pandas()
                    if frame.empty:
                        break
                    for col in ("poe_id", "pharmacy_id", "enter_provider_id", "event_txt", "medication"):
                        frame[col] = frame[col].where(frame[col].notna() & (frame[col].astype(str) != ""), np.nan)
                    yield frame
            finally:
                con.close()

        return batches()
