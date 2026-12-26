"""Adapter for the eICU Collaborative Research Database (version 2.0).

Encounters are ICU unit stays (``patient.patientunitstayid``) and sites are
hospitals (``hospitalid``). All eICU times are minute offsets from unit
admission, which map directly onto the canonical hours-since-start scale.
Several eICU tables record both the time a value refers to and the time it
was entered (``...offset`` and ``...entryoffset``), which makes documentation
timeliness measurable across more than 200 hospitals.

Capture streams:

* ``vitalPeriodic`` and ``vitalAperiodic`` are values interfaced from bedside
  monitors and are labelled ``device``.
* ``nurseCharting`` and the other flowsheet tables are labelled ``charted``.
  Some hospitals interface charted values from a bedside system, which the
  release does not distinguish.
* ``lab`` results are labelled ``interface``.
"""

from __future__ import annotations

from typing import Dict, Iterator, Tuple

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import parse_numeric
from ..schema import DOMAIN_INDEX, detect_icd_system, first_code, harmonise_group
from .base import TableAdapter, as_id, make_events

#: Wide monitor columns mapped to concepts (None = tracked as a non-core vital).
VITAL_PERIODIC: Dict[str, object] = {
    "heartrate": "heart_rate", "respiration": "resp_rate", "sao2": "spo2", "temperature": "temperature",
    "systemicsystolic": "sbp", "systemicdiastolic": "dbp", "systemicmean": "map",
    "cvp": None, "etco2": None, "pasystolic": None, "padiastolic": None, "pamean": None, "icp": None,
    "st1": None, "st2": None, "st3": None,
}
VITAL_APERIODIC: Dict[str, object] = {
    "noninvasivesystolic": "sbp", "noninvasivediastolic": "dbp", "noninvasivemean": "map",
    "paop": None, "cardiacoutput": None, "cardiacinput": None, "svr": None, "svri": None, "pvr": None, "pvri": None,
}

#: Flowsheet (label, name) pairs mapped to concepts, with the unit implied by the label.
NURSE_CHARTING: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("heart rate", "heart rate"): ("heart_rate", "/min"),
    ("respiratory rate", "respiratory rate"): ("resp_rate", "/min"),
    ("o2 saturation", "o2 saturation"): ("spo2", "%"),
    ("non-invasive bp", "non-invasive bp systolic"): ("sbp", "mmHg"),
    ("non-invasive bp", "non-invasive bp diastolic"): ("dbp", "mmHg"),
    ("non-invasive bp", "non-invasive bp mean"): ("map", "mmHg"),
    ("invasive bp", "invasive bp systolic"): ("sbp", "mmHg"),
    ("invasive bp", "invasive bp diastolic"): ("dbp", "mmHg"),
    ("invasive bp", "invasive bp mean"): ("map", "mmHg"),
    ("map (mmhg)", "value"): ("map", "mmHg"),
    ("arterial line map (mmhg)", "value"): ("map", "mmHg"),
    ("temperature", "temperature (c)"): ("temperature", "Cel"),
    ("temperature", "temperature (f)"): ("temperature", "[degF]"),
    ("glasgow coma score", "gcs total"): ("gcs_total", "{score}"),
    ("score (glasgow coma scale)", "value"): ("gcs_total", "{score}"),
    ("glasgow coma score", "eyes"): ("gcs_eye", "{score}"),
    ("glasgow coma score", "verbal"): ("gcs_verbal", "{score}"),
    ("glasgow coma score", "motor"): ("gcs_motor", "{score}"),
    ("bedside glucose", "bedside glucose"): ("glucose", "mg/dL"),
}

#: Standardised eICU laboratory names mapped to concepts.
LAB_NAMES: Dict[str, str] = {
    "creatinine": "creatinine", "sodium": "sodium", "potassium": "potassium", "hgb": "haemoglobin",
    "wbc x 1000": "wbc", "platelets x 1000": "platelets", "glucose": "glucose", "bedside glucose": "glucose",
    "lactate": "lactate", "chloride": "chloride", "bicarbonate": "bicarbonate", "bun": "bun",
    "total bilirubin": "bilirubin", "ph": "ph", "pao2": "pao2", "paco2": "paco2",
}

_UO_PREFIX = "flowsheet|flowsheet cell labels|i&o|output (ml)|"
_UO_WORDS = ("urine", "foley", "void", "urethral catheter", "urinary catheter", "external urethral")


class EICUAdapter(TableAdapter):
    """eICU-CRD adapter (ICU unit stays as encounters, hospitals as sites)."""

    name = "eicu"
    title = "eICU Collaborative Research Database"
    default_tables = (
        "vitalperiodic", "vitalaperiodic", "nursecharting", "lab", "medication", "infusiondrug", "diagnosis",
        "intakeoutput", "nurseassessment", "nursecare", "respiratorycharting", "treatment", "microlab",
        "pasthistory", "admissiondx", "note",
    )
    optional_tables = ("careplangeneral", "allergy", "admissiondrug")

    # ------------------------------------------------------------------
    def build_encounters(self) -> pd.DataFrame:
        cols = ["patientunitstayid", "uniquepid", "hospitalid", "unittype", "wardid", "gender", "age", "ethnicity",
                "unitadmittime24", "unitdischargeoffset", "hospitaldischargestatus", "hospitaldischargeyear",
                "unitvisitnumber", "unitstaytype"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", "hospitalid": "float", "unitdischargeoffset": "float",
                       "hospitaldischargeyear": "float", "wardid": "float", "unitvisitnumber": "float"})
        pat = self.read_small("patient", cols, dtypes)
        pat = pat.dropna(subset=["patientunitstayid"])
        age = pat["age"].astype(str).str.replace(">", "", regex=False).str.strip()
        age = pd.to_numeric(age, errors="coerce")
        clock = pd.to_timedelta(pat["unitadmittime24"].astype(str), errors="coerce").dt.total_seconds() / 60.0
        status = pat["hospitaldischargestatus"].astype(str).str.lower()
        died = np.where(status == "expired", 1.0, np.where(status == "alive", 0.0, np.nan))
        year = pat["hospitaldischargeyear"]
        enc = pd.DataFrame(
            {
                "encounter_id": pat["patientunitstayid"].astype(np.int64).to_numpy(),
                "site_id": as_id(pat["hospitalid"]).fillna("unknown").to_numpy(),
                "patient_id": pat["uniquepid"].to_numpy(),
                "unit_id": pat["unittype"].to_numpy(),
                "period": np.where(year.notna(), year.fillna(0).astype(int).astype(str), np.nan),
                "los_h": pat["unitdischargeoffset"].to_numpy(dtype=float) / 60.0,
                "t0_clock_min": clock.to_numpy(dtype=float),
                "age": age.to_numpy(dtype=float),
                "sex": pat["gender"].to_numpy(),
                "group": harmonise_group(pat["ethnicity"]).to_numpy(),
                "died": died,
                "unit_visit": pat["unitvisitnumber"].to_numpy(dtype=float),
            }
        )
        apache = self.read_small(
            "apachepatientresult", ["patientunitstayid", "apacheversion", "predictedhospitalmortality"],
            {"patientunitstayid": "float", "apacheversion": "str", "predictedhospitalmortality": "str"},
            required=False,
        )
        if apache is not None and len(apache):
            apache = apache.dropna(subset=["patientunitstayid"])
            apache["risk"] = parse_numeric(apache["predictedhospitalmortality"])
            apache = apache[(apache["risk"] >= 0) & (apache["risk"] <= 1)]
            apache["_rank"] = (apache["apacheversion"].astype(str).str.upper() == "IVA").astype(int)
            apache = apache.sort_values("_rank", ascending=False).drop_duplicates("patientunitstayid")
            risk = pd.Series(apache["risk"].to_numpy(), index=apache["patientunitstayid"].astype(np.int64).to_numpy())
            enc["expected_risk"] = risk.reindex(enc["encounter_id"].to_numpy()).to_numpy()
        return enc

    def sites(self) -> pd.DataFrame:
        hosp = self.read_small(
            "hospital", ["hospitalid", "numbedscategory", "teachingstatus", "region"],
            {"hospitalid": "float", "numbedscategory": "str", "teachingstatus": "str", "region": "str"},
            required=False,
        )
        if hosp is None:
            return None
        hosp = hosp.dropna(subset=["hospitalid"])
        teaching = hosp["teachingstatus"].astype(str).str.lower().map({"true": "teaching", "t": "teaching",
                                                                     "false": "non-teaching", "f": "non-teaching"})
        return pd.DataFrame(
            {
                "site_id": as_id(hosp["hospitalid"]).to_numpy(),
                "bed_size": hosp["numbedscategory"].to_numpy(),
                "teaching": teaching.to_numpy(),
                "region": hosp["region"].to_numpy(),
                "country": "United States",
            }
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _offset_h(values) -> np.ndarray:
        return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float) / 60.0

    def _wide_vitals(self, table: str, mapping: Dict[str, object]) -> Iterator[pd.DataFrame]:
        cols = ["patientunitstayid", "observationoffset"] + list(mapping)
        dtypes = {c: "float" for c in cols}
        for ch in self.stream(table, cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            present = [c for c in mapping if c in ch.columns]
            if ch.empty or not present:
                continue
            values = ch[present].to_numpy(dtype=float)
            rows, cols_idx = np.nonzero(np.isfinite(values))
            if rows.size == 0:
                continue
            concept_codes = np.array(
                [C.CONCEPT_INDEX[mapping[c]] if mapping[c] else -1 for c in present], dtype=np.int16
            )
            stay = ch["patientunitstayid"].to_numpy(dtype=float)[rows].astype(np.int64)
            t = ch["observationoffset"].to_numpy(dtype=float)[rows] / 60.0
            yield make_events(
                rows.size, encounter_id=stay, domain="vital", variable=np.asarray(present, dtype=object)[cols_idx],
                concept=concept_codes[cols_idx], value_num=values[rows, cols_idx], t_event_h=t, time_res_min=1.0,
                stream="device",
            )

    # ------------------------------------------------------------------ tables
    def events_vitalperiodic(self):
        yield from self._wide_vitals("vitalperiodic", VITAL_PERIODIC)

    def events_vitalaperiodic(self):
        yield from self._wide_vitals("vitalaperiodic", VITAL_APERIODIC)

    def events_nursecharting(self):
        cols = ["patientunitstayid", "nursingchartoffset", "nursingchartentryoffset", "nursingchartcelltypecat",
                "nursingchartcelltypevallabel", "nursingchartcelltypevalname", "nursingchartvalue"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", "nursingchartoffset": "float", "nursingchartentryoffset": "float"})
        concept_by_key = {f"{a}|{b}": C.CONCEPT_INDEX[v[0]] for (a, b), v in NURSE_CHARTING.items()}
        unit_by_key = {f"{a}|{b}": v[1] for (a, b), v in NURSE_CHARTING.items()}
        for ch in self.stream("nursecharting", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            key = (ch["nursingchartcelltypevallabel"].astype(str).str.strip().str.lower() + "|" +
                   ch["nursingchartcelltypevalname"].astype(str).str.strip().str.lower())
            concept = key.map(concept_by_key).fillna(-1).to_numpy(dtype=float).astype(np.int16)
            unit = key.map(unit_by_key).to_numpy(dtype=object)
            raw = ch["nursingchartvalue"]
            vnum = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
            numeric_like = np.isfinite(vnum)
            cat = ch["nursingchartcelltypecat"].astype(str).str.lower()
            domain = np.where(cat.str.contains("vital").to_numpy() | (concept >= 0), DOMAIN_INDEX["vital"],
                              DOMAIN_INDEX["assessment"]).astype(np.int8)
            variable = (ch["nursingchartcelltypevallabel"].astype(str) + "|" +
                        ch["nursingchartcelltypevalname"].astype(str)).to_numpy()
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain=domain,
                variable=variable, concept=concept, value_num=vnum,
                value_text=raw.where(~numeric_like, np.nan).to_numpy(), unit_implied=unit,
                t_event_h=self._offset_h(ch["nursingchartoffset"]),
                t_entry_h=self._offset_h(ch["nursingchartentryoffset"]), time_res_min=1.0, stream="charted",
            )

    def events_lab(self):
        cols = ["patientunitstayid", "labresultoffset", "labresultrevisedoffset", "labname", "labresult",
                "labresulttext", "labmeasurenamesystem", "labmeasurenameinterface"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", "labresultoffset": "float", "labresultrevisedoffset": "float",
                       "labresult": "float"})
        for ch in self.stream("lab", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            name = ch["labname"].astype(str).str.strip().str.lower()
            concept_keys = name.map(LAB_NAMES)
            unit = ch["labmeasurenamesystem"].where(ch["labmeasurenamesystem"].notna(),
                                                     ch.get("labmeasurenameinterface"))
            vnum = ch["labresult"].to_numpy(dtype=float)
            text = ch["labresulttext"].where(np.isnan(vnum), np.nan) if "labresulttext" in ch else None
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="lab",
                variable=ch["labname"].to_numpy(), concept=concept_keys.to_numpy(), value_num=vnum,
                value_text=text, unit=unit.to_numpy(), code=ch["labname"].to_numpy(), code_system="vendor",
                t_event_h=self._offset_h(ch["labresultoffset"]),
                t_entry_h=self._offset_h(ch["labresultrevisedoffset"]), time_res_min=1.0, stream="interface",
            )

    def events_medication(self):
        cols = ["patientunitstayid", "drugorderoffset", "drugstartoffset", "drugordercancelled", "drugname",
                "drughiclseqno", "dosage", "routeadmin"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", "drugorderoffset": "float", "drugstartoffset": "float"})
        for ch in self.stream("medication", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            hicl = ch["drughiclseqno"].astype(str).str.strip()
            has_code = ch["drughiclseqno"].notna() & (hicl != "") & (hicl != "0")
            cancelled = ch["drugordercancelled"].astype(str).str.lower().isin(["yes", "y", "true", "1"])
            status = np.where(cancelled, "cancelled", "done").astype(object)
            t = self._offset_h(ch["drugstartoffset"])
            t_order = self._offset_h(ch["drugorderoffset"])
            t = np.where(np.isnan(t), t_order, t)
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="medication",
                variable=ch["drugname"].to_numpy(), value_text=ch["dosage"].to_numpy(),
                code=hicl.where(has_code, None).to_numpy(dtype=object),
                code_system=np.where(has_code.to_numpy(), "hicl", None).astype(object),
                t_event_h=t, time_res_min=1.0, stream="order", status=status,
            )

    def events_infusiondrug(self):
        cols = ["patientunitstayid", "infusionoffset", "drugname", "drugrate", "infusionrate"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", "infusionoffset": "float"})
        for ch in self.stream("infusiondrug", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="med_admin",
                variable=ch["drugname"].to_numpy(), value_num=parse_numeric(ch["drugrate"]).to_numpy(),
                t_event_h=self._offset_h(ch["infusionoffset"]), time_res_min=1.0, stream="charted",
            )

    def events_diagnosis(self):
        cols = ["patientunitstayid", "diagnosisoffset", "diagnosisstring", "icd9code", "diagnosispriority"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", "diagnosisoffset": "float"})
        for ch in self.stream("diagnosis", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            icd = first_code(ch["icd9code"])
            # diagnoses are chosen from the vendor's hierarchical list; the path is the code when no ICD code is given
            path = ch["diagnosisstring"].where(ch["diagnosisstring"].astype(str).str.strip() != "", np.nan)
            code = icd.where(icd.notna(), path)
            system = detect_icd_system(icd).where(icd.notna(), np.where(path.notna(), "vendor", None))
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="diagnosis",
                variable=ch["diagnosisstring"].to_numpy(), value_text=ch["diagnosisstring"].to_numpy(),
                code=code.to_numpy(dtype=object), code_system=system.to_numpy(dtype=object),
                t_event_h=self._offset_h(ch["diagnosisoffset"]), time_res_min=1.0, stream="charted",
            )

    def events_intakeoutput(self):
        cols = ["patientunitstayid", "intakeoutputoffset", "intakeoutputentryoffset", "cellpath", "celllabel",
                "cellvaluenumeric", "cellvaluetext"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", "intakeoutputoffset": "float",
                       "intakeoutputentryoffset": "float", "cellvaluenumeric": "float"})
        uo = C.CONCEPT_INDEX["urine_output"]
        for ch in self.stream("intakeoutput", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            path = ch["cellpath"].astype(str).str.lower()
            is_uo = path.str.startswith(_UO_PREFIX) & path.str.contains("|".join(_UO_WORDS), regex=True)
            is_uo &= ~path.str.contains("pacu|irrigant", regex=True)
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="fluid",
                variable=ch["celllabel"].to_numpy(), concept=np.where(is_uo, uo, -1).astype(np.int16),
                value_num=ch["cellvaluenumeric"].to_numpy(dtype=float),
                unit_implied=np.where(is_uo.to_numpy(), "mL", None).astype(object),
                t_event_h=self._offset_h(ch["intakeoutputoffset"]),
                t_entry_h=self._offset_h(ch["intakeoutputentryoffset"]), time_res_min=1.0, stream="charted",
            )

    def _flowsheet(self, table, offset, entry, label_cols, value_col, domain="assessment"):
        cols = ["patientunitstayid", offset, entry] + list(label_cols) + [value_col]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"patientunitstayid": "float", offset: "float", entry: "float"})
        for ch in self.stream(table, cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            present = [c for c in label_cols if c in ch.columns]
            variable = None
            if present:
                joined = ch[present[0]].astype(str)
                for extra in present[1:]:
                    joined = joined + "|" + ch[extra].astype(str)
                variable = joined.to_numpy()
            raw = ch[value_col] if value_col in ch else pd.Series(np.nan, index=ch.index)
            vnum = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain=domain,
                variable=variable, value_num=vnum, value_text=raw.where(np.isnan(vnum), np.nan).to_numpy(),
                t_event_h=self._offset_h(ch[offset]),
                t_entry_h=self._offset_h(ch[entry]) if entry in ch else None, time_res_min=1.0, stream="charted",
            )

    def events_nurseassessment(self):
        yield from self._flowsheet("nurseassessment", "nurseassessoffset", "nurseassessentryoffset",
                                   ("celllabel", "cellattribute"), "cellattributevalue")

    def events_nursecare(self):
        yield from self._flowsheet("nursecare", "nursecareoffset", "nursecareentryoffset",
                                   ("celllabel", "cellattribute"), "cellattributevalue")

    def events_respiratorycharting(self):
        yield from self._flowsheet("respiratorycharting", "respchartoffset", "respchartentryoffset",
                                   ("respcharttypecat", "respchartvaluelabel"), "respchartvalue")

    def events_pasthistory(self):
        yield from self._flowsheet("pasthistory", "pasthistoryoffset", "pasthistoryenteredoffset",
                                   ("pasthistorypath",), "pasthistoryvalue", domain="history")

    def events_note(self):
        yield from self._flowsheet("note", "noteoffset", "noteenteredoffset", ("notetype", "notepath"),
                                   "notetext", domain="note")

    def events_careplangeneral(self):
        yield from self._flowsheet("careplangeneral", "cplitemoffset", "cplitemoffset_entry", ("cplgroup",),
                                   "cplitemvalue", domain="careplan")

    def events_allergy(self):
        yield from self._flowsheet("allergy", "allergyoffset", "allergyenteredoffset", ("allergytype",),
                                   "allergyname", domain="history")

    def events_admissiondrug(self):
        yield from self._flowsheet("admissiondrug", "drugoffset", "drugenteredoffset", ("drugname",),
                                   "drugdosage", domain="history")

    def events_treatment(self):
        cols = ["patientunitstayid", "treatmentoffset", "treatmentstring"]
        dtypes = {"patientunitstayid": "float", "treatmentoffset": "float", "treatmentstring": "str"}
        for ch in self.stream("treatment", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            # treatments are chosen from the vendor's hierarchical list, so the path is a vendor code
            path = ch["treatmentstring"].where(ch["treatmentstring"].astype(str).str.strip() != "", np.nan)
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="procedure",
                variable=ch["treatmentstring"].to_numpy(), value_text=ch["treatmentstring"].to_numpy(),
                code=path.to_numpy(dtype=object), code_system=np.where(path.notna(), "vendor", None).astype(object),
                t_event_h=self._offset_h(ch["treatmentoffset"]), time_res_min=1.0, stream="charted",
            )

    def events_microlab(self):
        cols = ["patientunitstayid", "culturetakenoffset", "culturesite", "organism"]
        dtypes = {"patientunitstayid": "float", "culturetakenoffset": "float", "culturesite": "str", "organism": "str"}
        for ch in self.stream("microlab", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="microbiology",
                variable=ch["culturesite"].to_numpy(), value_text=ch["organism"].to_numpy(),
                t_event_h=self._offset_h(ch["culturetakenoffset"]), time_res_min=1.0, stream="interface",
            )

    def events_admissiondx(self):
        cols = ["patientunitstayid", "admitdxenteredoffset", "admitdxpath", "admitdxname"]
        dtypes = {"patientunitstayid": "float", "admitdxenteredoffset": "float", "admitdxpath": "str",
                  "admitdxname": "str"}
        for ch in self.stream("admissiondx", cols, dtypes):
            ch = ch[ch["patientunitstayid"].notna()]
            if ch.empty:
                continue
            yield make_events(
                len(ch), encounter_id=ch["patientunitstayid"].astype(np.int64).to_numpy(), domain="diagnosis",
                variable=ch["admitdxpath"].to_numpy(), value_text=ch["admitdxname"].to_numpy(),
                code=ch["admitdxpath"].to_numpy(), code_system="apache",
                t_event_h=self._offset_h(ch["admitdxenteredoffset"]), time_res_min=1.0, stream="charted",
            )
