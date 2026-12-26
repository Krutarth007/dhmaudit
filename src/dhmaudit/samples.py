"""Tiny synthetic databases in the native layout of supported sources.

These files reproduce the *structure* (table names, column names, codes,
time conventions and folder layouts) of MIMIC-IV, eICU-CRD, the Zigong ICU
database, OMOP CDM, FHIR R4 and DHIS2 exports with randomly generated
content. They contain no real patient data. They are used to test adapters,
to try the package before credentialed data access is granted and to teach.

Example
-------
>>> from dhmaudit.samples import write_sample
>>> folder = write_sample("eicu", "sample_eicu")
>>> result = dhmaudit.audit(dhmaudit.open_source("eicu", folder))
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]

_BASE = pd.Timestamp("2150-01-01 00:00:00")


def _write(df: pd.DataFrame, folder: Path, name: str, layout: str, encoding: str = "utf-8") -> Path:
    """Write a table as ``name.csv`` (flat), ``name.csv/name.csv`` (nested) or ``name.csv.gz`` (gz)."""
    folder.mkdir(parents=True, exist_ok=True)
    if layout == "nested":
        sub = folder / f"{name}.csv"
        sub.mkdir(parents=True, exist_ok=True)
        path = sub / f"{name}.csv"
        df.to_csv(path, index=False, encoding=encoding)
    elif layout == "gz":
        path = folder / f"{name}.csv.gz"
        with gzip.open(path, "wt", encoding=encoding, newline="") as fh:
            df.to_csv(fh, index=False)
    elif layout == "parquet":
        path = folder / f"{name}.parquet"
        df.to_parquet(path, index=False)
    else:
        path = folder / f"{name}.csv"
        df.to_csv(path, index=False, encoding=encoding)
    return path


def _ts(hours: np.ndarray, start: pd.Timestamp) -> List[Optional[str]]:
    out = []
    for h in np.asarray(hours, dtype=float):
        out.append(None if not np.isfinite(h) else (start + pd.Timedelta(hours=float(h))).strftime("%Y-%m-%d %H:%M:%S"))
    return out


# ---------------------------------------------------------------------------------------------------------
# MIMIC-IV
# ---------------------------------------------------------------------------------------------------------
_MIMIC_CHART = ((220045, "Heart Rate", 85, 15, "bpm", "Routine Vital Signs"),
                (220210, "Respiratory Rate", 18, 4, "insp/min", "Respiratory"),
                (220277, "O2 saturation pulseoxymetry", 96, 2, "%", "Respiratory"),
                (220179, "Non Invasive Blood Pressure systolic", 120, 18, "mmHg", "Routine Vital Signs"),
                (220180, "Non Invasive Blood Pressure diastolic", 65, 10, "mmHg", "Routine Vital Signs"),
                (223762, "Temperature Celsius", 37.0, 0.5, "°C", "Routine Vital Signs"),
                (220739, "GCS - Eye Opening", 3, 1, None, "Neurological"))
_MIMIC_LABS = ((50912, 1.1, 0.4, "mg/dL"), (50983, 139, 3, "mEq/L"), (50971, 4.1, 0.4, "mEq/L"),
               (51222, 10.5, 1.5, "g/dL"), (51301, 10.0, 3.0, "K/uL"), (51265, 220, 60, "K/uL"),
               (50931, 130, 30, "mg/dL"), (50813, 1.6, 0.6, "mmol/L"))


def write_mimic_iv(folder: PathLike, n_stays: int = 40, layout: str = "nested", seed: int = 0) -> Path:
    """MIMIC-IV 2.x layout: ``hosp/`` and ``icu/`` modules."""
    rng = np.random.default_rng(seed)
    root = Path(folder)
    hosp, icu = root / "hosp", root / "icu"
    subj = np.arange(10000000, 10000000 + n_stays)
    hadm = np.arange(20000000, 20000000 + n_stays)
    stay = np.arange(30000000, 30000000 + n_stays)
    admit = np.array([_BASE + pd.Timedelta(days=int(d)) for d in rng.integers(0, 3000, n_stays)])
    icu_in_h = rng.uniform(2, 30, n_stays)
    los_h = rng.uniform(20, 120, n_stays)
    died = (rng.random(n_stays) < 0.15).astype(int)
    _write(pd.DataFrame({"subject_id": subj, "gender": rng.choice(["F", "M"], n_stays),
                         "anchor_age": rng.integers(20, 90, n_stays), "anchor_year": [a.year for a in admit],
                         "anchor_year_group": rng.choice(["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019"],
                                                         n_stays), "dod": None}), hosp, "patients", layout)
    _write(pd.DataFrame({"subject_id": subj, "hadm_id": hadm, "admittime": [a.strftime("%Y-%m-%d %H:%M:%S") for a in admit],
                         "dischtime": _ts(icu_in_h + los_h + 48, _BASE), "deathtime": None,
                         "admission_type": "EW EMER.", "race": rng.choice(["WHITE", "BLACK/AFRICAN AMERICAN",
                                                                             "HISPANIC/LATINO - PUERTO RICAN",
                                                                             "ASIAN - CHINESE", "UNKNOWN"], n_stays),
                         "hospital_expire_flag": died}), hosp, "admissions", layout)
    intime = [a + pd.Timedelta(hours=float(h)) for a, h in zip(admit, icu_in_h)]
    outtime = [t + pd.Timedelta(hours=float(h)) for t, h in zip(intime, los_h)]
    _write(pd.DataFrame({"subject_id": subj, "hadm_id": hadm, "stay_id": stay,
                         "first_careunit": rng.choice(["Medical Intensive Care Unit (MICU)",
                                                       "Surgical Intensive Care Unit (SICU)"], n_stays),
                         "last_careunit": "Medical Intensive Care Unit (MICU)",
                         "intime": [t.strftime("%Y-%m-%d %H:%M:%S") for t in intime],
                         "outtime": [t.strftime("%Y-%m-%d %H:%M:%S") for t in outtime], "los": los_h / 24}),
           icu, "icustays", layout)
    d_items = [(i, lab, lab[:10], "chartevents", cat, unit, "Numeric") for i, lab, _m, _s, unit, cat in _MIMIC_CHART]
    d_items.append((220046, "Heart rate Alarm - High", "HR Alarm - High", "chartevents", "Alarms", "bpm", "Numeric"))
    d_items.append((226559, "Foley", "Foley", "outputevents", "Output", "mL", "Numeric"))
    d_items.append((225158, "NaCl 0.9%", "NaCl 0.9%", "inputevents", "Fluids/Intake", "mL", "Solution"))
    _write(pd.DataFrame(d_items, columns=["itemid", "label", "abbreviation", "linksto", "category", "unitname",
                                          "param_type"]), icu, "d_items", layout)
    rows = []
    for k in range(n_stays):
        step = 1 if k % 3 else 2
        for h in np.arange(0.0, min(los_h[k], 72), step):
            t = intime[k] + pd.Timedelta(hours=float(h) + rng.uniform(0, 0.2))
            store = t + pd.Timedelta(minutes=float(rng.exponential(25)))
            for item, _lab, mean, sd, unit, _cat in _MIMIC_CHART:
                if rng.random() < 0.08:
                    continue
                v = round(float(rng.normal(mean, sd)), 1 if item == 223762 else 0)
                rows.append((subj[k], hadm[k], stay[k], rng.integers(1, 50), t, store, item, str(v), v, unit, 0))
            if h % 12 == 0:
                rows.append((subj[k], hadm[k], stay[k], 7, t, store, 220046, "120", 120.0, "bpm", 0))
    ce = pd.DataFrame(rows, columns=["subject_id", "hadm_id", "stay_id", "caregiver_id", "charttime", "storetime",
                                     "itemid", "value", "valuenum", "valueuom", "warning"])
    ce["charttime"] = ce["charttime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ce["storetime"] = ce["storetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    _write(ce, icu, "chartevents", layout)
    lab_rows = []
    lid = 1
    for k in range(n_stays):
        for day in range(int(np.ceil((los_h[k] + 24) / 24))):
            t = intime[k] + pd.Timedelta(hours=day * 24 - 6 + rng.uniform(0, 4))
            for item, mean, sd, unit in _MIMIC_LABS:
                if rng.random() < 0.15:
                    continue
                v = round(abs(float(rng.normal(mean, sd))), 1)
                store = t + pd.Timedelta(minutes=float(rng.uniform(30, 180)))
                lab_rows.append((lid, subj[k], hadm[k], lid, item, None, t, store, str(v), v, unit))
                lid += 1
    lab_rows.append((lid, subj[0], None, lid, 50912, None, intime[0], intime[0], "1.0", 1.0, "mg/dL"))
    le = pd.DataFrame(lab_rows, columns=["labevent_id", "subject_id", "hadm_id", "specimen_id", "itemid",
                                         "order_provider_id", "charttime", "storetime", "value", "valuenum",
                                         "valueuom"])
    for col in ("charttime", "storetime"):
        le[col] = pd.to_datetime(le[col]).dt.strftime("%Y-%m-%d %H:%M:%S")
    le["hadm_id"] = le["hadm_id"].astype("Int64")
    le["ref_range_lower"], le["ref_range_upper"], le["flag"], le["priority"], le["comments"] = None, None, None, \
        "ROUTINE", None
    _write(le, hosp, "labevents", layout)
    out_rows, in_rows, proc_rows, dt_rows = [], [], [], []
    for k in range(n_stays):
        for h in range(0, int(min(los_h[k], 48)), 4):
            t = intime[k] + pd.Timedelta(hours=h)
            out_rows.append((subj[k], hadm[k], stay[k], 3, t, t + pd.Timedelta(minutes=20), 226559,
                             float(rng.integers(20, 200)), "ml"))
            in_rows.append((subj[k], hadm[k], stay[k], 4, t, t + pd.Timedelta(hours=1), t + pd.Timedelta(minutes=5),
                            225158, 100.0, "ml", int(rng.integers(1, 1e6)), "FinishedRunning"))
        proc_rows.append((subj[k], hadm[k], stay[k], 5, intime[k], intime[k] + pd.Timedelta(minutes=30), 224275,
                          1.0, "None", "FinishedRunning"))
        dt_rows.append((subj[k], hadm[k], stay[k], 6, intime[k], intime[k] + pd.Timedelta(minutes=10), 224280,
                        intime[k].strftime("%Y-%m-%d %H:%M:%S")))

    def frame(rows, cols, times):
        df = pd.DataFrame(rows, columns=cols)
        for c in times:
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d %H:%M:%S")
        return df

    _write(frame(out_rows, ["subject_id", "hadm_id", "stay_id", "caregiver_id", "charttime", "storetime", "itemid",
                            "value", "valueuom"], ["charttime", "storetime"]), icu, "outputevents", layout)
    _write(frame(in_rows, ["subject_id", "hadm_id", "stay_id", "caregiver_id", "starttime", "endtime", "storetime",
                           "itemid", "amount", "amountuom", "orderid", "statusdescription"],
                 ["starttime", "endtime", "storetime"]), icu, "inputevents", layout)
    _write(frame(proc_rows, ["subject_id", "hadm_id", "stay_id", "caregiver_id", "starttime", "storetime", "itemid",
                             "value", "valueuom", "statusdescription"], ["starttime", "storetime"]),
           icu, "procedureevents", layout)
    _write(frame(dt_rows, ["subject_id", "hadm_id", "stay_id", "caregiver_id", "charttime", "storetime", "itemid",
                           "value"], ["charttime", "storetime"]), icu, "datetimeevents", layout)
    rx, emar, emar_d, dx, px, micro = [], [], [], [], [], []
    emar_id = 1
    for k in range(n_stays):
        for j in range(3):
            t = intime[k] + pd.Timedelta(hours=float(rng.uniform(0, min(los_h[k], 48))))
            poe = f"{subj[k]}-{j + 1}"
            rx.append((subj[k], hadm[k], 1000 * k + j, poe, j + 1, "P123", t, t + pd.Timedelta(days=1), "MAIN",
                       ["Heparin", "Vancomycin", "Furosemide"][j], f"F{j}", None,
                       ["00338004904", "0", "63323026201"][j]))
            for dose in range(2):
                ta = t + pd.Timedelta(hours=6 * dose)
                emar.append((subj[k], hadm[k], f"{subj[k]}-{emar_id}", emar_id, poe if rng.random() < 0.9 else None,
                             1000 * k + j, "P456", ta, ["Heparin", "Vancomycin", "Furosemide"][j],
                             "Administered" if rng.random() < 0.9 else "Not Given", ta,
                             ta + pd.Timedelta(minutes=float(rng.exponential(10)))))
                scanned = rng.random() < 0.8
                emar_d.append((subj[k], f"{subj[k]}-{emar_id}", emar_id, 1.1, "Medication Administration",
                               1000 * k + j, "Product" if scanned else None, None if scanned else "Barcode Damaged"))
                emar_id += 1
        for code, ver in (("A419", 10), ("J9601", 10), ("5849", 9)):
            dx.append((subj[k], hadm[k], len(dx) + 1, code, ver))
        px.append((subj[k], hadm[k], 1, admit[k].strftime("%Y-%m-%d"), "0BH17EZ", 10))
        micro.append((len(micro) + 1, subj[k], hadm[k], intime[k].strftime("%Y-%m-%d 00:00:00"),
                      intime[k].strftime("%Y-%m-%d %H:%M:%S"), "BLOOD CULTURE", "Blood Culture, Routine",
                      (intime[k] + pd.Timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"), None))
    _write(frame(rx, ["subject_id", "hadm_id", "pharmacy_id", "poe_id", "poe_seq", "order_provider_id", "starttime",
                      "stoptime", "drug_type", "drug", "formulary_drug_cd", "gsn", "ndc"], ["starttime", "stoptime"]),
           hosp, "prescriptions", layout)
    _write(frame(emar, ["subject_id", "hadm_id", "emar_id", "emar_seq", "poe_id", "pharmacy_id", "enter_provider_id",
                        "charttime", "medication", "event_txt", "scheduletime", "storetime"],
                 ["charttime", "scheduletime", "storetime"]), hosp, "emar", layout)
    _write(pd.DataFrame(emar_d, columns=["subject_id", "emar_id", "emar_seq", "parent_field_ordinal",
                                         "administration_type", "pharmacy_id", "barcode_type",
                                         "reason_for_no_barcode"]), hosp, "emar_detail", layout)
    _write(pd.DataFrame(dx, columns=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"]), hosp,
           "diagnoses_icd", layout)
    _write(pd.DataFrame(px, columns=["subject_id", "hadm_id", "seq_num", "chartdate", "icd_code", "icd_version"]),
           hosp, "procedures_icd", layout)
    _write(pd.DataFrame(micro, columns=["microevent_id", "subject_id", "hadm_id", "chartdate", "charttime",
                                        "spec_type_desc", "test_name", "storetime", "org_name"]), hosp,
           "microbiologyevents", layout)
    return root


# ---------------------------------------------------------------------------------------------------------
# eICU-CRD
# ---------------------------------------------------------------------------------------------------------
def write_eicu(folder: PathLike, n_hospitals: int = 4, stays_per_hospital: int = 12, layout: str = "nested",
               seed: int = 0) -> Path:
    """eICU-CRD 2.0 layout with the original camel-case table names."""
    rng = np.random.default_rng(seed)
    root = Path(folder)
    n = n_hospitals * stays_per_hospital
    stay = np.arange(141000, 141000 + n)
    hosp = np.repeat(np.arange(1, n_hospitals + 1) * 7, stays_per_hospital)
    los_min = rng.integers(600, 6000, n)
    ages = rng.integers(20, 95, n).astype(object)
    ages[ages.astype(int) > 89] = "> 89"
    status = rng.choice(["Alive", "Expired"], n, p=[0.88, 0.12]).astype(object)
    status[0] = None
    _write(pd.DataFrame({
        "patientunitstayid": stay, "patienthealthsystemstayid": stay + 1, "gender": rng.choice(["Female", "Male"], n),
        "age": ages, "ethnicity": rng.choice(["Caucasian", "African American", "Hispanic", "Asian", "Other/Unknown"],
                                             n),
        "hospitalid": hosp, "wardid": hosp * 10, "apacheadmissiondx": "Sepsis, pulmonary",
        "hospitaladmitoffset": -rng.integers(0, 600, n), "hospitaldischargeyear": rng.choice([2014, 2015], n),
        "hospitaldischargestatus": status, "unittype": rng.choice(["Med-Surg ICU", "MICU", "CCU-CTICU"], n),
        "unitadmittime24": [f"{h:02d}:{m:02d}:00" for h, m in zip(rng.integers(0, 24, n), rng.integers(0, 60, n))],
        "unitvisitnumber": 1, "unitstaytype": "admit", "unitdischargeoffset": los_min,
        "unitdischargestatus": "Alive", "uniquepid": [f"002-{i}" for i in stay],
    }), root, "patient", layout)
    _write(pd.DataFrame({"hospitalid": np.arange(1, n_hospitals + 1) * 7,
                         "numbedscategory": rng.choice(["<100", "100 - 249", "250 - 499", ">= 500"], n_hospitals),
                         "teachingstatus": ["t" if i % 2 else "f" for i in range(n_hospitals)],
                         "region": rng.choice(["Midwest", "South", "West", "Northeast"], n_hospitals)}),
           root, "hospital", layout)
    _write(pd.DataFrame({"apachepatientresultsid": np.arange(n) + 1, "patientunitstayid": stay,
                         "apacheversion": "IVa", "predictedhospitalmortality": np.round(rng.uniform(0.01, 0.6, n), 4)}),
           root, "apachePatientResult", layout)
    vp, va, nc, lab, med, inf, dx, io, na, ncare, resp, tr, ml, ph, adx, note = ([] for _ in range(16))
    for k in range(n):
        h_idx = k // stays_per_hospital
        device = h_idx % 2 == 0
        horizon = min(int(los_min[k]), 72 * 60)
        if device:
            for off in range(0, horizon, 5):
                vp.append((len(vp) + 1, stay[k], off, round(float(rng.normal(37, 0.4)), 1),
                           int(rng.normal(96, 2)), int(rng.normal(88, 14)), int(rng.normal(18, 4)),
                           int(rng.normal(120, 15)), int(rng.normal(62, 9)), int(rng.normal(80, 10))))
        for off in range(0, horizon, 60 if device else 120):
            delay = int(rng.exponential(15 if device else 90))
            for label, name, val in (("Heart Rate", "Heart Rate", int(round(rng.normal(88, 14) / 5) * 5)),
                                     ("Respiratory Rate", "Respiratory Rate", int(rng.normal(18, 4))),
                                     ("O2 Saturation", "O2 Saturation", int(rng.normal(96, 2))),
                                     ("Non-Invasive BP", "Non-Invasive BP Systolic", int(rng.normal(120, 15))),
                                     ("Temperature", "Temperature (C)", round(float(rng.normal(37, 0.4)), 1))):
                nc.append((len(nc) + 1, stay[k], off, off + delay, "Vital Signs", label, name, str(val)))
            if off % 240 == 0:
                nc.append((len(nc) + 1, stay[k], off, off + delay, "Scores", "Glasgow coma score", "GCS Total",
                           str(int(rng.integers(3, 16)))))
                va.append((len(va) + 1, stay[k], off, int(rng.normal(120, 15)), int(rng.normal(62, 9)),
                           int(rng.normal(80, 10))))
        for day in range(int(np.ceil(los_min[k] / 1440))):
            for name, mean, sd, unit in (("creatinine", 1.2, 0.5, "mg/dL"), ("sodium", 139, 3, "mmol/L"),
                                         ("potassium", 4.0, 0.4, "mmol/L"), ("Hgb", 10.5, 1.5, "g/dL"),
                                         ("WBC x 1000", 10, 3, "K/mcL"), ("platelets x 1000", 210, 60, "K/mcL"),
                                         ("glucose", 135, 35, "mg/dL"), ("lactate", 1.6, 0.6, "mmol/L")):
                if rng.random() < 0.2:
                    continue
                off = day * 1440 + int(rng.integers(-120, 300))
                lab.append((len(lab) + 1, stay[k], off, 1, name, round(abs(float(rng.normal(mean, sd))), 2),
                            None, unit, unit, off + int(rng.uniform(30, 200))))
        for j, (drug, hicl) in enumerate((("HEPARIN 5000 UNIT/ML", 2808), ("VANCOMYCIN 1 GM", 4042),
                                          ("FUROSEMIDE 40 MG", None))):
            off = int(rng.integers(0, 600))
            med.append((len(med) + 1, stay[k], off - 5, off, "No", drug, hicl, "1 g", "IV", "Q12H"))
        inf.append((len(inf) + 1, stay[k], 30, "Norepinephrine (mcg/min)", "5", "", "", "", ""))
        dx.append((len(dx) + 1, stay[k], "False", 60, "pulmonary|respiratory failure|acute respiratory failure",
                   "518.81, J96.00" if h_idx % 3 else None, "Primary"))
        io.append((len(io) + 1, stay[k], 120, "flowsheet|Flowsheet Cell Labels|I&O|Output (ml)|Urine|Urine",
                   "Urine", 150.0, "150", 135))
        na.append((len(na) + 1, stay[k], 30, 45, "Pain Score", "Pain Score", "0"))
        ncare.append((len(ncare) + 1, stay[k], 40, 50, "Activity", "Activity", "bedrest"))
        resp.append((len(resp) + 1, stay[k], 60, 70, "Vent Rate", "FiO2", "40"))
        tr.append((len(tr) + 1, stay[k], 100, "pulmonary|ventilation and oxygenation|mechanical ventilation"))
        ml.append((len(ml) + 1, stay[k], 200, "Blood, Venipuncture", "Escherichia coli"))
        ph.append((len(ph) + 1, stay[k], 20, 25, "notes/Progress Notes/Past History/Organ Systems/Cardiovascular",
                   "hypertension requiring treatment"))
        adx.append((len(adx) + 1, stay[k], 10, "admission diagnosis|All Diagnosis|Non-operative|Sepsis, pulmonary",
                    "Sepsis, pulmonary"))
        note.append((len(note) + 1, stay[k], 30, 40, "Admission", "notes/Progress Notes/HPI", "Admitted with sepsis"))
    _write(pd.DataFrame(vp, columns=["vitalperiodicid", "patientunitstayid", "observationoffset", "temperature",
                                     "sao2", "heartrate", "respiration", "systemicsystolic", "systemicdiastolic",
                                     "systemicmean"]), root, "vitalPeriodic", layout)
    _write(pd.DataFrame(va, columns=["vitalaperiodicid", "patientunitstayid", "observationoffset",
                                     "noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"]),
           root, "vitalAperiodic", layout)
    _write(pd.DataFrame(nc, columns=["nursingchartid", "patientunitstayid", "nursingchartoffset",
                                     "nursingchartentryoffset", "nursingchartcelltypecat",
                                     "nursingchartcelltypevallabel", "nursingchartcelltypevalname",
                                     "nursingchartvalue"]), root, "nurseCharting", layout)
    _write(pd.DataFrame(lab, columns=["labid", "patientunitstayid", "labresultoffset", "labtypeid", "labname",
                                      "labresult", "labresulttext", "labmeasurenamesystem",
                                      "labmeasurenameinterface", "labresultrevisedoffset"]), root, "lab", layout)
    _write(pd.DataFrame(med, columns=["medicationid", "patientunitstayid", "drugorderoffset", "drugstartoffset",
                                      "drugordercancelled", "drugname", "drughiclseqno", "dosage", "routeadmin",
                                      "frequency"]), root, "medication", layout)
    _write(pd.DataFrame(inf, columns=["infusiondrugid", "patientunitstayid", "infusionoffset", "drugname",
                                      "drugrate", "infusionrate", "drugamount", "volumeoffluid", "patientweight"]),
           root, "infusionDrug", layout)
    _write(pd.DataFrame(dx, columns=["diagnosisid", "patientunitstayid", "activeupondischarge", "diagnosisoffset",
                                     "diagnosisstring", "icd9code", "diagnosispriority"]), root, "diagnosis", layout)
    _write(pd.DataFrame(io, columns=["intakeoutputid", "patientunitstayid", "intakeoutputoffset", "cellpath",
                                     "celllabel", "cellvaluenumeric", "cellvaluetext", "intakeoutputentryoffset"]),
           root, "intakeOutput", layout)
    _write(pd.DataFrame(na, columns=["nurseassessid", "patientunitstayid", "nurseassessoffset",
                                     "nurseassessentryoffset", "celllabel", "cellattribute", "cellattributevalue"]),
           root, "nurseAssessment", layout)
    _write(pd.DataFrame(ncare, columns=["nursecareid", "patientunitstayid", "nursecareoffset", "nursecareentryoffset",
                                        "celllabel", "cellattribute", "cellattributevalue"]), root, "nurseCare", layout)
    _write(pd.DataFrame(resp, columns=["respchartid", "patientunitstayid", "respchartoffset", "respchartentryoffset",
                                       "respcharttypecat", "respchartvaluelabel", "respchartvalue"]),
           root, "respiratoryCharting", layout)
    _write(pd.DataFrame(tr, columns=["treatmentid", "patientunitstayid", "treatmentoffset", "treatmentstring"]),
           root, "treatment", layout)
    _write(pd.DataFrame(ml, columns=["microlabid", "patientunitstayid", "culturetakenoffset", "culturesite",
                                     "organism"]), root, "microLab", layout)
    _write(pd.DataFrame(ph, columns=["pasthistoryid", "patientunitstayid", "pasthistoryoffset",
                                     "pasthistoryenteredoffset", "pasthistorypath", "pasthistoryvalue"]),
           root, "pastHistory", layout)
    _write(pd.DataFrame(adx, columns=["admissiondxid", "patientunitstayid", "admitdxenteredoffset", "admitdxpath",
                                      "admitdxname"]), root, "admissionDx", layout)
    _write(pd.DataFrame(note, columns=["noteid", "patientunitstayid", "noteoffset", "noteenteredoffset", "notetype",
                                       "notepath", "notetext"]), root, "note", layout)
    return root


# ---------------------------------------------------------------------------------------------------------
# Zigong Fourth People's Hospital ICU database
# ---------------------------------------------------------------------------------------------------------
def write_zigong(folder: PathLike, n_stays: int = 40, encoding: str = "utf-8", seed: int = 0) -> Path:
    """Flat ``dt*.csv`` tables with hour offsets, wide nursing chart and GCS strings."""
    rng = np.random.default_rng(seed)
    root = Path(folder)
    pid = np.arange(1001, 1001 + n_stays).astype(str)
    inp = np.array([f"{800000 + i}" for i in range(n_stays)])
    # about half are admitted to a ward and transferred to an ICU later (times are hours from hospital admission)
    ward = rng.random(n_stays) < 0.5
    icu_in = np.where(ward, np.round(rng.uniform(6, 72, n_stays), 1), 0.0)
    icu_out = np.round(icu_in + rng.uniform(36, 240, n_stays), 1)
    los = np.round(icu_out + rng.uniform(12, 160, n_stays), 1)
    admit = np.where(ward, rng.choice(["Department of respiratory and critical care", "Neurosurgical ward"], n_stays),
                     rng.choice(["ICU", "EICU"], n_stays))
    _write(pd.DataFrame({"PATIENT_ID": pid, "INP_NO": inp, "Age": rng.integers(18, 95, n_stays),
                         "SEX": rng.choice(["Male", "Female"], n_stays), "AdmitDept": admit,
                         "InfectionSite": "Respiratory", "ICU_discharge_time": icu_out,
                         "DISCHARGE_DATE_TIME": los}), root, "dtBaseline", "flat", encoding)
    # deaths in hospital, deaths soon after discharge (discharged when dying) and later deaths
    u = rng.random(n_stays)
    in_hosp, dying, later = u < 0.08, (u >= 0.08) & (u < 0.2), (u >= 0.2) & (u < 0.28)
    death = np.where(in_hosp, los - rng.uniform(0, 6, n_stays),
                     np.where(dying, los + rng.uniform(1, 20, n_stays),
                              np.where(later, los + rng.uniform(100, 2000, n_stays), np.nan)))
    death = np.round(death, 1)
    status = np.where(in_hosp, "Dead", rng.choice(["Recovered", "Cured", "Others", "Uncovered"], n_stays))
    # nursing chart rows carry only the chart date, as an offset from the admission time
    admit_clock = rng.uniform(0, 24, n_stays)
    _write(pd.DataFrame({"PATIENT_ID": pid, "Death_Date": death, "Follow_Vital": rng.choice(["Alive", "Dead", None],
                                                                                            n_stays)}),
           root, "dtOutCome", "flat", encoding)
    eyes = ["4→自动睁眼", "3→呼唤睁眼", "2→刺痛睁眼", "1→不睁眼"]
    rows = []
    for k in range(n_stays):
        for j, h in enumerate(np.arange(icu_in[k], min(icu_out[k], icu_in[k] + 72), 2.0)):
            rows.append({"INP_NO": inp[k],
                         "ChartTime": round(float(np.floor((admit_clock[k] + h) / 24) * 24 - admit_clock[k]), 4),
                         "temperature": round(float(rng.normal(37, 0.5)), 1),
                         "heart_rate": int(round(rng.normal(90, 14) / 5) * 5), "breathing": int(rng.normal(19, 4)),
                         "Blood_oxygen_saturation": int(rng.normal(96, 2)),
                         "Blood_pressure_high": int(rng.normal(125, 18)), "Blood_pressure_low": int(rng.normal(70, 10)),
                         "Blood_sugar": round(float(rng.normal(8, 2)), 1) if j % 3 == 0 else None,
                         "open_one's_eyes": eyes[int(rng.integers(0, 4))] if j % 4 == 0 else None,
                         "motion": "6→遵嘱运动" if j % 4 == 0 else None,
                         "language": "5→回答正确" if j % 4 == 0 else None,
                         "urine_volume": float(rng.integers(30, 200)), "consciousness": "清醒",
                         "Extubation": False, "nursing_desc": "患者安静" if j % 12 == 0 else None})
    _write(pd.DataFrame(rows), root, "dtNursingChart", "flat", encoding)
    lab_rows = []
    for k in range(n_stays):
        for day in range(int(np.ceil(los[k] / 24))):
            t = day * 24 + float(rng.uniform(0, 8))
            for cat, item, mean, sd, unit in (("生化", "肌酐", 90, 30, "umol/L"), ("生化", "钠", 139, 3, "mmol/L"),
                                              ("生化", "钾", 4.0, 0.4, "mmol/L"), ("血常规", "血红蛋白", 105, 15, "g/L"),
                                              ("血常规", "白细胞", 10, 3, "10^9/L"), ("血常规", "血小板", 210, 60, "10^9/L"),
                                              ("生化", "葡萄糖", 7.5, 2, "mmol/L"), ("尿常规", "尿肌酐", 8000, 2000, "umol/L"),
                                              ("血常规", "平均红细胞血红蛋白含量", 30, 2, "pg"),
                                              ("生化", "乳酸脱氢酶", 260, 60, "U/L")):
                if rng.random() < 0.25:
                    continue
                lab_rows.append({"INP_NO": inp[k], "LabTime": round(t, 2), "Category": cat, "Item": item,
                                 "LabValue": str(round(abs(float(rng.normal(mean, sd))), 1)), "Unit": unit, "Ref": ""})
        lab_rows.append({"INP_NO": inp[k], "LabTime": 1.0, "Category": "生化", "Item": "肌酐", "LabValue": ".....",
                         "Unit": "umol/L", "Ref": ""})
    _write(pd.DataFrame(lab_rows), root, "dtLab", "flat", encoding)
    drugs = [{"PATIENT_ID": pid[k], "DrugName": d, "Drug_time": round(float(rng.uniform(0, 48)), 1), "Formula": "1 g"}
             for k in range(n_stays) for d in ("头孢哌酮", "去甲肾上腺素")]
    _write(pd.DataFrame(drugs), root, "dtDrugs", "flat", encoding)
    icd = [{"INP_NO": inp[k], "ICD_Code": c, "ICD_desc": dsc, "Diagnosis_Seq": j + 1, "Status_Discharge": status[k]}
           for k in range(n_stays) for j, (c, dsc) in enumerate((("J18.900", "肺炎"), ("A41.900x001", "脓毒症")))]
    _write(pd.DataFrame(icd), root, "dtICD", "flat", encoding)
    tr = []
    for k in range(n_stays):
        if ward[k]:
            tr.append({"INP_NO": inp[k], "TransferDept": admit[k], "StartTime": 0.0, "StopTime": float(icu_in[k])})
        tr.append({"INP_NO": inp[k], "TransferDept": "ICU" if ward[k] else admit[k], "StartTime": float(icu_in[k]),
                   "StopTime": float(icu_out[k])})
    _write(pd.DataFrame(tr), root, "dtTransfer", "flat", encoding)
    return root


# ---------------------------------------------------------------------------------------------------------
# OMOP CDM 5.4
# ---------------------------------------------------------------------------------------------------------
def write_omop(folder: PathLike, n_visits: int = 40, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(folder)
    person = np.arange(1, n_visits + 1)
    visit = np.arange(500, 500 + n_visits)
    start = pd.DatetimeIndex([pd.Timestamp("2021-01-01") + pd.Timedelta(hours=int(h))
                              for h in rng.integers(0, 20000, n_visits)])
    end = start + pd.to_timedelta(rng.integers(24, 200, n_visits), unit="h")
    site = rng.choice([1, 2, 3], n_visits)
    _write(pd.DataFrame({"person_id": person, "gender_concept_id": rng.choice([8507, 8532], n_visits),
                         "year_of_birth": rng.integers(1930, 2000, n_visits),
                         "race_concept_id": rng.choice([8527, 8516, 8515, 0], n_visits),
                         "ethnicity_concept_id": rng.choice([38003563, 38003564], n_visits)}), root, "person", "flat")
    _write(pd.DataFrame({"visit_occurrence_id": visit, "person_id": person, "visit_concept_id": 32037,
                         "visit_start_date": [s.strftime("%Y-%m-%d") for s in start],
                         "visit_start_datetime": [s.strftime("%Y-%m-%d %H:%M:%S") for s in start],
                         "visit_end_date": [e.strftime("%Y-%m-%d") for e in end],
                         "visit_end_datetime": [e.strftime("%Y-%m-%d %H:%M:%S") for e in end],
                         "care_site_id": site, "discharged_to_concept_id": 0}), root, "visit_occurrence", "flat")
    _write(pd.DataFrame({"care_site_id": [1, 2, 3], "care_site_name": ["ICU A", "ICU B", "ICU C"],
                         "place_of_service_concept_id": 32037}), root, "care_site", "flat")
    dead = person[rng.random(n_visits) < 0.1]
    _write(pd.DataFrame({"person_id": dead, "death_date": [end[p - 1].strftime("%Y-%m-%d") for p in dead]}),
           root, "death", "flat")
    meas = []
    for k in range(n_visits):
        for h in range(0, 48, 2):
            t = start[k] + pd.Timedelta(hours=h)
            for cid, src, mean, sd, unit in ((3027018, "HR", 85, 12, "{beats}/min"), (3024171, "RR", 18, 4, "/min"),
                                             (3016502, "SpO2", 96, 2, "%"), (3004249, "SBP", 120, 15, "mm[Hg]"),
                                             (3020891, "Temp", 37, 0.4, "Cel")):
                meas.append((len(meas) + 1, person[k], cid, t.strftime("%Y-%m-%d"), t.strftime("%Y-%m-%d %H:%M:%S"),
                             round(float(rng.normal(mean, sd)), 1), unit, src, visit[k], 32817))
        for cid, src, mean, sd, unit in ((3016723, "CREAT", 1.1, 0.4, "mg/dL"), (3019550, "NA", 139, 3, "mmol/L"),
                                         (3023103, "K", 4.0, 0.4, "mmol/L"), (3000963, "HGB", 10.5, 1.4, "g/dL")):
            t = start[k] + pd.Timedelta(hours=3)
            meas.append((len(meas) + 1, person[k], cid if rng.random() < 0.85 else 0, t.strftime("%Y-%m-%d"),
                         t.strftime("%Y-%m-%d %H:%M:%S"), round(float(rng.normal(mean, sd)), 2), unit, src, visit[k],
                         32817))
    m = pd.DataFrame(meas, columns=["measurement_id", "person_id", "measurement_concept_id", "measurement_date",
                                    "measurement_datetime", "value_as_number", "unit_source_value",
                                    "measurement_source_value", "visit_occurrence_id", "measurement_type_concept_id"])
    _write(m, root, "measurement", "flat")
    _write(pd.DataFrame({"condition_occurrence_id": np.arange(n_visits) + 1, "person_id": person,
                         "condition_concept_id": rng.choice([132797, 0], n_visits, p=[0.8, 0.2]),
                         "condition_start_date": [s.strftime("%Y-%m-%d") for s in start],
                         "condition_source_value": "A41.9", "visit_occurrence_id": visit}),
           root, "condition_occurrence", "flat")
    _write(pd.DataFrame({"drug_exposure_id": np.arange(n_visits) + 1, "person_id": person,
                         "drug_concept_id": rng.choice([1322184, 0], n_visits, p=[0.7, 0.3]),
                         "drug_exposure_start_date": [s.strftime("%Y-%m-%d") for s in start],
                         "drug_exposure_start_datetime": [(s + pd.Timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
                                                          for s in start],
                         "drug_type_concept_id": 32818, "drug_source_value": "heparin", "visit_occurrence_id": visit}),
           root, "drug_exposure", "flat")
    _write(pd.DataFrame({"concept_id": [3027018, 3024171, 3016502, 3004249, 3020891, 3016723, 3019550, 3023103,
                                        3000963, 132797, 1322184],
                         "concept_name": ["Heart rate", "Respiratory rate", "Oxygen saturation", "Systolic BP",
                                          "Body temperature", "Creatinine", "Sodium", "Potassium", "Hemoglobin",
                                          "Sepsis", "heparin"],
                         "vocabulary_id": ["LOINC"] * 9 + ["SNOMED", "RxNorm"],
                         "concept_code": ["8867-4", "9279-1", "59408-5", "8480-6", "8310-5", "2160-0", "2951-2",
                                          "2823-3", "718-7", "91302008", "5224"],
                         "standard_concept": "S"}), root, "concept", "flat")
    return root


# ---------------------------------------------------------------------------------------------------------
# FHIR R4 (Bulk Data NDJSON)
# ---------------------------------------------------------------------------------------------------------
def write_fhir(folder: PathLike, n_encounters: int = 30, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    patients, encounters, observations, admins, conditions = [], [], [], [], []
    loinc = (("8867-4", "Heart rate", 85, 12, "/min"), ("9279-1", "Respiratory rate", 18, 4, "/min"),
             ("59408-5", "Oxygen saturation in Arterial blood by Pulse oximetry", 96, 2, "%"),
             ("8480-6", "Systolic blood pressure", 120, 15, "mm[Hg]"), ("8310-5", "Body temperature", 37, 0.4, "Cel"),
             ("2160-0", "Creatinine [Mass/volume] in Serum or Plasma", 1.1, 0.4, "mg/dL"))
    for k in range(n_encounters):
        pid, eid = f"p{k}", f"e{k}"
        start = pd.Timestamp("2023-03-01T08:00:00") + pd.Timedelta(hours=int(rng.integers(0, 5000)))
        end = start + pd.Timedelta(hours=int(rng.integers(24, 150)))
        patients.append({"resourceType": "Patient", "id": pid, "gender": str(rng.choice(["female", "male"])),
                         "birthDate": f"{int(rng.integers(1935, 2000))}-05-01",
                         "deceasedBoolean": bool(rng.random() < 0.1)})
        encounters.append({"resourceType": "Encounter", "id": eid, "status": "finished",
                           "class": {"code": "IMP"}, "subject": {"reference": f"Patient/{pid}"},
                           "serviceProvider": {"reference": f"Organization/org{k % 3}"},
                           "period": {"start": start.isoformat() + "Z", "end": end.isoformat() + "Z"}})
        for h in range(0, 48, 2):
            t = start + pd.Timedelta(hours=h)
            for code, display, mean, sd, unit in loinc[:5]:
                observations.append({
                    "resourceType": "Observation", "id": f"o{len(observations)}", "status": "final",
                    "category": [{"coding": [{"code": "vital-signs"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": code, "display": display}]},
                    "subject": {"reference": f"Patient/{pid}"}, "encounter": {"reference": f"Encounter/{eid}"},
                    "effectiveDateTime": t.isoformat() + "Z",
                    "issued": (t + pd.Timedelta(minutes=float(rng.exponential(20)))).isoformat() + "Z",
                    "valueQuantity": {"value": round(float(rng.normal(mean, sd)), 1), "unit": unit,
                                      "system": "http://unitsofmeasure.org", "code": unit},
                    "device": {"reference": "Device/monitor"} if k % 2 == 0 else None,
                    "performer": None if k % 2 == 0 else [{"reference": "Practitioner/n1"}],
                })
        code, display, mean, sd, unit = loinc[5]
        observations.append({"resourceType": "Observation", "id": f"o{len(observations)}", "status": "final",
                             "category": [{"coding": [{"code": "laboratory"}]}],
                             "code": {"coding": [{"system": "http://loinc.org", "code": code, "display": display}]},
                             "subject": {"reference": f"Patient/{pid}"},
                             "effectiveDateTime": (start + pd.Timedelta(hours=2)).isoformat() + "Z",
                             "issued": (start + pd.Timedelta(hours=3)).isoformat() + "Z",
                             "valueQuantity": {"value": round(abs(float(rng.normal(mean, sd))), 2), "unit": unit,
                                               "system": "http://unitsofmeasure.org", "code": unit}})
        admins.append({"resourceType": "MedicationAdministration", "id": f"m{k}", "status": "completed",
                       "medicationCodeableConcept": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                                                                 "code": "5224", "display": "heparin"}]},
                       "subject": {"reference": f"Patient/{pid}"}, "context": {"reference": f"Encounter/{eid}"},
                       "effectiveDateTime": (start + pd.Timedelta(hours=4)).isoformat() + "Z",
                       "request": {"reference": f"MedicationRequest/r{k}"} if rng.random() < 0.8 else None})
        conditions.append({"resourceType": "Condition", "id": f"c{k}",
                           "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "A41.9"}]},
                           "subject": {"reference": f"Patient/{pid}"}, "encounter": {"reference": f"Encounter/{eid}"},
                           "recordedDate": start.isoformat() + "Z"})

    def dump(name, items):
        with open(root / f"{name}.ndjson", "w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps({k: v for k, v in item.items() if v is not None}) + "\n")

    dump("Patient", patients)
    dump("Encounter", encounters)
    dump("Observation", observations)
    dump("MedicationAdministration", admins)
    dump("Condition", conditions)
    return root


# ---------------------------------------------------------------------------------------------------------
# DHIS2 tracker export
# ---------------------------------------------------------------------------------------------------------
def write_dhis2(folder: PathLike, n_events: int = 120, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    events = []
    for k in range(n_events):
        occurred = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.integers(0, 300)))
        created = occurred + pd.Timedelta(hours=float(rng.exponential(30)))
        events.append({
            "event": f"ev{k}", "enrollment": f"en{k // 3}", "trackedEntity": f"te{k // 3}",
            "orgUnit": f"OU{k % 5}", "program": "ANC", "programStage": "visit", "status": "COMPLETED",
            "occurredAt": occurred.strftime("%Y-%m-%dT%H:%M:%S.000"), "createdAt": created.strftime("%Y-%m-%dT%H:%M:%S.000"),
            "updatedAt": (created + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000"),
            "storedBy": f"user{k % 7}",
            "dataValues": [
                {"dataElement": "deHR", "value": str(int(rng.normal(80, 10)))},
                {"dataElement": "deSBP", "value": str(int(rng.normal(118, 14)))},
                {"dataElement": "deHB", "value": str(round(float(rng.normal(11, 1.5)), 1))},
                {"dataElement": "deNote", "value": "routine visit"},
            ],
        })
    (root / "events.json").write_text(json.dumps({"instances": events}), encoding="utf-8")
    meta = {"dataElements": [
        {"id": "deHR", "name": "Heart rate", "valueType": "INTEGER"},
        {"id": "deSBP", "name": "Systolic blood pressure", "valueType": "INTEGER"},
        {"id": "deHB", "name": "Haemoglobin", "valueType": "NUMBER", "code": "718-7"},
        {"id": "deNote", "name": "Visit note", "valueType": "LONG_TEXT"},
    ]}
    (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


WRITERS: Dict[str, Callable[..., Path]] = {
    "mimic-iv": write_mimic_iv, "eicu": write_eicu, "zigong": write_zigong, "omop": write_omop, "fhir": write_fhir,
    "dhis2": write_dhis2,
}


def write_sample(kind: str, folder: PathLike, **kwargs) -> Path:
    """Write a synthetic sample database of the given kind and return its folder."""
    key = {"mimic": "mimic-iv", "mimiciv": "mimic-iv", "mimic4": "mimic-iv"}.get(kind.lower(), kind.lower())
    if key not in WRITERS:
        raise KeyError(f"No sample writer for '{kind}'. Available: {sorted(WRITERS)}")
    return WRITERS[key](folder, **kwargs)
