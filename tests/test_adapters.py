"""Every adapter reads its native layout (synthetic samples) and produces an audit."""

import numpy as np
import pandas as pd
import pytest

import dhmaudit
from dhmaudit.io import find_table


def _audit(kind, folder, **kwargs):
    src = dhmaudit.open_source(kind, folder, **kwargs)
    return src, dhmaudit.audit(src, bootstrap=0, min_encounters=1)


def _assessable(res, ind):
    return bool(res.indicators.set_index("indicator").loc[ind, "assessable"].all())


def test_find_table_layouts(samples):
    root = samples["mimic-iv"]
    assert find_table([root], "chartevents", subdirs=("", "hosp", "icu")).name == "chartevents.csv"
    assert find_table([root], "labevents", subdirs=("", "hosp", "icu")).parent.name == "labevents.csv"
    assert find_table([samples["eicu"]], "vitalperiodic").name == "vitalPeriodic.csv"
    assert str(find_table([samples["mimic-iv-gz"]], "labevents", subdirs=("hosp",))).endswith(".csv.gz")


@pytest.mark.parametrize("key", ["mimic-iv", "mimic-iv-gz"])
def test_mimic_iv(samples, key):
    src, res = _audit("mimic-iv", samples[key])
    assert res.summary["events_unlinked"] == 0
    tables = res.summary["events_by_table"]
    for t in ("chartevents", "labevents", "emar", "prescriptions", "diagnoses_icd"):
        assert tables.get(t, 0) > 0, t
    for ind in ("CMP01", "CMP02", "TML02", "TML06", "CNT01", "AUT05", "AUT06", "CMP05", "AIR01"):
        assert _assessable(res, ind), ind
    assert not _assessable(res, "AUT01")  # MIMIC-IV does not separate device feeds from charting
    enc = src.encounters()
    assert enc["group"].notna().any() and enc["period"].notna().all()
    assert set(enc["unit_id"].dropna()) <= {"Medical Intensive Care Unit (MICU)", "Surgical Intensive Care Unit (SICU)"}


def test_mimic_alarm_items_not_mapped(samples):
    src = dhmaudit.open_source("mimic-iv", samples["mimic-iv"], tables=["chartevents"])
    src.encounters()
    chunk = pd.concat(list(src.iter_events()))
    alarms = chunk[chunk["variable"] == 220046]
    assert len(alarms) and alarms["concept"].isna().all()
    assert (alarms["domain"].astype(str) == "other").all()


def test_mimic_without_duckdb_falls_back(samples, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "duckdb":
            raise ImportError("no duckdb")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    src = dhmaudit.open_source("mimic-iv", samples["mimic-iv"], tables=["emar"])
    res = dhmaudit.audit(src, bootstrap=0)
    assert not _assessable(res, "AUT05")
    assert _assessable(res, "AUT06")


@pytest.mark.parametrize("key", ["eicu", "eicu-flat"])
def test_eicu(samples, key):
    src, res = _audit("eicu", samples[key])
    assert len(res.groups) >= 2
    assert {"bed_size", "teaching", "region"} <= set(res.groups.columns)
    for ind in ("AUT01", "TML02", "CMP02", "CNT01", "AIR04", "CMP04", "AUT02"):
        assert _assessable(res, ind), ind
    for ind in ("AUT05", "TML07"):
        assert not _assessable(res, ind), ind
    enc = src.encounters()
    assert enc["age"].max() <= 90
    assert enc["expected_risk"].between(0, 1).all()
    # hospitals with monitor feeds score higher on device capture
    aut = res.indicators[res.indicators["indicator"] == "AUT01"].set_index("site_id")["value"]
    assert aut.max() > 0.8 and aut.min() < 0.5


def test_eicu_sampling_and_window(samples):
    src = dhmaudit.open_source("eicu", samples["eicu"], sample_encounters=8, event_window_hours=12, seed=1)
    res = dhmaudit.audit(src, bootstrap=0, min_encounters=1)
    assert res.summary["n_encounters"] == 8
    assert res.summary["source"]["sample_encounters"] == 8


@pytest.mark.parametrize("key", ["zigong", "zigong-gb18030"])
def test_zigong(samples, key):
    src, res = _audit("zigong", samples[key])
    tables = res.summary["events_by_table"]
    assert tables["dtnursingchart"] > 0 and tables["dtlab"] > 0 and tables["dtdrugs"] > 0
    for ind in ("CMP01", "CMP02", "CMP04", "CMP05", "STD02", "AUT02", "CNT04"):
        assert _assessable(res, ind), ind
    # chart times are dates, so hour-level continuity and duplicate checks are not assessable
    for ind in ("TML02", "TML06", "AUT05", "WRK02", "CNT01", "CNT02"):
        assert not _assessable(res, ind), ind
    ind = res.indicators.set_index("indicator")
    assert ind.loc["CMP05", "value"] == pytest.approx(1.0)   # ICD-10 Chinese edition is a standard classification
    assert ind.loc["AUT02", "value"] > 0.1                   # heart rate rounded to 5 in the sample


def test_zigong_gcs_and_chinese_labels(samples):
    src = dhmaudit.open_source("zigong", samples["zigong-gb18030"], tables=["dtnursingchart", "dtlab"])
    src.encounters()
    ev = pd.concat(list(src.iter_events()))
    gcs = ev[ev["concept"] == "gcs_eye"]
    assert len(gcs) and gcs["value_num"].between(1, 4).all()
    labs = ev[ev["domain"].astype(str) == "lab"]
    assert set(labs["concept"].dropna()) >= {"creatinine", "sodium", "haemoglobin"}
    urine_creat = labs[labs["variable"].astype(str).str.contains("尿肌酐")]
    assert urine_creat["concept"].isna().all()
    placeholders = labs[labs["value_num"].isna() & labs["value_text"].isna()]
    assert len(placeholders) > 0


def test_omop(samples):
    src, res = _audit("omop", samples["omop"])
    assert len(res.groups) == 3
    for ind in ("CMP01", "STD02", "CMP05"):
        assert _assessable(res, ind), ind
    assert not _assessable(res, "TML02")


def test_fhir(samples):
    src, res = _audit("fhir", samples["fhir"])
    assert res.summary["events_unlinked"] == 0
    for ind in ("CMP01", "STD02", "AUT01", "TML02", "AUT06"):
        assert _assessable(res, ind), ind
    std = res.indicators.set_index("indicator").loc["STD02", "value"]
    assert float(np.min(std)) > 0.9


def test_dhis2(samples):
    folder = samples["dhis2"]
    src, res = _audit("dhis2", folder, metadata=folder / "metadata.json")
    assert len(res.groups) == 5
    assert _assessable(res, "TML02") or _assessable(res, "CNF03")


def test_canonical_roundtrip(samples, tmp_path):
    src = dhmaudit.open_source("eicu", samples["eicu-flat"])
    a = dhmaudit.audit(src, bootstrap=0, min_encounters=1)
    out = dhmaudit.export_canonical(dhmaudit.open_source("eicu", samples["eicu-flat"]), tmp_path / "canon")
    b = dhmaudit.audit(dhmaudit.open_source("canonical", out), bootstrap=0, min_encounters=1)
    va = a.indicators.set_index(["site_id", "indicator"])["value"]
    vb = b.indicators.set_index(["site_id", "indicator"])["value"]
    pd.testing.assert_series_equal(va.sort_index(), vb.sort_index(), check_exact=False, rtol=1e-9)


def test_generic_adapter_mapping(tmp_path):
    events = pd.DataFrame({
        "visit": [1, 1, 1, 2, 2], "item": ["Pulse", "Resp Rate", "Creatinine", "Pulse", "SpO2"],
        "result": ["88", "18", "1.2", "<40", "97"], "units": ["bpm", "/min", "mg/dL", "bpm", "%"],
        "taken": pd.to_datetime(["2024-01-01 08:00", "2024-01-01 08:00", "2024-01-01 09:00", "2024-01-02 10:00",
                                 "2024-01-02 10:05"]),
        "entered": pd.to_datetime(["2024-01-01 08:20", "2024-01-01 08:20", "2024-01-01 11:00", "2024-01-02 12:30",
                                   "2024-01-02 10:06"]),
    })
    encounters = pd.DataFrame({"visit": [1, 2], "ward": ["W1", "W2"], "admitted": pd.to_datetime(["2024-01-01 07:00",
                                                                                                    "2024-01-02 09:00"]),
                               "discharged": pd.to_datetime(["2024-01-03 07:00", "2024-01-04 09:00"])})
    src = dhmaudit.GenericAdapter(
        events, encounters,
        mapping={"encounter_id": "visit", "variable": "item", "value": "result", "unit": "units",
                 "t_event_h": "taken", "t_entry_h": "entered"},
        encounter_mapping={"encounter_id": "visit", "site_id": "ward", "start": "admitted", "end": "discharged"},
        defaults={"stream": "charted"}, time_unit="datetime",
    )
    ev = pd.concat(list(src.iter_events()))
    assert list(ev["concept"].astype(object)) == ["heart_rate", "resp_rate", "creatinine", "heart_rate", "spo2"]
    assert ev["value_num"].iloc[3] == 40
    assert ev["t_event_h"].iloc[0] == pytest.approx(1.0)
    res = dhmaudit.audit(src, bootstrap=0, min_encounters=1)
    assert len(res.groups) == 2


def test_zigong_encounters_start_at_icu_entry(samples):
    src = dhmaudit.open_source("zigong", samples["zigong"], tables=["dtnursingchart", "dtlab", "dttransfer"])
    enc = src.encounters()
    summary = src.describe()
    assert summary["time_origin"] == "ICU entry"
    counts = summary["anchor_summary"]
    assert counts.get("transfer to an ICU", 0) > 0 and counts.get("admitted to an ICU", 0) > 0
    assert enc["unit_id"].astype(str).str.contains("ICU").all()
    ev = pd.concat(list(src.iter_events()))
    chart = ev[ev["source_table"] == "dtnursingchart"]
    first = chart.groupby("encounter_id")["t_event_h"].min()
    assert ((first <= 1e-6) & (first > -24)).all()      # the chart date of ICU entry starts before entry
    assert (chart["time_res_min"] == 1440).all()        # chart times are dates
    labs = ev[ev["source_table"] == "dtlab"]
    los = enc.set_index("encounter_id")["los_h"].reindex(labs["encounter_id"]).to_numpy()
    assert (labs["t_event_h"].to_numpy() >= -24 - 1e-9).all() and (labs["t_event_h"].to_numpy() <= los + 1 + 1e-9).all()
    hosp = dhmaudit.open_source("zigong", samples["zigong"], anchor="hospital", tables=["dtnursingchart"])
    assert hosp.describe()["time_origin"] == "hospital admission"
    assert (hosp.encounters()["los_h"].to_numpy() >= enc.set_index("encounter_id")["los_h"]
            .reindex(hosp.encounters()["encounter_id"]).to_numpy() - 1e-9).all()


def test_mimic_administrations_and_procedures_carry_local_codes(samples):
    src = dhmaudit.open_source("mimic-iv", samples["mimic-iv"], tables=["inputevents", "procedureevents"])
    src.encounters()
    ev = pd.concat(list(src.iter_events()))
    assert ev["code"].notna().all() and (ev["code_system"] == "local").all()


def test_zigong_outcome_uses_discharge_status(samples):
    src = dhmaudit.open_source("zigong", samples["zigong"], tables=["dtnursingchart"])
    enc = src.encounters()
    assert src.describe()["outcome"].startswith("death at hospital discharge")
    wide = enc["died_within_24h_of_discharge"]
    assert (wide >= enc["died"]).all() and wide.sum() > enc["died"].sum()
    rec = dhmaudit.open_source("zigong", samples["zigong"], outcome="death_record", tables=["dtnursingchart"])
    assert rec.encounters()["died"].sum() == wide.sum()


def test_entries_chosen_from_source_lists_count_as_coded(samples):
    from dhmaudit.schema import CODABLE_DOMAINS, DOMAIN_INDEX
    codable = [DOMAIN_INDEX[d] for d in CODABLE_DOMAINS]
    src = dhmaudit.open_source("zigong", samples["zigong"], tables=["dtlab"])
    src.encounters()
    lab = pd.concat(list(src.iter_events()))
    assert lab["code"].notna().all() and (lab["code_system"] == "local").all()
    src = dhmaudit.open_source("eicu", samples["eicu"], tables=["treatment", "diagnosis"])
    src.encounters()
    ev = pd.concat(list(src.iter_events()))
    assert ev["code"].notna().all()
    assert set(ev["code_system"].dropna()) - {"vendor", "icd9", "icd9cm", "icd10", "icd10cm"} == set()
    src = dhmaudit.open_source("mimic-iv", samples["mimic-iv"], tables=["chartevents"])
    src.encounters()
    ch = pd.concat(list(src.iter_events()))
    rows = ch["domain"].isin(codable)
    assert ch.loc[rows, "code"].notna().all() and ch.loc[~rows, "code"].isna().all()
