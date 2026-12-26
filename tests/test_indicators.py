"""Indicator values checked against hand calculations on tiny data."""

import numpy as np
import pandas as pd
import pytest

import dhmaudit
from dhmaudit.stats import icc_from_moments, icc_oneway

from conftest import tiny_source


def _value(result, ind, **keys):
    t = result.indicators
    t = t[t["indicator"] == ind]
    for k, v in keys.items():
        t = t[t[k].astype(str) == str(v)]
    assert len(t) == 1
    return float(t["value"].iloc[0])


@pytest.fixture(scope="module")
def tiny():
    rows = []
    # encounter 1: hourly heart rate for 10 h, entries 30 min late except two entered 2 h late
    for h in range(10):
        delay = 2.0 if h in (3, 7) else 0.5
        rows.append(dict(encounter_id=1, domain="vital", variable="HR", concept="heart_rate", value_num=80 + 5 * (h % 3),
                         unit="bpm", t_event_h=float(h), t_entry_h=h + delay, stream="charted", time_res_min=1.0,
                         user_id="u1" if h < 5 else "u2"))
    rows.append(dict(encounter_id=1, domain="vital", variable="HR", concept="heart_rate", value_num=82,
                     t_event_h=200.0, stream="charted", time_res_min=1.0))  # outside the encounter
    # laboratory: plausible creatinine, a unit-mapping defect and a duplicate
    rows.append(dict(encounter_id=1, domain="lab", variable="Creat", concept="creatinine", value_num=1.0, unit="mg/dL",
                     t_event_h=1.0, t_entry_h=2.0, stream="interface", code="2160-0", code_system="loinc"))
    rows.append(dict(encounter_id=1, domain="lab", variable="Creat", concept="creatinine", value_num=88.4,
                     t_event_h=5.0, t_entry_h=9.0, stream="interface", code="X1", code_system="local"))
    rows.append(dict(encounter_id=1, domain="lab", variable="Creat", concept="creatinine", value_num=88.4,
                     t_event_h=5.0, t_entry_h=9.0, stream="interface", code="X1", code_system="local"))
    rows.append(dict(encounter_id=1, domain="diagnosis", variable="Sepsis", code="A41.9", code_system="icd10"))
    # encounter 2: device vitals every 15 min and staff re-documentation every 2 h
    for q in range(0, 24 * 4):
        t = q / 4
        for c, v in (("heart_rate", 91), ("resp_rate", 17), ("spo2", 97), ("sbp", 121), ("temperature", 37.1)):
            rows.append(dict(encounter_id=2, domain="vital", variable=c, concept=c, value_num=v, t_event_h=t,
                             stream="device", time_res_min=1.0))
    for h in range(0, 24, 2):
        rows.append(dict(encounter_id=2, domain="vital", variable="HR", concept="heart_rate", value_num=90,
                         t_event_h=float(h), t_entry_h=h + 0.1, stream="charted", time_res_min=1.0, user_id="u3"))
    rows.append(dict(encounter_id=2, domain="med_admin", variable="heparin", value_text="given", t_event_h=3.0,
                     t_entry_h=3.1, stream="charted", verified=1.0, order_ref="O1", status="done"))
    rows.append(dict(encounter_id=2, domain="med_admin", variable="heparin", value_text="given", t_event_h=9.0,
                     t_entry_h=9.1, stream="charted", verified=0.0, order_ref="__none__", status="done"))
    events = pd.DataFrame(rows)
    enc = pd.DataFrame({"encounter_id": [1, 2], "site_id": ["A", "A"], "los_h": [10.0, 40.0],
                        "t0_clock_min": [0.0, 30.0], "age": [70.0, np.nan], "sex": ["F", None], "died": [0.0, 1.0]})
    return dhmaudit.audit(tiny_source(events, enc), bootstrap=0, min_encounters=1)


def test_completeness_and_continuity(tiny):
    em = tiny.encounter_metrics.set_index("encounter_id")
    assert em.loc[1, "CMP01"] == pytest.approx(0.2)        # 1 of 5 core vitals
    assert em.loc[2, "CMP01"] == pytest.approx(1.0)
    assert em.loc[1, "CNT01"] == pytest.approx(0.2)        # HR covers 10/10 h, others 0
    assert em.loc[2, "CNT01"] == pytest.approx(1.0)
    assert em.loc[1, "CNT02"] == 0                         # no hour without a core vital sign
    assert em.loc[1, "CMP03"] == pytest.approx(1.0)
    assert em.loc[2, "CMP03"] == pytest.approx(0.0)
    assert em.loc[1, "CMP05"] == 1.0 and em.loc[2, "CMP05"] == 0.0


def test_conformance_plausibility(tiny):
    em = tiny.encounter_metrics.set_index("encounter_id")
    timed_1 = 11 + 3                                       # 11 vitals and 3 labs carry times
    assert em.loc[1, "CNF02"] == pytest.approx((timed_1 - 1) / timed_1)
    assert em.loc[1, "PLS02"] == pytest.approx(2 / 14)     # two creatinine values plausible only in umol/L
    assert em.loc[1, "PLS03"] == pytest.approx(1 / timed_1)  # one exact duplicate among the timed, valued events
    assert em.loc[1, "STD02"] == pytest.approx(2 / 4)      # LOINC lab and ICD-10 diagnosis of 4 codable entries
    assert em.loc[1, "CNF04"] == pytest.approx(1 / 3)      # one of three lab results carries a unit


def test_timeliness_and_automation(tiny):
    em = tiny.encounter_metrics.set_index("encounter_id")
    assert em.loc[1, "TML02"] == pytest.approx(2 / 10)     # entries > 60 min late among timed charted entries
    assert em.loc[1, "AUT02"] == pytest.approx((10 / 11 - 0.2) / 0.8)  # 10 of 11 values end in 0 or 5
    assert em.loc[2, "AUT01"] == pytest.approx(96 * 5 / (96 * 5 + 12))
    assert em.loc[2, "AUT04"] == pytest.approx(12 / 120)   # HR re-documented in 12 of 5 x 24 device hours
    assert em.loc[2, "AUT05"] == pytest.approx(0.5)
    assert em.loc[2, "AUT06"] == pytest.approx(0.5)
    assert em.loc[2, "AUT03"] == pytest.approx(0.0)        # 30 min clock offset: device times not on the hour
    assert em.loc[1, "TML06"] == pytest.approx(2 / 3)      # lab results later than 120 min


def test_group_level_values(tiny):
    assert _value(tiny, "TML01") > 0
    assert _value(tiny, "CNF05") == pytest.approx(1.0)
    assert tiny.indicators.set_index("indicator").loc["TML07", "assessable"] == False  # noqa: E712


def test_device_capability_not_assessable_without_device_stream():
    ev = pd.DataFrame({"encounter_id": [1, 1], "domain": "vital", "concept": "heart_rate", "value_num": [80, 81],
                       "t_event_h": [0.0, 1.0], "stream": "charted"})
    res = dhmaudit.audit(tiny_source(ev), bootstrap=0)
    row = res.indicators.set_index("indicator").loc["AUT01"]
    assert not row["assessable"] and "device" in row["reason"]


def test_missing_columns_give_not_assessable():
    ev = pd.DataFrame({"encounter_id": [1, 2], "domain": ["vital", "lab"]})
    res = dhmaudit.audit(tiny_source(ev), bootstrap=0)
    ind = res.indicators.set_index("indicator")
    for i in ("TML02", "AUT05", "CMP01", "CNT01", "PLS01"):
        assert not ind.loc[i, "assessable"], i
    assert res.stages["stage"].iloc[0] >= 1


def test_icc_from_moments_matches_pooled():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(6), [30, 45, 50, 20, 60, 35])
    x = rng.normal(0, 1, g.size) + g * 0.3
    pooled = icc_oneway(x, g)
    frame = pd.DataFrame({"x": x, "g": g}).groupby("g")["x"]
    n, m = frame.size(), frame.mean()
    ss = frame.apply(lambda s: ((s - s.mean()) ** 2).sum())
    fed = icc_from_moments(n, m, ss)
    assert fed["icc"] == pytest.approx(pooled["icc"])
    assert fed["eta2"] == pytest.approx(pooled["eta2"])


def test_overrides_and_rescore(synthetic_result):
    _, res = synthetic_result
    harsh = res.rescore({"CMP01": {"floor": 0.99, "target": 1.0}})
    a = res.indicators.set_index(["site_id", "indicator"])["score"]
    b = harsh.indicators.set_index(["site_id", "indicator"])["score"]
    assert (b.xs("CMP01", level="indicator") <= a.xs("CMP01", level="indicator") + 1e-12).all()
    with pytest.raises(ValueError):
        dhmaudit.with_overrides({"NOPE": {"floor": 1}})
    with pytest.raises(ValueError):
        dhmaudit.with_overrides({"CMP01": {"description": "x"}})


def test_synthetic_recovers_latent_maturity(synthetic_result):
    from scipy import stats as st

    source, res = synthetic_result
    gen = res.measure("profile:general").merge(source.sites(), on="site_id")
    assert st.spearmanr(gen["profile:general"], gen["latent_maturity"])[0] > 0.8


def test_group_by_two_columns():
    source = dhmaudit.SyntheticSource(n_sites=3, seed=2, encounters_per_site=(40, 60))
    res = dhmaudit.audit(source, group_by=["site_id", "period"], bootstrap=10, min_encounters=5)
    assert res.group_cols == ["site_id", "period"]
    assert len(res.groups) == 6
    assert set(res.stages.columns) >= {"site_id", "period", "stage"}


def test_administration_status_needs_a_status_field():
    base = dict(encounter_id=[1, 1, 2, 2], domain="med_admin", variable="drug", t_event_h=[1.0, 2.0, 1.0, 2.0])
    no_field = pd.DataFrame(base)
    row = dhmaudit.audit(tiny_source(no_field), bootstrap=0).indicators.set_index("indicator").loc["AUT07"]
    assert not row["assessable"]
    with_field = pd.DataFrame({**base, "status": ["given", None, "held", "given"]})
    row = dhmaudit.audit(tiny_source(with_field), bootstrap=0).indicators.set_index("indicator").loc["AUT07"]
    assert row["assessable"] and row["value"] == pytest.approx(0.75)


def test_short_label_text_counts_as_structured():
    rows = []
    for k in range(40):
        rows.append(dict(encounter_id=1 + k % 2, domain="assessment", variable="rhythm",
                         value_text=["sinus", "af", "paced"][k % 3], t_event_h=float(k)))
        rows.append(dict(encounter_id=1 + k % 2, domain="assessment", variable="comment",
                         value_text=f"patient settled overnight after a long discussion about plan {k}",
                         t_event_h=float(k)))
    res = dhmaudit.audit(tiny_source(pd.DataFrame(rows)), bootstrap=0, min_encounters=1)
    assert _value(res, "STD04", site_id="A") == pytest.approx(0.5)


def test_implied_unit_interprets_values_but_is_not_a_recorded_unit():
    ev = pd.DataFrame({"encounter_id": [1, 1, 2, 2], "domain": "lab", "variable": "bedside glucose",
                       "concept": "glucose", "value_num": [5.6, 7.2, 6.1, 9.8], "unit_implied": "mmol/L",
                       "t_event_h": [1.0, 2.0, 1.0, 2.0], "stream": "charted"})
    res = dhmaudit.audit(tiny_source(ev), bootstrap=0, min_encounters=1)
    assert _value(res, "PLS01", site_id="A") == pytest.approx(1.0)
    assert _value(res, "PLS02", site_id="A") == pytest.approx(0.0)
    assert _value(res, "CNF04", site_id="A") == pytest.approx(0.0)


def test_equity_gap_interval_contains_the_estimate():
    from dhmaudit.indicators import _gap_with_ci
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.9, 3000).astype(float)
    labels = rng.choice(list("ABCDEFG"), 3000, p=[0.7, 0.1, 0.06, 0.05, 0.04, 0.03, 0.02])
    cfg = dhmaudit.AuditConfig(bootstrap=300, min_group_n=30)
    gap, lo, hi = _gap_with_ci(y, labels, None, cfg, np.random.default_rng(1), 0.025)
    assert 0.0 <= lo <= gap <= hi


def test_coarse_times_are_placed_by_midpoint_and_skip_hourly_checks():
    rows = []
    for enc in (1, 2):
        for h in range(0, 24, 2):          # charted every 2 h but recorded only by date (offset -6 h)
            for concept in ("heart_rate", "resp_rate", "spo2", "sbp", "temperature"):
                rows.append(dict(encounter_id=enc, domain="vital", variable=concept, concept=concept,
                                 value_num={"heart_rate": 80, "resp_rate": 18, "spo2": 97, "sbp": 120,
                                            "temperature": 37.0}[concept],
                                 t_event_h=-6.0 if h < 6 else 18.0, time_res_min=1440.0))
    ev = pd.DataFrame(rows)
    enc = pd.DataFrame({"encounter_id": [1, 2], "site_id": "A", "los_h": 48.0})
    res = dhmaudit.audit(tiny_source(ev, enc), bootstrap=0, min_encounters=1)
    ind = res.indicators.set_index("indicator")
    assert _value(res, "CMP01", site_id="A") == pytest.approx(1.0)
    assert not ind.loc["CNT01", "assessable"] and not ind.loc["CNT02", "assessable"]
    assert not ind.loc["PLS03", "assessable"]
    assert _value(res, "AIR02", site_id="A") == pytest.approx(0.0)


def test_lab_labels_for_other_analytes_are_not_mapped():
    from dhmaudit.concepts import match_label
    assert match_label("Lactate Dehydrogenase (LD)") is None
    assert match_label("Mean corpuscular hemoglobin") is None
    assert match_label("Mean platelet volume") is None
    assert match_label("平均红细胞血红蛋白含量") is None
    assert match_label("血尿素氮") == "bun"
    assert match_label("Platelet Count") == "platelets"
    assert match_label("Mean hemoglobin content of red blood cells") is None
    assert match_label("Hemoglobin") == "haemoglobin"


def test_spacing_reveals_date_only_offsets():
    from dhmaudit.io import infer_time_resolution, infer_time_resolution_by_spacing
    rng = np.random.default_rng(0)
    groups, times = [], []
    for g in range(30):
        frac = rng.uniform(0, 24)
        for day in range(4):
            for _ in range(5):
                groups.append(g)
                times.append(round(day * 24 - frac, 4))
    assert infer_time_resolution(pd.Series(times)) < 60
    assert infer_time_resolution_by_spacing(times, groups) == 1440


def test_numbers_typed_as_text_are_not_labels():
    rows = [dict(encounter_id=1, domain="assessment", variable="x", value_text=t, t_event_h=float(k))
            for k, t in enumerate(["80", "92.5", "Normal", "4\u2192\u81ea\u52a8\u7741\u773c"])]
    res = dhmaudit.audit(tiny_source(pd.DataFrame(rows)), bootstrap=0, min_encounters=1)
    assert _value(res, "STD04", site_id="A") == pytest.approx(0.5)


def test_hourly_continuity_not_assessable_when_a_group_times_vitals_by_date():
    rows = []
    for enc in (1, 2, 3):
        for concept, v in (("heart_rate", 80), ("resp_rate", 18), ("spo2", 97), ("sbp", 120), ("temperature", 37.0)):
            rows.append(dict(encounter_id=enc, domain="vital", variable=concept, concept=concept, value_num=v,
                             t_event_h=-6.0, time_res_min=1440.0))
    rows.append(dict(encounter_id=4, domain="lab", variable="k", concept="potassium", value_num=4.0, t_event_h=2.0,
                     time_res_min=1.0))                      # encounter 4 has no vital signs at all
    enc = pd.DataFrame({"encounter_id": [1, 2, 3, 4], "site_id": "A", "los_h": 48.0})
    res = dhmaudit.audit(tiny_source(pd.DataFrame(rows), enc), bootstrap=0, min_encounters=1)
    ind = res.indicators.set_index("indicator")
    assert not ind.loc["CNT01", "assessable"] and not ind.loc["CNT02", "assessable"]


def test_zigong_style_laboratory_labels():
    from dhmaudit.concepts import match_labels
    labels = pd.Series(["Hemoglobin (Hgb)", "Oxygenated hemoglobin (fo2hb)", "Reduced hemoglobin (fhhb)",
                        "Total hemoglobin (THB)", "Platelet (PLT)", "Platelet hematocrit (PCT)",
                        "Total bilirubin (TBIL)", "Direct bilirubin (DBIL)", "Standard bicarbonate (hco3std)",
                        "Measured bicarbonate (hco3act)", "Creatinine (enzymatic method)", "Urea (UREA)",
                        "Oxygen partial pressure (PO2)", "Creatinine (Cr)"])
    context = pd.Series(["Blood analysis (five categories)", "Blood gas analysis combination",
                         "Blood gas analysis combination", "Blood gas analysis combination",
                         "Blood analysis (five categories)", "Blood analysis (five categories)", "Liver function 1",
                         "Liver function 1", "Blood gas analysis combination", "Blood gas analysis combination",
                         "Joint test of liver and kidney function", "Renal function", "Blood gas analysis combination",
                         "Urine routine"])
    lab_keys = [c.key for c in dhmaudit.concepts.CONCEPTS if c.domain == "lab"]
    got = [x if isinstance(x, str) else None for x in match_labels(labels, context=context, allowed=lab_keys)]
    assert got == ["haemoglobin", None, None, "haemoglobin", "platelets", None, "bilirubin", None, None,
                   "bicarbonate", "creatinine", "bun", "pao2", None]


def test_temperature_corrected_blood_gases_are_not_mapped():
    from dhmaudit.concepts import CONCEPTS, match_labels
    labels = pd.Series(["Arterial oxygen partial pressure at body temperature (PO2 (T))",
                        "Partial pressure of carbon dioxide at patient's body temperature (PCO2 (T))",
                        "Arterial oxygen partial pressure (PO2)", "Arterial partial pressure of carbon dioxide (PCO2)",
                        "Procalcitonin (PCT)", "Potassium (k)", "Sodium (NA)", "Chloride ion (Cl -)"])
    got = match_labels(labels, context=pd.Series(["EICU blood gas analysis"] * len(labels)),
                       allowed=[c.key for c in CONCEPTS if c.domain == "lab"])
    expected = [None, None, "pao2", "paco2", None, "potassium", "sodium", "chloride"]
    assert [None if pd.isna(g) else g for g in got] == expected
