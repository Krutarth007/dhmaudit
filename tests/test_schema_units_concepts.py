import pandas as pd
import pytest

from dhmaudit import concepts as C
from dhmaudit.schema import (SchemaError, detect_icd_system, first_code, harmonise_group, normalise_code_system,
                             normalise_sex, validate_encounters)
from dhmaudit.units import normalise_unit


@pytest.mark.parametrize("label,expected", [
    ("Heart Rate", "heart_rate"), ("HR", "heart_rate"), ("心率", "heart_rate"), ("Creatinine", "creatinine"),
    ("肌酐", "creatinine"), ("O2 saturation pulseoxymetry", "spo2"), ("Non Invasive Blood Pressure systolic", "sbp"),
    ("Heart rate Alarm - High", None), ("Temperature Site", None),
])
def test_label_matching(label, expected):
    assert C.match_label(label) == expected


def test_lab_concepts_rejected_in_urine_context():
    s = C.match_labels(pd.Series(["肌酐", "尿肌酐", "creatinine"]), context=pd.Series(["生化", "尿常规", "Urine"]))
    assert s.iloc[0] == "creatinine"
    assert pd.isna(s.iloc[1]) and pd.isna(s.iloc[2])


@pytest.mark.parametrize("unit,token", [("mg/dL", "mg/dl"), ("mEq/L", "meq/l"), ("K/uL", "10*3/ul"),
                                        ("°C", "cel"), ("bpm", "/min"), ("mmHg", "mm[hg]"), ("次/分", "/min")])
def test_unit_normalisation(unit, token):
    assert normalise_unit(unit) == token


def test_icd_detection_and_first_code():
    codes = pd.Series(["518.81", "J96.00", "A41.900x001", "V45.81", "hello", None])
    out = detect_icd_system(codes)
    assert list(out[:4]) == ["icd9cm", "icd10", "icd10", "icd9cm"]
    assert out[4] == "local" and pd.isna(out[5])
    assert detect_icd_system(pd.Series(["J18.900"]), chinese_extension=True)[0] == "icd10cn"
    assert first_code(pd.Series(["518.81, J96.00", None]))[0] == "518.81"


def test_code_system_aliases():
    assert normalise_code_system("http://loinc.org") == "loinc"
    assert normalise_code_system("http://snomed.info/sct") == "snomed"
    assert normalise_code_system("http://hl7.org/fhir/sid/icd-10-cm") == "icd10cm"


def test_normalisers():
    assert list(normalise_sex(pd.Series(["Female", "m", "U", None]))[:2]) == ["F", "M"]
    groups = harmonise_group(pd.Series(["WHITE - RUSSIAN", "African American", "HISPANIC/LATINO", "Asian", "UNKNOWN"]))
    assert list(groups[:4]) == ["White", "Black", "Hispanic", "Asian"] and pd.isna(groups[4])


def test_validate_encounters():
    enc = validate_encounters(pd.DataFrame({"encounter_id": [1, 2], "site_id": ["a", "b"]}))
    assert {"los_h", "died", "sex"} <= set(enc.columns)
    with pytest.raises(SchemaError):
        validate_encounters(pd.DataFrame({"encounter_id": [1, 1], "site_id": ["a", "a"]}))
    with pytest.raises(SchemaError):
        validate_encounters(pd.DataFrame({"site_id": ["a"]}))
