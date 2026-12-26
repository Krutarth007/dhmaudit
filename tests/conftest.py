import pandas as pd
import pytest

import dhmaudit
from dhmaudit.samples import write_sample


@pytest.fixture(scope="session")
def samples(tmp_path_factory):
    root = tmp_path_factory.mktemp("samples")
    return {
        "mimic-iv": write_sample("mimic-iv", root / "mimic", n_stays=24),
        "mimic-iv-gz": write_sample("mimic-iv", root / "mimic_gz", n_stays=12, layout="gz"),
        "eicu": write_sample("eicu", root / "eicu", n_hospitals=3, stays_per_hospital=10),
        "eicu-flat": write_sample("eicu", root / "eicu_flat", n_hospitals=2, stays_per_hospital=6, layout="flat"),
        "zigong": write_sample("zigong", root / "zigong", n_stays=20),
        "zigong-gb18030": write_sample("zigong", root / "zigong_gb", n_stays=10, encoding="gb18030"),
        "omop": write_sample("omop", root / "omop", n_visits=24),
        "fhir": write_sample("fhir", root / "fhir", n_encounters=18),
        "dhis2": write_sample("dhis2", root / "dhis2", n_events=60),
    }


@pytest.fixture(scope="session")
def synthetic_result():
    source = dhmaudit.SyntheticSource(n_sites=8, seed=11, encounters_per_site=(50, 90))
    return source, dhmaudit.audit(source, bootstrap=30)


def tiny_source(events, encounters=None, **kwargs):
    if encounters is None:
        ids = sorted(set(events["encounter_id"]))
        encounters = pd.DataFrame({"encounter_id": ids, "site_id": "A", "los_h": 48.0, "t0_clock_min": 0.0,
                                   "age": 60.0, "sex": "F", "died": 0.0})
    return dhmaudit.FrameSource(events, encounters, **kwargs)
