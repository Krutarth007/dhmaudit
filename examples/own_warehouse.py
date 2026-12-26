"""Audit an extract from your own data warehouse with a column mapping.

The extract is a long table with one row per recorded value; the encounter table has one row per stay.
"""

import dhmaudit

source = dhmaudit.GenericAdapter(
    events="observations.parquet",
    encounters="stays.csv",
    mapping={
        "encounter_id": "stay_id", "variable": "item", "value": "result", "unit": "unit",
        "t_event_h": "observed_at", "t_entry_h": "filed_at", "user_id": "filed_by",
        "code": "loinc", "domain": "category",
    },
    encounter_mapping={"encounter_id": "stay_id", "site_id": "hospital", "unit_id": "ward",
                       "start": "admitted_at", "end": "discharged_at", "died": "died", "age": "age", "sex": "sex"},
    time_unit="datetime",
    defaults={"stream": "charted", "code_system": "loinc"},
)
result = dhmaudit.audit(source, group_by=["site_id", "unit_id"])
result.save("warehouse_audit", cards=True)
