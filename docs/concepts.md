# Concepts and canonical schema

`dhmaudit` turns every source into the same two tables and then measures them. Nothing downstream of
an adapter knows which database the data came from.

## Encounters

One row per encounter (ICU stay, hospital stay, visit, enrolment). Only `encounter_id` is required.

| Column | Meaning |
|---|---|
| `encounter_id` | unique identifier |
| `site_id` | hospital, facility or organisation unit (default grouping) |
| `patient_id`, `unit_id`, `period` | optional grouping and description |
| `los_h` | length of the encounter in hours |
| `t0_clock_min` | clock time of encounter start in minutes after midnight (for on-the-hour timing) |
| `age`, `sex`, `group` | demographics; `group` is a harmonised population group used for equity indicators |
| `died` | 1 if the encounter ended in death, 0 otherwise, missing if unknown |
| `expected_risk` | externally computed risk of death (for example APACHE), 0 to 1 |

## Events

One row per recorded value. All times are hours since the encounter start.

| Column | Meaning |
|---|---|
| `encounter_id`, `domain` | required; domain is one of vital, lab, medication, med_admin, diagnosis, procedure, fluid, assessment, note, history, microbiology, transfer, careplan, order, other |
| `variable`, `concept` | local label and mapped core concept (27 concepts with LOINC codes) |
| `code`, `code_system` | code and its system (standard systems: LOINC, SNOMED CT, ICD, RxNorm, NDC, ATC, CPT, HCPCS, OMOP, UCUM, OPCS-4, ICHI) |
| `value_num`, `value_text`, `unit`, `unit_std` | value and unit (`unit_std = 1` when the unit is coded in UCUM) |
| `t_event_h` | when the event happened (clinical time) |
| `t_entry_h` | when it was entered, stored, verified or became available |
| `t_update_h` | when it was last updated |
| `time_res_min` | resolution of `t_event_h` in minutes (1 for minute precision, 1440 for dates) |
| `stream` | device, charted, interface, order or unknown |
| `user_id`, `status`, `verified`, `order_ref` | documenting user, status, point-of-care verification (0 or 1), linked order |

Every optional column that is missing simply makes the indicators that depend on it not assessable.

## Grouping

Results are summarised per group of encounters. The default is `site_id`; any encounter columns can be
used, for example `group_by=["site_id", "period"]` to follow sites over time or `["unit_id"]` to compare
units within one hospital.

## Provenance

Every result records the package and catalogue versions, the full configuration, threshold overrides,
profiles and a SHA-256 fingerprint (size, first and last 64 KiB) of every input file, so an audit can be
repeated and checked later.
