# Adapters and data sources

```python
dhmaudit.available_adapters()          # built-in and plug-in adapters
src = dhmaudit.open_source("mimic-iv", folder, sample_encounters=2000)
```

Common options of file-based adapters (`mimic-iv`, `eicu`, `zigong`, `omop`):

| Option | Use |
|---|---|
| `extra_roots` | folders searched first, for example Parquet copies |
| `tables` | event tables to read (`None` = defaults, `"all"` = every supported table) |
| `chunksize` | rows per chunk (lower it on machines with little memory) |
| `event_window_hours`, `pre_window_hours` | drop events outside a window around encounter start while reading |
| `sample_encounters`, `encounter_ids`, `seed` | pilot runs and subsets |
| `encoding` | force a text encoding (detected automatically: UTF-8, UTF-8 with BOM, GB18030, Latin-1) |

## MIMIC-IV (2.x and later)

* Encounters are ICU stays from `icu/icustays`, joined to `hosp/patients` and `hosp/admissions`.
  Age is shifted by the anchor year, `period` is the estimated three-year calendar group and `group`
  is harmonised from `race`.
* ICU tables (`chartevents`, `outputevents`, `inputevents`, `procedureevents`, `datetimeevents`) carry
  `charttime` and `storetime` (documentation latency) and `caregiver_id` (documenters).
* Hospital tables (`labevents`, `microbiologyevents`, `prescriptions`, `emar`) are attached to the ICU
  stay whose window contains the event (24 h before admission to 1 h after discharge by default).
  `diagnoses_icd` is attached to every stay of the admission.
* eMAR barcode verification (AUT05) is derived from `emar_detail.barcode_type` and
  `reason_for_no_barcode` with an out-of-core DuckDB join; without DuckDB the indicator is reported as
  not assessable and the rest of the audit runs normally.
* Alarm items (for example heart rate alarm limits) are never mapped to physiological concepts.
* MIMIC-IV does not separate monitor feeds from staff charting, so AUT01 and AUT04 are not assessable.

## eICU-CRD 2.0

* Encounters are unit stays, sites are hospitals with bed size, teaching status and region.
* `vitalPeriodic` and `vitalAperiodic` are monitor feeds (device stream); `nurseCharting` and other
  flowsheets are staff charting with entry offsets.
* Laboratory results use `labresultrevisedoffset` as availability time; APACHE IVa predicted hospital
  mortality is the external risk score.
* Ages written as `> 89` become 89; discharge year is the `period`.

## Zigong Fourth People's Hospital ICU database

* Encounters are hospital stays (`dtBaseline.INP_NO`); times are hours from admission.
* The wide `dtNursingChart` is converted to long events; GCS strings such as `4→...` are parsed to
  numbers; boolean text flags are ignored when false.
* Laboratory items are matched by Chinese or English name with the category as context, so urine
  creatinine is not taken for serum creatinine; placeholder values such as `.....` are treated as missing.
* `dtDrugs` has no stay identifier and is linked through `PATIENT_ID` (one admission per patient).
* ICD-10 codes of the Chinese clinical edition are recognised as a standard classification.
* There are no entry timestamps or user identifiers, so timeliness and workforce indicators are not
  assessable for this source.

## OMOP CDM

Visits are encounters and care sites are sites. Standard concepts are recognised from
`concept.standard_concept = 'S'`; LOINC-coded measurements are mapped to core concepts. Records with only a
date get a time resolution of one day.

## FHIR R4

Reads Bulk Data NDJSON files or Bundles. `effective[x]` is the event time and `issued` (or optionally
`meta.lastUpdated`) the entry time; observations with a `device` reference are device-captured and those
with a `performer` are staff-charted. Records without an encounter reference can be linked to the
encounter of the same patient by time.

## DHIS2

Reads tracker or event exports (`instances` or `events`). `occurredAt`/`eventDate` is the event time,
`createdAt`/`created` the entry time and `storedBy` the user. Pass a metadata export to name data
elements and identify numeric ones.

## Generic tables and the canonical format

`GenericAdapter` maps any long table (see the README). `export_canonical` writes any source to a
folder of Parquet or CSV files that `CanonicalSource` reads back quickly; other tools can write this
format directly.
