# Indicator catalogue (version 2026.3)

Generated with `dhmaudit indicators --format markdown`. Stage 0 marks descriptive indicators that are
reported but not scored. Scores run linearly from 0 at the floor to 1 at the target; for "lower is
better" indicators the floor is the larger value.

Each indicator is computed per encounter and summarised per group as an encounter-weighted mean with a
bootstrap confidence interval, except group-level indicators (CNF05, STD05, TML01, TML05, EQT01 to
EQT03) that are only defined for a group as a whole. The `pooled` column of `indicators.csv` gives the
event-level ratio (numerator over denominator across all events of the group) for ratio indicators.

| ID | Name | Dimension | Stage | Direction | Floor | Target | Definition |
|---|---|---|---:|---|---:|---:|---|
| CMP01 | Core vital signs present | completeness | 2 | higher is better | 0.4 | 1 | Share of core vital signs (heart rate, respiratory rate, SpO2, systolic blood pressure, temperature) recorded at least once in the observation window. |
| CMP02 | Core laboratory tests present | completeness | 2 | higher is better | 0.2 | 0.9 | Share of core laboratory tests (creatinine, sodium, potassium, haemoglobin, white cells, platelets, glucose) resulted at least once in the observation window. |
| CMP03 | Demographics recorded | completeness | 2 | higher is better | 0.8 | 1 | Mean of age recorded and sex recorded. |
| CMP04 | Outcome recorded | completeness | 2 | higher is better | 0.8 | 1 | Share of encounters with a recorded vital status at the end of the encounter. |
| CMP05 | Classified diagnosis present | completeness | 2 | higher is better | 0.5 | 0.98 | Share of encounters with at least one diagnosis coded in a standard classification (ICD, SNOMED CT). |
| CMP06 | Medication record present | completeness | 2 | higher is better | 0.5 | 0.95 | Share of encounters with at least one medication order or administration. |
| CMP07 | Breadth of documented domains | completeness | 2 | higher is better | 0.4 | 0.9 | Share of six key domains (vital signs, laboratory, medication, diagnosis, fluid balance, assessment or notes) documented for the encounter. |
| CNF01 | Numeric values conform | conformance | 2 | higher is better | 0.9 | 1 | Share of measurements of numeric core concepts that carry a parseable numeric value. |
| CNF02 | Timestamps within encounter | conformance | 2 | higher is better | 0.95 | 1 | Share of timed events that fall inside the encounter (with configurable tolerance). |
| CNF03 | Events carry a timestamp | conformance | 2 | higher is better | 0.8 | 1 | Share of events that are expected to be timed (all domains except diagnoses and history) and carry a timestamp. |
| CNF04 | Laboratory units recorded | conformance | 3 | higher is better | 0.7 | 1 | Share of laboratory results that carry a unit. |
| CNF05 | Laboratory units consistent | conformance | 3 | higher is better | 0.8 | 1 | Share of core laboratory results reported in the dominant unit of that test in the group. |
| PLS01 | Values physiologically plausible | plausibility | 2 | higher is better | 0.95 | 1 | Share of numeric core-concept values inside broad physiological limits after unit conversion. |
| PLS02 | Values implausible unless unit differs | plausibility | 3 | lower is better | 0.05 | 0 | Share of values that are implausible in the canonical unit, have no recognised unit, but are plausible in an alternative unit (a unit-mapping defect). |
| PLS03 | Duplicate records | plausibility | 2 | lower is better | 0.05 | 0 | Share of events that exactly duplicate another event (same encounter, variable, time and value). |
| STD01 | Entries coded | standardisation | 3 | higher is better | 0.5 | 1 | Share of diagnosis, laboratory, medication and procedure entries that carry any code. |
| STD02 | Standard terminology used | standardisation | 3 | higher is better | 0.2 | 0.9 | Share of codable entries coded in a standard terminology (LOINC, SNOMED CT, ICD, RxNorm, NDC, ATC, OMOP standard concepts). |
| STD03 | Units in recognised notation | standardisation | 3 | higher is better | 0.7 | 1 | Share of laboratory units that are recognised unit spellings or coded in UCUM. |
| STD04 | Values structured | standardisation | 3 | higher is better | 0.5 | 0.95 | Share of valued entries recorded as numbers, codes or short labels (as chosen from a list) rather than notes or longer free text. |
| STD05 | Local labels per core concept | standardisation | 0 | lower is better | 4 | 1 | Mean number of distinct local variable labels mapped to the same core concept. |
| TML01 | Median documentation delay | timeliness | 0 | lower is better | 120 | 5 | Median time from the clinical event to its entry for staff-documented events. |
| TML02 | Documentation entered late | timeliness | 4 | lower is better | 0.5 | 0.05 | Share of staff-documented events entered more than the late threshold (default 60 min) after the event. |
| TML03 | Retrospective documentation | timeliness | 4 | lower is better | 0.1 | 0 | Share of staff-documented events entered more than 24 h after the event. |
| TML04 | Documentation entered before event | timeliness | 4 | lower is better | 0.1 | 0 | Share of staff-documented events whose entry time precedes the event time. |
| TML05 | Median laboratory result delay | timeliness | 0 | lower is better | 240 | 30 | Median time from specimen or result time to result availability for interfaced laboratory results. |
| TML06 | Slow laboratory results | timeliness | 4 | lower is better | 0.6 | 0.1 | Share of interfaced laboratory results available later than the slow threshold (default 120 min). |
| TML07 | Entries revised after entry | timeliness | 0 | lower is better | 0.2 | 0 | Share of entries updated after first entry. |
| CNT01 | Hourly vital sign coverage | continuity | 4 | higher is better | 0.3 | 0.95 | Mean share of hours in the window in which each core vital sign was recorded. |
| CNT02 | Longest vital sign gap | continuity | 4 | lower is better | 8 | 1 | Longest run of hours in the window without any core vital sign. |
| CNT03 | Vital sign observations per hour | continuity | 0 | higher is better | 1 | 12 | Core vital sign observations per hour in the window. |
| CNT04 | Daily laboratory coverage | continuity | 4 | higher is better | 0.4 | 1 | Share of days in the laboratory window with at least one core laboratory result. |
| AUT01 | Vital signs captured from devices | automation | 4 | higher is better | 0 | 0.8 | Share of vital sign records captured automatically from devices. |
| AUT02 | Terminal digit preference | automation | 4 | lower is better | 0.5 | 0.05 | Excess share of integer vital sign values ending in 0 or 5 (0 = none, 1 = all), a signature of manual transcription. |
| AUT03 | Vital signs timed on the hour | automation | 0 | lower is better | 0.8 | 0.1 | Share of staff-documented core vital signs timed exactly on the hour (clock time), a signature of rounded manual timestamps. |
| AUT04 | Device values re-documented | workforce | 0 | lower is better | 0.8 | 0 | Share of device-captured vital sign hours in which the same vital sign was also documented by staff. |
| AUT05 | Administrations verified by scanning | automation | 4 | higher is better | 0.5 | 0.98 | Share of medication administrations verified at the point of care (barcode scanning). |
| AUT06 | Administrations linked to orders | automation | 4 | higher is better | 0.5 | 0.98 | Share of medication administrations linked to an electronic order. |
| AUT07 | Administration status documented | automation | 4 | higher is better | 0.7 | 1 | Share of medication administrations with a documented status (given, held, refused, ...). |
| AIR01 | Model-ready encounters | ai_readiness | 5 | higher is better | 0.2 | 0.9 | Share of encounters with at least 80% of the model feature set in the window and a recorded outcome. |
| AIR02 | Sub-hourly time resolution | ai_readiness | 5 | higher is better | 0.5 | 1 | Share of events timed to the hour or better. |
| AIR03 | Model features available | ai_readiness | 0 | higher is better | 0.4 | 1 | Mean share of the model feature set recorded in the window. |
| AIR04 | External severity score available | ai_readiness | 0 | higher is better | 0.5 | 1 | Share of encounters with an externally computed risk score. |
| EQT01 | Completeness gap by sex | equity | 5 | lower is better | 0.1 | 0 | Absolute difference between women and men in core data completeness (mean of core vital and core laboratory presence). |
| EQT02 | Completeness gap across population groups | equity | 5 | lower is better | 0.15 | 0 | Largest difference in core data completeness between population groups with enough encounters. |
| EQT03 | Laboratory intensity ratio across groups | equity | 0 | higher is better | 0.5 | 1 | Lowest divided by highest group mean of core laboratory results per patient-day. |
| WRK01 | Staff-documented entries per patient-day | workforce | 0 | lower is better | 2000 | 200 | Events documented by staff per patient-day. |
| WRK02 | Documenting staff per patient-day | workforce | 0 | lower is better | 30 | 5 | Distinct documenting users per patient-day. |


## When an indicator is not assessable

An indicator is not assessable when the source has no data that can support it (for example no entry
timestamps, no device stream or no population group), when its denominator is empty, or when groups are
smaller than `min_group_n` (equity indicators). Not assessable is never scored as zero. Stages and
profiles report the share of evidence that could be assessed, and a profile with less than
`min_assessable_weight` of its weight assessable returns "insufficient evidence".

## Capability indicators

Device capture (AUT01) is reported as not assessable for the whole audit if no encounter in the source
has any device-stream record, because such sources (MIMIC-IV, for example) do not distinguish monitor
feeds from staff charting. Within a source that does record a device stream, a hospital without device
records correctly scores zero.
