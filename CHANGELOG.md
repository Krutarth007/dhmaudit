# Changelog

All notable changes are listed here. The indicator catalogue has its own version
(`dhmaudit.CATALOGUE_VERSION`), recorded in every result, so audits run with different
package versions stay comparable.

## 0.1.6 (2026-11-27)

Indicator catalogue 2026.3 (unchanged).

* Laboratory label matching returns to the 0.1.4 rules (exclusion words match anywhere in a label;
  abbreviations match only when they are the whole label). On a real laboratory catalogue the 0.1.5
  rules matched other analytes to haemoglobin and potassium. The exclusion of blood gas values corrected
  to body temperature is kept, as is the 0.1.5 rule for coded entries.

## 0.1.5 (2026-11-27)

Indicator catalogue 2026.3 (unchanged).

* One rule for coded entries in every adapter: an entry is coded when it carries an identifier or a term
  chosen from a list kept by the source system. Newly coded: MIMIC-IV chartevents rows in codable domains
  (item identifier, local), eICU-CRD treatments and diagnoses without an ICD code (pick-list path, vendor)
  and Zigong laboratory results (laboratory catalogue name, local). Medication names without an
  identifier remain uncoded. Standard-terminology and classified-diagnosis indicators are unchanged.
* Laboratory labels: exclusion words match from the start of a word, so "concentration" no longer
  triggers the exclusion for "ratio"; abbreviations given in brackets identify laboratory tests
  ("acidity (pH)"); blood gas values corrected to body temperature are not mapped.

## 0.1.4 (2026-11-27)

Indicator catalogue 2026.3 (unchanged).

* Laboratory label matching (used for sources that name tests in free text, such as Zigong; the
  MIMIC-IV and eICU-CRD adapters map laboratory tests by item identifier and are unaffected):
  * rejects blood gas oximetry fractions (oxygenated, reduced, carboxy- and methaemoglobin),
    saturations and gradients, standard or temperature-corrected quantities, direct and indirect
    bilirubin and platelet haematocrit;
  * no longer rejects laboratory results whose label names the measurement method
    ("creatinine (enzymatic method)"); metadata words (alarm, limit, target, range) still apply;
  * matches "urea", "pH value", "oxygen partial pressure" and "carbon dioxide partial pressure";
  * treats specimen words as whole words, and "joint fluid" rather than "joint" as a specimen, so that
    translated panel names such as "joint test of liver and kidney function" are not rejected.

## 0.1.3 (2026-11-27)

Indicator catalogue 2026.3 (unchanged).

* CNT01 and CNT02 are not assessable for any encounter of a group whose vital signs are mostly timed
  more coarsely than `coarse_time_minutes`; previously only encounters without any vital signs
  remained assessable there and were scored as zero.
* Laboratory label matching also rejects labels containing "mean", "average", "red blood cell", "RBC",
  "content" or "free" (for example red cell indices translated as "mean haemoglobin content of red
  blood cells"). Sources mapped by item identifiers (the MIMIC-IV and eICU-CRD adapters) are unaffected.

## 0.1.2 (2026-11-27)

Indicator catalogue 2026.3.

* Events known only to a coarse interval (time resolution coarser than `coarse_time_minutes`, for
  example dates without a time of day) are placed in windows by the midpoint of their interval and are
  left out of hour-level checks: CNT01 and CNT02 are not assessable for encounters whose vital signs
  are all coarse, and PLS03 counts duplicates only among valued events timed to the hour or better
  (new denominator).
* STD04 counts short text labels of documentation fields (at most `value_label_max_chars`
  characters, as chosen from pick lists) as structured, replacing the per-chunk bounded-list rule of
  0.1.1 so that results no longer depend on how events are split into chunks; notes are free text.
* `infer_time_resolution_by_spacing` infers resolution from the spacing of distinct times within a
  patient, which reveals date-only offsets that carry fractions of an hour.
* Laboratory label matching no longer maps other analytes that contain a concept name (red cell and
  platelet indices, glycated haemoglobin, lactate dehydrogenase, ratios, clearances, excretion) and
  recognises Chinese urea labels.
* Zigong: in-hospital death is taken from the discharge status of the diagnoses (`outcome=
  "discharge_status"`, the default); `died_within_24h_of_discharge` also counts deaths recorded up to
  24 h after discharge. Times are resolved per patient, so date-only nursing chart times are recognised.

## 0.1.1 (2026-11-26)

Indicator catalogue 2026.2.

* AUT07 (administration status) is not assessable when the source has no status field for
  administrations, instead of scoring zero.
* STD04 (values structured) counts text values from a bounded list of a data item (pick lists,
  at most `value_list_max_levels` distinct values) as structured; open text is still unstructured.
* Equity gap intervals (EQT01, EQT02) are bias-adjusted: the largest-minus-smallest gap is
  biased upwards under resampling, which could place the estimate outside its percentile interval.
* New event column `unit_implied` for units fixed by a data dictionary; it is used to interpret
  values for plausibility and never counted as a recorded unit.
* MIMIC-IV: input and procedure events carry their item identifier as a local code, as laboratory
  events already did.
* Zigong: encounters start at ICU entry (admitting ICU department or first transfer to an ICU) by
  default (`anchor="icu"`), with hospital-wide rows kept from 24 h before ICU entry to 1 h after ICU
  discharge; `anchor="hospital"` restores hospital admission as time zero. Bedside glucose is
  interpreted in mmol/L.

## 0.1.0 (2026-11-25)

First public release.

* 47 indicators in 10 dimensions, cumulative maturity stages and 7 fitness-for-purpose profiles.
* Adapters: MIMIC-IV, eICU-CRD, Zigong ICU database, OMOP CDM, FHIR R4, DHIS2, generic tables,
  in-memory frames and a canonical interchange format; plug-in registry via entry points.
* Streaming engine with memory proportional to encounters, not events.
* Bootstrap confidence intervals, variance partitioning, known-groups and outcome association analyses,
  weight sensitivity analysis.
* Defect injection (20 defect types) for indicator validation.
* Aggregate-only federated summaries with small-cell suppression and network benchmarking.
* HTML and Markdown maturity cards, benchmark report, deployment gate for automated pipelines.
* Synthetic multi-site generator and synthetic sample databases in native layouts.
* Catalogue version 2026.1.
