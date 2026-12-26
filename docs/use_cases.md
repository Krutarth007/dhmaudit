# Use cases

## Hospital digital governance

Run quarterly with `group_by=["unit_id", "period"]`. Share unit maturity cards with ward leaders, track
the improvement priorities they list and use `compare_periods` to show the effect of a change such as a
new device integration or charting template.

## AI model deployment and monitoring

Before a model goes live at a new site, audit the site's recent data and require at least a
"conditional" verdict on `ai_risk_prediction` (or `early_warning`) with `dhmaudit gate`. After go-live,
rerun monthly and relate maturity to observed model performance with `result.relate`.

## Interface, upgrade and migration assurance

Audit before and after an EHR upgrade, laboratory interface change or migration. Laboratory latency
(TML05, TML06), unit recording and consistency (CNF04, CNF05), standard codes (STD02), duplicates (PLS03)
and timestamps (CNF02, CNF03) reveal silent breakages that dashboards of row counts miss.

## Closed-loop medication

AUT05 to AUT07 measure barcode verification, order linkage and status documentation of administrations,
the core of closed-loop medication administration, per unit and over time.

## Payers, exchanges and FHIR API programmes

Audit FHIR Bulk Data exports received from providers. The `interoperability_exchange` profile highlights
partners that send local codes, missing or non-UCUM units, unstructured values or coarse timestamps.

## Research networks and common data models

Use the OMOP adapter at each partner and combine aggregate summaries to decide which partners are fit
for a study, and which need data work first, without moving records.

## Programme monitoring with DHIS2

Audit tracker exports per organisation unit with the `essential_foundations` profile to find facilities
with incomplete, late or implausible reporting.

## Documentation burden and nursing informatics

WRK01, WRK02, AUT04, TML02 and TML03 describe how much staff document, how many people document per
patient-day, how often device values are re-entered and how often charting is late or retrospective.

## Equity monitoring

EQT01 to EQT03 show whether some patients are documented less completely than others, a precondition for
fair analytics and AI.

## Procurement and vendor evaluation

Audit pilot data from candidate systems or integration partners with the same catalogue and thresholds,
and compare cards side by side.

## Teaching

`SyntheticSource`, `dhmaudit sample` and `dhmaudit perturb` let students see how defects in capture and
integration change data quality, without credentialed data.
