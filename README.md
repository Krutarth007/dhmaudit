# dhmaudit: data-derived digital health maturity audit

**Measure how digitally mature a hospital really is from the data its systems produce, and check
whether those data are fit for a specific use (an AI model, an early warning score, medication
safety, data exchange or a registry) before you rely on them.**

[![PyPI](https://img.shields.io/pypi/v/dhmaudit)](https://pypi.org/project/dhmaudit/)
[![Python](https://img.shields.io/pypi/pyversions/dhmaudit)](https://pypi.org/project/dhmaudit/)
[![tests](https://github.com/Krutarth007/dhmaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/Krutarth007/dhmaudit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
[![Indicator catalogue](https://img.shields.io/badge/indicator%20catalogue-2026.3-informational)](docs/indicators.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25668123.svg)](https://doi.org/10.5281/zenodo.25668123)

```text
pip install "dhmaudit[all]"
dhmaudit demo          # audits a synthetic 12-hospital network and opens the HTML reports
```

Digital health maturity is usually self-reported through questionnaires, vendor checklists and
site visits. These describe which systems are installed, not how care is actually captured.
`dhmaudit` reads the electronic health record (EHR) data directly and reports, with confidence
intervals and an explicit note on missing evidence, whether vital signs come from monitors or are
typed in hours later, whether laboratory units are consistent, whether medications are scanned,
whether standard terminologies are used and whether a model would find the inputs it needs. It runs
on a laptop, where the data are, and shares only aggregates.

This repository holds the software **and** the complete, aggregate-only results of the study that
evaluated it: 263,568 intensive care encounters from MIMIC-IV, eICU-CRD and the Zigong Fourth
People's Hospital database, covering 189 US hospitals and one hospital in China.

**Contents:** [Key findings](#key-findings) · [Quick start](#quick-start) ·
[What it measures](#what-it-measures) · [Use it on your data](#use-it-on-your-data) ·
[Reproduce the study](#reproduce-the-study) · [Repository layout](#repository-layout) ·
[Intended use and limitations](#intended-use-and-limitations) · [How to cite](#how-to-cite)

---

## Key findings

From the accompanying paper, *Reliable measurement is not AI readiness* (22 pre-specified
hypotheses; full results in [`study/`](study/)):

| | Finding |
|---|---|
| **Reliable** | The general maturity score was reliable: split-half reliability 0.993, year-to-year intraclass correlation 0.78 across eICU-CRD hospitals. |
| **Responsive** | It detected a real digital intervention: when MIMIC-IV rolled out barcode-scanned medication administration (2011 to 2013), the share of stays with barcode verification rose by 0.66 (95% CI 0.65 to 0.67), while five pre-specified negative-control indicators moved by at most 0.007. |
| **Interoperability gap** | No hospital was ready for data exchange: standard terminologies coded at most 22% of entries in every database. |
| **Not an AI-readiness gate** | The AI-readiness score did not predict where a transported mortality model would fail: hospital AUROC changed by +0.009 per 0.1 score (95% CI -0.005 to 0.022), and the score identified failing hospitals no better than chance (AUROC 0.48). |
| **A screen, not a certificate** | In controlled defect injection, the audit flagged all 40 defect scenarios that harmed the model, but also 96 of 128 harmless ones (specificity 25%). |
| **What cannot be measured matters** | In the Chinese hospital, 11 of 35 scored indicators, including every timeliness indicator, could not be measured, yet the AI profile rated it ready while the model failed there. A time-resolution gate, tested post hoc, corrects that verdict without changing any US hospital's. |

The practical message: use data-derived maturity to find where to look and to track change over
time, and gate AI deployment on indicator-level checks (standards, input representation, outcome
capture) plus local validation, not on a composite maturity score.

![Maturity landscape of 190 hospitals](study/dhm_study/part1/figures/Fig5_maturity_landscape.png)

*Scores of the 35 scored indicators (columns, by dimension) for each of 190 hospitals (rows), from 0
at the predefined floor to 1 at the target, ordered by general maturity score. Grey cells are
indicators the source cannot support. Notebook Figure 5; Figure 1 of the paper.*

## Quick start

```text
pip install dhmaudit                # core: numpy, pandas, scipy, pyarrow
pip install "dhmaudit[all]"         # adds DuckDB (MIMIC-IV barcode join), PyYAML, orjson
```

Python 3.10 to 3.13 on Windows, macOS or Linux. No GPU, database server or large language model is
needed. If your system blocks the `dhmaudit` launcher, every command also runs as
`python -m dhmaudit ...`.

```python
import dhmaudit

source = dhmaudit.open_source("eicu", "path/to/eicu-collaborative-research-database-2.0")
result = dhmaudit.audit(source, window_hours=24)        # group_by=("site_id",) by default

result.stages                      # cumulative stage per hospital with evidence notes
result.profiles                    # fitness-for-purpose verdicts per hospital and intended use
result.indicators                  # every indicator with value, 95% CI, score, reason if not assessable
result.save("eicu_audit", cards=True)   # CSV tables, provenance JSON, benchmark.html, one card per hospital
```

The same from the command line:

```text
dhmaudit run eicu --root path/to/eicu-2.0 --out eicu_audit --cards
```

No credentialed data yet? Generate a small synthetic database in the native layout and audit it:

```text
dhmaudit sample eicu --out sample_eicu
dhmaudit run eicu --root sample_eicu --out sample_audit
```

## What it measures

**47 transparent indicators in 10 dimensions** (35 scored, 12 descriptive). Every indicator has a
published definition, direction, floor and target (`dhmaudit indicators`); scores run linearly from
0 at the floor to 1 at the target. An indicator that a source cannot support is reported as *not
assessable* with the reason, never as zero.

| Dimension | Indicators | Examples |
|---|---|---|
| Completeness | CMP01 to CMP07 | core vital signs and laboratory tests present, outcomes recorded, classified diagnoses |
| Conformance | CNF01 to CNF05 | numeric values, timestamps inside the encounter, laboratory units recorded and consistent |
| Plausibility | PLS01 to PLS03 | physiological limits after unit conversion, unit-mapping defects, duplicates |
| Standardisation | STD01 to STD05 | coded entries, standard terminologies, recognised units, structured values |
| Timeliness | TML01 to TML07 | documentation delay, late and retrospective charting, laboratory result delay |
| Continuity | CNT01 to CNT04 | hourly vital sign coverage, longest gap, daily laboratory coverage |
| Automation | AUT01 to AUT07 | device capture, terminal digit preference, barcode verification, order linkage |
| AI readiness | AIR01 to AIR04 | model-ready encounters, time resolution, feature availability |
| Equity | EQT01 to EQT03 | completeness gaps by sex and population group, laboratory intensity ratio |
| Workforce | WRK01, WRK02, AUT04 | staff entries and documenters per patient-day, re-documented device values |

**Cumulative maturity stages**, from data captured to AI-ready and equitable, each with an evidence
note. Stages are descriptive summaries, not certifications.

**Fitness-for-purpose verdicts** (ready, conditional, not ready, insufficient evidence) for seven
intended uses. Each profile weights the indicators that matter for that use and adds minimum
requirements (gates):

| Profile | Intended use |
|---|---|
| `general` | benchmarking and monitoring (equal weights) |
| `ai_risk_prediction` | developing, validating or deploying risk prediction models |
| `early_warning` | continuous deterioration monitoring and alerting |
| `medication_safety` | closed-loop medication and pharmacovigilance |
| `interoperability_exchange` | FHIR APIs, common data models, federated networks |
| `quality_registry` | quality indicators, registries and observational research |
| `essential_foundations` | minimum foundations in resource-limited settings |

Thresholds, weights, gates and profiles are configuration, not code, so local clinical, informatics
and patient representatives can set them for their own setting:

```yaml
# audit.yaml, used with: dhmaudit run eicu --root ... --out ... --config audit.yaml
audit:
  window_hours: 24
  group_by: [site_id, period]
indicators:
  TML02: {floor: 0.4, target: 0.02}
profiles:
  sepsis_registry:
    title: Sepsis registry
    weights: {CMP02: 2, CMP05: 2, TML06: 1, PLS01: 1}
    gates: {CMP05: 0.9}
```

Saved results can be re-scored instantly with other thresholds: `result.rescore({...})`.

## Use it on your data

| Adapter | Encounter | Site | Notes |
|---|---|---|---|
| `mimic-iv` | ICU stay | single site (configurable) | `hosp` and `icu` modules; hospital events attached by time; eMAR barcode verification through DuckDB |
| `eicu` | ICU unit stay | hospital (208 sites) | monitor feeds vs nurse charting; entry offsets give documentation latency; APACHE IVa risk; hospital attributes |
| `zigong` | hospital stay | single site | wide nursing chart melted to long form; Chinese labels; UTF-8 or GB18030 |
| `omop` | visit occurrence | care site | standard concepts and LOINC mapping from the `concept` table when present |
| `fhir` | Encounter | service provider | Bulk Data NDJSON or Bundles; Observation, MedicationAdministration, MedicationRequest, Condition, Procedure |
| `dhis2` | enrolment or event | organisation unit | tracker and event exports, old and new API field names |
| `generic` | any | any | map any long-format table with a column mapping |
| `canonical` | any | any | fast interchange format written by `dhmaudit export` |

Tables are found automatically in flat, compressed, folder-per-table and Parquet layouts. For your
own warehouse:

```python
src = dhmaudit.GenericAdapter(
    events="warehouse_extract.parquet", encounters="admissions.csv",
    mapping={"encounter_id": "visit_id", "variable": "item_name", "value": "result", "unit": "units",
             "t_event_h": "observed_at", "t_entry_h": "filed_at", "user_id": "entered_by"},
    encounter_mapping={"encounter_id": "visit_id", "site_id": "ward", "start": "admitted", "end": "discharged",
                       "died": "died_in_hospital"},
    time_unit="datetime", defaults={"stream": "charted"},
)
result = dhmaudit.audit(src)
```

New adapters can be registered by any package through the `dhmaudit.adapters` entry point group
([docs/extending.md](docs/extending.md)).

**Large databases on modest hardware.** `--sample-encounters 2000` gives a first answer in minutes;
`--event-window-hours 72` drops events after the first three days; `--extra-root` reads Parquet
copies first; `dhmaudit check <adapter> --root ...` shows how the tables were mapped.

### Validate indicators by injecting defects

```python
check = dhmaudit.responsiveness(source, defects=["strip_units", "delay_entry", "local_codes",
                                                 dhmaudit.Defect("unverify", rate=0.5, sites=["73"])])
check.summary      # did each target indicator move in the expected direction?
check.matrix       # on-target and off-target responses of every indicator
```

Twenty realistic defects are built in, applied in a single pass over the data.

### Benchmark across organisations without sharing patient data

```text
# at each organisation
dhmaudit run omop --root ./cdm --out local_audit --federated --node hospital_a --min-cell 10
# at the coordinating centre
dhmaudit federate hospital_a/federated_summary.json hospital_b/federated_summary.json --out network
```

Summaries hold group sizes, indicator values with intervals and the sufficient statistics for
between-site variance. Groups and indicators based on fewer than `--min-cell` encounters are
suppressed, and no encounter identifiers leave the organisation.

### Gate an automated pipeline

```text
dhmaudit gate audit_site42 --profile ai_risk_prediction --min-verdict conditional
```

The command exits with status 0 when every selected group meets the required verdict and 1
otherwise. Use it to flag a deployment, data release or interface go-live for review, together
with indicator-level checks and local validation (see the findings above).

### Analyses built in

```python
result.variance                                   # share of variation explained by site (ICC)
result.known_groups("teaching")                   # do teaching hospitals score higher?
result.relate(site_auroc, "auroc", measure="profile:ai_risk_prediction")
result.compare_periods("TML02", "2014", "2015", site_id="73")
result.sensitivity("ai_risk_prediction")          # robustness of scores and ranks to weights
result.quintuple_panel()                          # maturity next to O/E mortality, length of stay, burden, equity
```

## Reproduce the study

Everything behind the paper is in [`study/`](study/): three notebooks, their configuration and
provenance, and every aggregate table, figure and report they produced. Encounter-level files are
not included, as the data use agreements require.

| Notebook | Question | Outputs |
|---|---|---|
| [Part 1](study/DHM_Part1_data_cohorts_landscape.ipynb) | What does each database reveal, and how mature are 190 hospitals? | Figures 1 to 11, Tables S1 to S10 and 1 to 2a, hospital and unit audits, HTML cards |
| [Part 2](study/DHM_Part2_validity_reliability.ipynb) | Is the audit a valid, reliable and responsive measurement? | Figures 12 to 20, Tables S11 to S23, 3 and 4 |
| [Part 3](study/DHM_Part3_clinical_relevance.ipynb) | Does data maturity predict where a clinical prediction model fails? | Figures 21 to 31, Tables S24 to S39 and 5 to 7 |

**Check the notebooks in about five minutes without credentialed data:** set `RUN_MODE = "synthetic"`
in cell 0.2 of each notebook and run them in order. They build synthetic copies of the three
databases in their native layouts and run every analysis end to end. To reproduce the published
results, get credentialed access to the three PhysioNet databases and follow
[study/README.md](study/README.md), which also maps every figure and table of the paper to its file
here.

![AI-readiness score and model performance by hospital](study/dhm_study/part3/figures/Fig23_maturity_and_performance.png)

*The AI-readiness score against hospital AUROC, calibration and observed-to-expected deaths for a
mortality model transported across 108 eICU-CRD hospitals. Notebook Figure 23; Figure 3 of the
paper.*

## Repository layout

```text
dhmaudit/
├── src/dhmaudit/          the package (adapters, indicators, scoring, reports, federated, perturb)
├── tests/                 test suite (pytest)
├── docs/                  concepts, indicator catalogue, scoring, adapters, validation, privacy
├── examples/              runnable scripts: synthetic quick start, own warehouse, deployment gate
├── study/                 the study behind the paper
│   ├── DHM_Part1_data_cohorts_landscape.ipynb
│   ├── DHM_Part2_validity_reliability.ipynb
│   ├── DHM_Part3_clinical_relevance.ipynb
│   ├── dhm_study/         aggregate outputs exactly as the notebooks wrote them (part1, part2, part3)
│   ├── posthoc/           two post hoc analyses computed from the aggregate outputs
│   ├── check_shareable.py checks a folder for encounter-level files before you share it
│   └── requirements.txt   exact versions used for the published run
├── CITATION.cff           citation metadata (GitHub "Cite this repository", Zenodo)
└── pyproject.toml
```

## Intended use and limitations

* `dhmaudit` measures the **EHR-observable layer** of digital maturity. It cannot see governance,
  workforce capability, culture or co-creation, which questionnaires and qualitative methods
  address. Use it alongside them, not instead of them.
* Workforce and equity indicators are EHR proxies, not measures of competence or organisational
  equity.
* A verdict is a **screen**: a flag says where to look, and the absence of flags does not show that
  a site is ready. Validate and recalibrate any prediction model locally, whatever the score.
* Results describe the data you give it. Research extracts may differ from live EHRs because of
  extraction and de-identification.
* `dhmaudit` is research software. It is not a medical device and makes no clinical decisions.

## Privacy and data governance

`dhmaudit` runs where the data are and never sends data anywhere. Reports contain aggregates only;
encounter-level metrics are written locally and can be switched off with `--no-encounter-metrics`.
Credentialed databases such as MIMIC-IV, eICU-CRD and the Zigong ICU database must be used under
their data use agreements; never share encounter-level outputs derived from them. Before you share a
results folder, run `python study/check_shareable.py <folder>`. See [docs/privacy.md](docs/privacy.md).

## Documentation

[Getting started](docs/getting_started.md) · [Concepts and canonical schema](docs/concepts.md) ·
[Indicator catalogue](docs/indicators.md) · [Stages, scoring and profiles](docs/scoring.md) ·
[Adapters](docs/adapters.md) · [Validation](docs/validation.md) ·
[Federated benchmarking](docs/federated.md) · [Use cases](docs/use_cases.md) ·
[Extending](docs/extending.md) · [Privacy and governance](docs/privacy.md) ·
[Changelog](CHANGELOG.md)

## How to cite

If you use `dhmaudit`, its indicator catalogue or the study outputs, please cite both the software
and the paper. GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff). Please
also report the package and catalogue versions recorded in `audit.json`, so that others can
reproduce your audit exactly.

**Software**

> Patel K. dhmaudit: data-derived digital health maturity audit (version 0.1.6). 2026.
> Zenodo. https://doi.org/10.5281/zenodo.25668124

To cite whichever version is newest, use the all-versions DOI
[10.5281/zenodo.25668123](https://doi.org/10.5281/zenodo.25668123); to cite the version used in the
paper, use the version DOI above.

```bibtex
@software{patel_dhmaudit_2026,
  author    = {Patel, Krutarth},
  title     = {dhmaudit: data-derived digital health maturity audit},
  version   = {0.1.6},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25668124},
  url       = {https://github.com/Krutarth007/dhmaudit}
}
```

**Paper**

> Patel K. Reliable measurement is not AI readiness: an open-source audit of data-derived digital
> health maturity in intensive care units of 189 US hospitals and one Chinese hospital. 2026.
> (Manuscript; the full reference will be added on publication.)

```bibtex
@unpublished{patel_reliable_2026,
  author = {Patel, Krutarth},
  title  = {Reliable measurement is not {AI} readiness: an open-source audit of data-derived digital
            health maturity in intensive care units of 189 {US} hospitals and one {Chinese} hospital},
  year   = {2026},
  note   = {Manuscript}
}
```

**Data.** If you reuse the study outputs, please also cite the source databases: MIMIC-IV v2.2
(Johnson et al., *Sci Data* 2023, https://doi.org/10.1038/s41597-022-01899-x; PhysioNet,
https://doi.org/10.13026/6mm1-ek67), eICU-CRD v2.0 (Pollard et al., *Sci Data* 2018,
https://doi.org/10.1038/sdata.2018.178; PhysioNet, https://doi.org/10.13026/C2WM1R) and the Zigong
database v1.1 (Xu et al., *Front Public Health* 2022, https://doi.org/10.3389/fpubh.2022.852410;
PhysioNet, https://doi.org/10.13026/xpt9-z726).

## Contributing

Contributions of adapters, indicators, profiles, concept synonyms in more languages and reports are
welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md).
Indicator changes are versioned in the catalogue so that published results stay reproducible. If you
have run `dhmaudit` on another database or health system, please open an issue: comparisons across
settings are the most useful next step for this work.

## Licence

Code: MIT ([LICENSE](LICENSE)). Study outputs in `study/`: CC BY 4.0 ([study/LICENSE](study/LICENSE)).

## Acknowledgements

The study used MIMIC-IV, eICU-CRD and the Zigong Fourth People's Hospital ICU database, made
available through PhysioNet by the MIT Laboratory for Computational Physiology, the Philips eICU
Research Institute and Zigong Fourth People's Hospital. The author thanks the patients whose
de-identified data make this research possible.
