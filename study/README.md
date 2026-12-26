# The study: reliable measurement is not AI readiness

This folder reproduces the study that evaluated `dhmaudit` as a measure of digital health maturity
and tested whether its scores indicate readiness for clinical AI. It contains the three analysis
notebooks, their configuration and provenance, and every aggregate table, figure and report they
produced. Nothing here was edited after the notebooks wrote it.

**Design in brief.** Retrospective study of 263,568 adult intensive care encounters lasting at
least 4 h: MIMIC-IV v2.2 (one academic hospital, Boston, 72,582 ICU stays, 2008 to 2022), eICU-CRD
v2.0 (188,305 unit stays in 208 US hospitals, 2014 to 2015) and the Zigong Fourth People's Hospital
database v1.1 (2,681 ICU episodes of patients with infection, Sichuan, China, 2019 to 2020).
Hospital-level summaries need at least 50 encounters, giving 189 US hospitals and one Chinese
hospital. Twenty-two hypotheses were fixed in the notebooks before analysis: 12 on measurement
properties (responsiveness to 20 injected defects at three severities, a natural experiment,
reliability, structural, convergent and known-groups validity) and 10 on clinical relevance, using
an in-hospital mortality model developed by internal-external cross-validation across 207 eICU-CRD
hospitals and transported unchanged to MIMIC-IV and Zigong.

**Contents:** [What is here](#what-is-here) · [Find a result from the paper](#find-a-result-from-the-paper) ·
[Reproduce](#reproduce) · [Post hoc analyses](#post-hoc-analyses) ·
[Reproducibility details](#reproducibility-details) · [Notes on the outputs](#notes-on-the-outputs)

## What is here

```text
study/
├── DHM_Part1_data_cohorts_landscape.ipynb   data provenance, cohorts, evidence coverage, maturity landscape
├── DHM_Part2_validity_reliability.ipynb     responsiveness, natural experiment, reliability, validity, robustness
├── DHM_Part3_clinical_relevance.ipynb       prediction model, maturity vs performance, deployment screen, equity
├── dhm_study/                               outputs exactly as written by the notebooks
│   ├── part1/
│   │   ├── figures/        Fig1 to Fig11 (PNG and PDF)
│   │   ├── tables/         S1 to S10, Table1, Table2, Table2a (CSV)
│   │   ├── audits/         hospital- and unit-level audits per database: indicators, dimensions,
│   │   │                   stages, profiles, variance, groups (CSV), audit.json, benchmark.html,
│   │   │                   one maturity card per hospital (HTML)
│   │   ├── network/        the 190-hospital network audit (CSV, audit.json, benchmark.html)
│   │   ├── federated/      aggregate-only federated summaries, one per database
│   │   ├── provenance/     configuration, software environment, Zigong time origin
│   │   ├── key_findings.md, methods_paragraph.txt, manifest.json
│   ├── part2/              figures Fig12 to Fig20, tables S11 to S23, Table3, Table4,
│   │                       handoff/measurement_error.json, provenance, key findings
│   └── part3/              figures Fig21 to Fig31, tables S24 to S39, Table5 to Table7,
│                           handoff/audit cards, provenance, key findings
├── posthoc/                two analyses added after the notebooks were run (see below)
├── check_shareable.py      checks a folder for encounter-level files before sharing
├── requirements.txt        exact versions used for the published run
└── LICENSE                 CC BY 4.0 for the outputs
```

**What is not here, and why.** The notebooks also write encounter-level working files: the cohort
files (`part1/cohorts/`), the validation panel of canonical events (`part1/panel/`),
`encounter_metrics.parquet` in every audit folder, and the caches of Parts 2 and 3
(`part2/cache/`, `part3/cache/`). These are derived from credentialed data and cannot be shared
under the PhysioNet data use agreements, so they are excluded here and ignored by git
(see `.gitignore`). They are needed only to re-run Parts 2 and 3, and the notebooks rebuild them.

## Find a result from the paper

The notebooks number their own figures (Fig1 to Fig31) and tables. The paper uses Figures 1 to 4,
Tables 1 to 5 and Supplementary Figures S1 to S27 and Tables S1 to S49.

**Main figures**

| Paper | File |
|---|---|
| Figure 1. Digital health maturity landscape of 190 hospitals | `dhm_study/part1/figures/Fig5_maturity_landscape` |
| Figure 2. Natural experiment: the MIMIC-IV eMAR roll-out | `dhm_study/part2/figures/Fig15_mimic_emar_natural_experiment` |
| Figure 3. Data maturity and the performance of a transported model | `dhm_study/part3/figures/Fig23_maturity_and_performance` |
| Figure 4. Data defects that harm the model and whether each instrument detects them | `dhm_study/part3/figures/Fig26_defects_harm_detection` |

**Supplementary figures** (all in `dhm_study/part*/figures/`, as `.png` and `.pdf`)

| Paper | Notebook figure | Paper | Notebook figure |
|---|---|---|---|
| S1 | Fig1_cohort_flow | S15 | Fig17_year_to_year_stability |
| S2 | Fig2_mapping_fidelity | S16 | Fig18_structural_validity |
| S3 | Fig3_data_generation_profile | S17 | Fig19_known_groups_convergent |
| S4 | Fig4_evidence_coverage | S18 | Fig20_robustness_multiverse |
| S5 | Fig6_database_positioning | S19 | Fig21_study_design |
| S6 | Fig7_stages | S20 | Fig22_hospital_heterogeneity |
| S7 | Fig8_dimensions | S21 | Fig24_deployment_screen |
| S8 | Fig9_fitness_for_purpose | S22 | Fig25_realtime_gap |
| S9 | Fig10_funnel_plots | S23 | Fig27_mechanism_input_completeness |
| S10 | Fig11_unit_heterogeneity | S24 | Fig28_subgroups |
| S11 | Fig12_responsiveness_matrix | S25 | Fig29_transport |
| S12 | Fig13_dose_response | S26 | Fig30_clinical_utility |
| S13 | Fig14_comparison_conventional_checks | S27 | Fig31_evidence_map |
| S14 | Fig16_reliability_precision | | |

**Main tables**

| Paper | Source |
|---|---|
| Table 1. Data sources, encounters and maturity results by database | `part1/tables/Table1_cohort_characteristics.csv`, with `Table2a_evidence_coverage_summary.csv`, `S8_verdict_counts.csv` and the hospital stages in `part1/network/stages.csv` |
| Table 2. Selected indicators by dimension | `part1/tables/Table2_indicator_values_by_database.csv` (all scored indicators) |
| Table 3. Pre-specified hypotheses and results | `part2/tables/Table3_prespecified_hypotheses.csv` and `part3/tables/Table6_prespecified_hypotheses_part3.csv` |
| Table 4. Performance of the in-hospital mortality model | `part3/tables/Table5_model_performance_across_databases.csv` |
| Table 5. From audit output to decision | narrative table based on the results above; no data file |

**Supplementary tables**

| Paper | File |
|---|---|
| S1 to S39 (including S3b, S3c, S11b, S29b, S30b) | the file with the same number in `dhm_study/part*/tables/`, e.g. S27 is `part3/tables/S27_hospital_performance.csv` |
| S40 | `part1/tables/Table2_indicator_values_by_database.csv` |
| S41 | `part1/tables/Table2a_evidence_coverage_summary.csv` |
| S42 | `part2/tables/Table4_measurement_properties.csv` |
| S43 | `part3/tables/Table7_tripod_ai_crosswalk.csv` |
| S44 | `part2/tables/Table3_prespecified_hypotheses.csv` |
| S45 | `part3/tables/Table6_prespecified_hypotheses_part3.csv` |
| S46 | `part1/tables/Table1_cohort_characteristics.csv` |
| S47 | `part3/tables/Table5_model_performance_across_databases.csv` |
| S48 | `posthoc/S48_defect_detection_accuracy.csv` |
| S49 | `posthoc/S49_gate_sensitivity.csv` |

Each part also writes `key_findings.md` (the headline numbers in plain text) and
`methods_paragraph.txt`.

## Reproduce

### 1. Set up an environment

Windows (Command Prompt), from the repository root:

```text
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r study\requirements.txt
python -m ipykernel install --user --name dhmaudit --display-name "Python (dhmaudit)"
```

macOS or Linux:

```text
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r study/requirements.txt
python -m ipykernel install --user --name dhmaudit --display-name "Python (dhmaudit)"
```

The last line registers the kernel name the notebooks expect, so they open without asking for a
kernel. To work on the package itself, also run `pip install -e ".[all]"` from the repository root.

### 2. Check everything runs, with synthetic data (about five minutes, no data access needed)

```text
cd study
python -m notebook
```

In each notebook, set `RUN_MODE = "synthetic"` in cell 0.2, then run all cells: Part 1, then
Part 2, then Part 3. The notebooks write synthetic copies of the three databases in their native
layouts and run every analysis end to end into `study/dhm_study_synthetic/`, leaving the shipped
results in `study/dhm_study/` untouched. On a two-core machine the three parts took about 1, 2 and
1 minutes. Synthetic results are for checking the code only.

### 3. Reproduce the published results, with credentialed data

1. **Get access.** Complete the PhysioNet credentialing and training, then sign the data use
   agreement for each database:
   [MIMIC-IV v2.2](https://doi.org/10.13026/6mm1-ek67),
   [eICU-CRD v2.0](https://doi.org/10.13026/C2WM1R) and
   [Zigong v1.1](https://doi.org/10.13026/xpt9-z726). Download them to your own machine.
2. **Point the notebooks at the data.** In cell 0.2 of Part 1 and Part 3, set `PATHS` to your
   database folders. `PARQUET_ROOTS` is optional: Parquet copies make MIMIC-IV and eICU-CRD much
   faster; set an entry to `None` if you have none. Keep `RUN_MODE = "full"`.
3. **Run Part 1, Part 2 and Part 3 in order**, starting Jupyter from the `study/` folder so that the
   outputs go to `study/dhm_study/`. Run times on a laptop: Part 1 about 3.5 to 7 hours (one pass per
   database; Zigong minutes, eICU-CRD 2 to 4 h, MIMIC-IV 1.5 to 3 h from CSV), Part 2 about 1 hour,
   Part 3 about 4 hours the first time. Every heavy step is cached, so an interrupted run continues
   where it stopped; set `FORCE_RERUN = True` to recompute.
4. **Compare.** Fixed seeds (2026) and the recorded configuration should give the same results
   with the same software versions; `git diff` on `study/dhm_study/` shows any difference.

Parts 2 and 3 read Part 1's encounter-level working files, so they cannot be re-run from the shared
aggregate outputs alone. Everything that can be recomputed from aggregates, including the
post hoc analyses below, runs from this folder directly.

## Post hoc analyses

Two analyses were added after the notebooks had been run. Both read only aggregate outputs in
`dhm_study/` (found automatically, or pass another folder as the first argument) and write their table
to the current folder:

```text
cd study/posthoc
python defect_accuracy.py      # S48: sensitivity, specificity and predictive values by instrument
python gate_sensitivity2.py    # S49: AI risk prediction verdicts with one added gate
```

`defect_accuracy.py` summarises the 168 defect scenarios of `part3/tables/S33_defect_harm_and_detection.csv`
(40 harmful) with exact 95% confidence intervals, overall and by database. `gate_sensitivity2.py`
first checks that the package's own verdict function (`dhmaudit.scoring.evaluate_profile`)
reproduces all 190 published AI risk prediction verdicts, then adds one gate at a time. Adding a
time-resolution gate (AIR02 score at least 0.5) makes Zigong not ready and changes no US verdict. A
late-documentation gate (TML02 score at least 0.5) reclassifies 56 of 188 eICU-CRD hospitals without
clearly separating those where the model failed, and leaves Zigong ready, because `dhmaudit` 0.1.6
skips a gate whose indicator cannot be assessed.

## Reproducibility details

| Item | Value |
|---|---|
| Package | `dhmaudit` 0.1.6, indicator catalogue 2026.3 |
| Python | 3.11.18 on Windows (14 cores, 31 GB memory) |
| Libraries | numpy 2.4.6, pandas 3.1.1, scipy 1.17.1, pyarrow 26.0.1, duckdb 2.0.1, matplotlib 3.11.2, scikit-learn 1.9.1 |
| Seed | 2026 in every part |
| Bootstrap | 500 replicates for confidence intervals (1,000 for measurement properties) |
| Design settings | 24 h observation window, events read up to 72 h, adults (18 years or older), stays of 4 h or more, at least 50 encounters per hospital and 30 per unit |
| Provenance | `part*/provenance/config.json` and `environment.json`; `audit.json` records versions, configuration, catalogue, profiles and input file fingerprints; `manifest.json` lists every output of a part |

## Notes on the outputs

* **Hospital and unit tables.** Hospital-level analyses use hospitals with at least 50 encounters
  and unit-level analyses units with at least 30. The audit tables also list smaller hospitals and
  units for completeness, and an indicator row can rest on fewer encounters when only some
  encounters are eligible for it (its `n_encounters`). The federated summaries suppress groups and
  indicators with fewer than 10 encounters.
* **Hospital identifiers** are the de-identified eICU-CRD hospital identifiers (`site_id`). They
  cannot be linked to named hospitals or to external maturity ratings.
* **Local paths.** `audit.json` and the notebooks' cell 0.2 record the folders used on the
  author's machine. They are kept as written, as part of the provenance; replace them with your
  own when you run the notebooks.
* **Before sharing your own outputs**, run `python check_shareable.py <your output folder>`. It looks
  only at file and folder names, sizes and CSV header rows, and exits with status 1 if it finds
  encounter-level files or identifier columns.
