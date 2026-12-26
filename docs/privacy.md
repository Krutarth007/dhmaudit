# Privacy and governance

* The audit runs where the data are and makes no network connections.
* Outputs are aggregates, except `encounter_metrics.parquet`, which holds one row of indicator values per
  encounter for local analysis. Disable it with `--no-encounter-metrics` or `save(encounter_metrics=False)`.
* Federated summaries suppress groups and indicators based on fewer than `min_cell` encounters and
  contain no identifiers. Review them before sharing.
* Reports describe data capture and processes, not the quality of care or the performance of individual
  staff. User identifiers are only counted, never reported.
* Credentialed research databases (MIMIC-IV, eICU-CRD, Zigong ICU database) must be used under their
  data use agreements. Do not publish or share encounter-level outputs derived from them.
* The synthetic generators (`SyntheticSource`, `dhmaudit.samples`) produce random data that imitate
  database structure only.
