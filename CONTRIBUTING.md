# Contributing

Thank you for helping to make data-derived maturity audits better.

## Ways to contribute

* **Adapters** for other databases, EHR extracts or exchange formats (see `docs/extending.md`).
* **Concept synonyms** in more languages, and LOINC codes for local laboratory names.
* **Indicators and profiles** with a clear definition, rationale for thresholds and a defect that should
  move them.
* **Reports and translations** of maturity cards.
* **Bug reports** with a minimal synthetic example (never attach real patient data).

## Development set-up

```text
git clone https://github.com/Krutarth007/dhmaudit
cd dhmaudit
python -m venv .venv
.venv/Scripts/activate          (Windows)   or   source .venv/bin/activate
pip install -e ".[all,test]"
pytest
```

## Rules

* Tests must pass on the oldest and newest supported pandas and numpy.
* New adapters need tests based on a small synthetic copy of the native layout (`dhmaudit/samples.py`).
* Changes to indicator definitions or default thresholds increase `CATALOGUE_VERSION` and are listed in
  `CHANGELOG.md`, so published audits remain reproducible.
* Never commit real patient data, credentials or outputs derived from credentialed databases.
