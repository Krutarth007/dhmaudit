# Getting started

## 1. Install (Windows, macOS or Linux)

```text
cd path\to\dhmaudit                    (the folder that contains pyproject.toml)
py -3.11 -m venv .venv                 (macOS/Linux: python3 -m venv .venv)
.venv\Scripts\activate                 (macOS/Linux: source .venv/bin/activate)
python -m pip install --upgrade pip
python -m pip install -e ".[all,test]"
python -m pytest                       (about one minute; all tests should pass)
```

If PowerShell refuses to run `activate`, use Command Prompt, or call the interpreter directly with
`.venv\Scripts\python.exe -m ...`. If small `.exe` launchers are blocked on your machine, use the
`python -m dhmaudit ...` form shown below; it never needs the `dhmaudit.exe` launcher.

To use the package from Jupyter:

```text
python -m pip install ipykernel
python -m ipykernel install --user --name dhmaudit --display-name "Python (dhmaudit)"
```

## 2. Try it without real data

```text
python -m dhmaudit demo --out demo_out
python -m dhmaudit sample eicu --out sample_eicu
python -m dhmaudit run eicu --root sample_eicu --out sample_eicu_audit --cards
```

Open `demo_out\benchmark.html` and the files in `demo_out\cards` in a browser.

## 3. Check that a real source is read correctly

```text
python -m dhmaudit check eicu --root "D:\data\eicu-2.0"
```

This reads the encounter table and the first chunks of every event table and shows, per table, how
many rows were mapped to core concepts and carry timestamps, and which tables were not found.

## 4. Pilot, then full run

```text
python -m dhmaudit run eicu --root "D:\data\eicu-2.0" --out eicu_pilot --sample-encounters 2000 --cards
python -m dhmaudit run eicu --root "D:\data\eicu-2.0" --out eicu_full --cards --federated --node eicu --verbose
```

Add `--extra-root "D:\parquet\eicu"` when Parquet copies of the tables exist, `--event-window-hours 72`
to ignore events after the first three days while reading, and `--window-hours 24` (default) to set the
observation window used by completeness, continuity and AI-readiness indicators.

## 5. In Python

```python
import dhmaudit

src = dhmaudit.open_source("zigong", r"D:\data\zigong\DataTables")
res = dhmaudit.audit(src, window_hours=24, bootstrap=500)
res.stages
res.profiles[["profile_title", "score", "verdict", "failed_gates"]]
res.indicators.query("not assessable")[["indicator", "reason"]]
res.save("zigong_audit", cards=True)
```

## 6. Re-open saved results

```python
res = dhmaudit.AuditResult.load("eicu_full")
res.card("card_73.html", site_id="73")
res.rescore({"TML02": {"floor": 0.4}}).profiles
```
