"""Supplementary Table S48: detection of harmful defect scenarios by instrument (aggregate S33)."""
import pandas as pd
from scipy.stats import beta
import sys
from pathlib import Path
O = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / 'dhm_study')  # aggregate outputs
d = pd.read_csv(f'{O}/part3/tables/S33_defect_harm_and_detection.csv')
inst = {'Audit (47 indicators)': 'detected: Audit (47 indicators)',
        'Conventional checks (completeness, conformance, plausibility)': 'detected: Conventional checks',
        'Missingness checks (core-variable presence)': 'detected: Missingness only'}
def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f'{100*k/n:.1f} ({100*lo:.1f} to {100*hi:.1f})' if n else 'n/a'
rows = []
for scope, g in [('All databases', d)] + [(db, x) for db, x in d.groupby('database', sort=False)]:
    h = g.harmful.astype(bool)
    for name, col in inst.items():
        f = g[col].astype(bool)
        tp, fn, fp, tn = int((f & h).sum()), int((~f & h).sum()), int((f & ~h).sum()), int((~f & ~h).sum())
        rows.append({'Scope': scope, 'Instrument': name, 'Scenarios': len(g), 'Harmful': int(h.sum()),
                     'True positives': tp, 'False negatives': fn, 'False positives': fp, 'True negatives': tn,
                     'Sensitivity, % (95% CI)': cp(tp, tp + fn), 'Specificity, % (95% CI)': cp(tn, tn + fp),
                     'Positive predictive value, % (95% CI)': cp(tp, tp + fp), 'Negative predictive value, % (95% CI)': cp(tn, tn + fn)})
out = pd.DataFrame(rows); out.to_csv('S48_defect_detection_accuracy.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(out.iloc[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]].to_string())
