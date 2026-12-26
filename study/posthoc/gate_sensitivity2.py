"""Post hoc sensitivity analysis of the AI risk prediction profile, using the package's own
verdict function (dhmaudit.scoring.evaluate_profile) on hospital-level aggregate indicator scores.
Reads aggregate outputs only (no encounter-level files)."""
import dataclasses, numpy as np, pandas as pd, scipy.optimize as spo, scipy.stats as sps
from scipy.special import expit
from scipy.stats.contingency import odds_ratio
from dhmaudit.profiles import BUILTIN_PROFILES
from dhmaudit.scoring import evaluate_profile
import sys
from pathlib import Path
O = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / 'dhm_study')  # aggregate outputs
ind = pd.read_csv(f'{O}/part1/network/indicators.csv')
prof = pd.read_csv(f'{O}/part1/network/profiles.csv')
perf = pd.read_csv(f'{O}/part3/tables/S27_hospital_performance.csv')

def reml(y, v):
    y = np.asarray(y, float); v = np.asarray(v, float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0); y, v = y[ok], v[ok]
    def nll(t2):
        w = 1 / (v + t2); b = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + t2)) + np.log(np.sum(w)) + np.sum(w * (y - b) ** 2))
    r = spo.minimize_scalar(nll, bounds=(0, max(10 * np.var(y), 1e-6)), method='bounded', options={'xatol': 1e-10})
    t2 = float(r.x) if nll(r.x) < nll(0.0) else 0.0
    w = 1 / (v + t2); b = np.sum(w * y) / np.sum(w)
    return ok, b, t2, y, v

hm = perf[perf.model == 'hgb_rt'].copy()
ok, b, t2, y, v = reml(hm.logit_auroc, hm.logit_auroc_se ** 2)
hm.loc[ok, 'auroc_eb'] = expit(b + t2 / (t2 + v) * (y - b)); pooled = expit(b)
ok2, b2, t22, y2, v2 = reml(hm.ln_oe, hm.ln_oe_se ** 2)
hm.loc[ok2, 'oe_eb'] = np.exp(b2 + t22 / (t22 + v2) * (y2 - b2))
hm['fail'] = ((hm.auroc_eb < pooled - 0.03) | (hm.oe_eb < 0.80) | (hm.oe_eb > 1.25)).where(hm.auroc_eb.notna())
hm = hm.dropna(subset=['fail']); hm['fail'] = hm.fail.astype(bool); hm['site_id'] = hm.site_id.astype(str)
print('analysed hospitals', len(hm), 'failures', int(hm.fail.sum()))

n = ind[(ind.indicator == 'CMP01')].set_index(['node', 'site_id']).n_encounters
sites = [(nd, s) for nd, s in n.index if n[(nd, s)] >= 50]
scores = {k: dict(g[['indicator', 'score']].values) for k, g in ind.groupby(['node', 'site_id'])}
base = BUILTIN_PROFILES['ai_risk_prediction']
orig = prof[prof.profile == 'ai_risk_prediction'].set_index(['node', 'site_id']).verdict

# 1. the package's function reproduces the reported verdicts
rep = {k: evaluate_profile(scores[k], base)['verdict'] for k in sites}
mism = [k for k in sites if rep[k] != orig.get(k)]
print('sites', len(sites), 'verdict mismatches vs reported', len(mism))

scen = [('As published (no added gate)', {}),
        ('Add time-resolution gate (AIR02 score at least 0.5)', {'AIR02': 0.5}),
        ('Add late-documentation gate (TML02 score at least 0.5)', {'TML02': 0.5}),
        ('Add late-documentation gate (TML02 score at least 0.3)', {'TML02': 0.3})]
rows = []
for label, extra in scen:
    p = dataclasses.replace(base, gates={**base.gates, **extra})
    ver = {k: evaluate_profile(scores[k], p)['verdict'] for k in sites}
    eic = pd.Series({k[1]: v for k, v in ver.items() if k[0] == 'eICU-CRD'})
    eic.index = eic.index.astype(str)
    changed = sum(ver[k] != rep[k] for k in sites if k[0] == 'eICU-CRD')
    d = hm.assign(v=hm.site_id.map(eic))
    nr = d.v == 'not ready'
    t = np.array([[(nr & d.fail).sum(), (nr & ~d.fail).sum()], [(~nr & d.fail).sum(), (~nr & ~d.fail).sum()]])
    pval = sps.fisher_exact(t).pvalue
    orr = odds_ratio(t, kind='conditional'); ci = orr.confidence_interval(0.95)
    z = [ver[k] for k in sites if k[0] == 'Zigong'][0]; m = [ver[k] for k in sites if k[0] == 'MIMIC-IV'][0]
    vc = eic.value_counts()
    rows.append({'Scenario': label,
                 'eICU-CRD ready': int(vc.get('ready', 0)), 'eICU-CRD conditional': int(vc.get('conditional', 0)),
                 'eICU-CRD not ready': int(vc.get('not ready', 0)), 'eICU-CRD insufficient evidence': int(vc.get('insufficient evidence', 0)),
                 'eICU-CRD verdicts changed (of 188)': int(changed),
                 'Failures among not ready (n/N)': f'{t[0,0]}/{t[0].sum()}', 'Failures among others (n/N)': f'{t[1,0]}/{t[1].sum()}',
                 'Conditional odds ratio (exact 95% CI)': f'{orr.statistic:.1f} ({ci.low:.1f} to {ci.high:.1f})',
                 'Fisher exact p': round(float(pval), 3), 'MIMIC-IV verdict': m, 'Zigong verdict': z})
    print(rows[-1])
z = ind[ind.node == 'Zigong'].set_index('indicator'); e = ind[ind.node == 'eICU-CRD']
print('Zigong TML02 score', z.loc['TML02', 'score'], 'AIR02 score', z.loc['AIR02', 'score'])
print('eICU TML02 not assessable among >=50', sum(1 for k in sites if k[0]=='eICU-CRD' and not np.isfinite(scores[k].get('TML02', np.nan))))
pd.DataFrame(rows).to_csv('S49_gate_sensitivity.csv', index=False)
