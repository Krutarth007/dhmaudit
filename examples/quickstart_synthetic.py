"""Audit a synthetic 12-site network and open the reports.

    python examples/quickstart_synthetic.py
"""

import dhmaudit

source = dhmaudit.SyntheticSource(n_sites=12, seed=0)
result = dhmaudit.audit(source, bootstrap=200)

print(result.stages[["site_id", "stage", "stage_label", "evidence_note"]])
print(result.profiles.pivot(index="site_id", columns="profile", values="verdict"))

truth = source.sites()[["site_id", "latent_maturity"]]
print(result.measure("profile:general").merge(truth, on="site_id").corr(numeric_only=True))

folder = result.save("synthetic_audit", cards=True)
print(f"Open {folder / 'benchmark.html'} in a browser")
