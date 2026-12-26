"""Benchmark several databases (or organisations) with one shared catalogue.

Each source is audited separately; the aggregate summaries are combined exactly as a federated network
would combine summaries received from different organisations.

    python examples/compare_databases.py --mimic "C:\\data\\mimic-iv-2.2" --eicu "C:\\data\\eicu-2.0" \
        --zigong "C:\\data\\zigong\\DataTables" --out comparison --sample 3000
"""

import argparse

import dhmaudit

parser = argparse.ArgumentParser()
parser.add_argument("--mimic")
parser.add_argument("--eicu")
parser.add_argument("--zigong")
parser.add_argument("--out", required=True)
parser.add_argument("--sample", type=int, default=None)
args = parser.parse_args()

summaries = []
for name, adapter, root in (("mimic-iv", "mimic-iv", args.mimic), ("eicu", "eicu", args.eicu),
                            ("zigong", "zigong", args.zigong)):
    if not root:
        continue
    source = dhmaudit.open_source(adapter, root, sample_encounters=args.sample)
    result = dhmaudit.audit(source, window_hours=24)
    result.save(f"{args.out}/{name}", cards=True)
    summaries.append(result.to_federated(min_cell=10, node=name))

network = dhmaudit.combine_federated(summaries)
network.save(f"{args.out}/combined", encounter_metrics=False)
print(network.stages[network.group_cols + ["stage", "stage_label"]].to_string(index=False))
print(dhmaudit.network_position(network, "profile:ai_risk_prediction").head(20).to_string(index=False))
