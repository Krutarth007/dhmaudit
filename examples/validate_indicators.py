"""Check that indicators respond to injected defects on any source.

    python examples/validate_indicators.py eicu "C:\\data\\eicu-2.0" --sample 1500
"""

import argparse

import dhmaudit

parser = argparse.ArgumentParser()
parser.add_argument("adapter")
parser.add_argument("root")
parser.add_argument("--sample", type=int, default=1500)
parser.add_argument("--rate", type=float, default=0.3)
args = parser.parse_args()

source = dhmaudit.open_source(args.adapter, args.root, sample_encounters=args.sample)
defects = [dhmaudit.Defect(name, rate=args.rate) for name in dhmaudit.DEFECTS if name != "group_lab_gap"]
check = dhmaudit.responsiveness(source, defects=defects, bootstrap=0)

cols = ["defect_name", "indicator", "expected_direction", "groups_eligible", "mean_change", "share_responding",
        "responds"]
print(check.summary[cols].to_string(index=False))
check.summary.to_csv("responsiveness_summary.csv", index=False)
check.matrix.to_csv("responsiveness_matrix.csv")
