"""Audit any supported source from Python with the options that matter on modest hardware.

    python examples/audit_source.py eicu "C:\\data\\eicu-2.0" --out audit_eicu
    python examples/audit_source.py mimic-iv "C:\\data\\mimic-iv-2.2" --out audit_mimic --extra-root "C:\\parquet\\mimic"
    python examples/audit_source.py zigong "C:\\data\\zigong\\DataTables" --out audit_zigong
    python examples/audit_source.py eicu "C:\\data\\eicu-2.0" --out pilot --sample 2000
"""

import argparse
import logging

import dhmaudit

parser = argparse.ArgumentParser()
parser.add_argument("adapter")
parser.add_argument("root")
parser.add_argument("--out", required=True)
parser.add_argument("--extra-root", action="append", default=[])
parser.add_argument("--sample", type=int, default=None, help="pilot run on a random subset of encounters")
parser.add_argument("--window", type=int, default=24, help="observation window in hours")
parser.add_argument("--group-by", default="site_id")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
options = {"sample_encounters": args.sample, "verbose": True}
if args.extra_root:
    options["extra_roots"] = args.extra_root
source = dhmaudit.open_source(args.adapter, args.root, **options)
result = dhmaudit.MaturityAudit(window_hours=args.window, group_by=args.group_by.split(","), verbose=True).run(source)
folder = result.save(args.out, cards=True)

print(result.stages[result.group_cols + ["stage", "stage_label"]].to_string(index=False))
not_assessable = result.indicators.loc[~result.indicators["assessable"], ["indicator", "reason"]].drop_duplicates()
print("\nNot assessable for this source:")
print(not_assessable.to_string(index=False))
print(f"\nResults in {folder.resolve()}")
