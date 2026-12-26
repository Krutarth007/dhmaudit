"""Command line interface: ``dhmaudit <command>`` or ``python -m dhmaudit <command>``."""

from __future__ import annotations

import argparse
import inspect
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from ._version import CATALOGUE_VERSION, __version__

log = logging.getLogger("dhmaudit")

VERDICT_RANK = {"insufficient evidence": -1, "not ready": 0, "conditional": 1, "ready": 2}


def _split(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_keys(items: Optional[Sequence[str]]) -> Dict[str, str]:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"Group must be given as column=value, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _source_kwargs(cls, args) -> Dict[str, object]:
    """Pass only the options the chosen adapter understands."""
    params = set()
    variadic = (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    for klass in cls.__mro__:
        if "__init__" not in klass.__dict__:
            continue
        sig = inspect.signature(klass.__init__)
        params |= {n for n, p in sig.parameters.items() if p.kind not in variadic}
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            break
    candidates = {
        "extra_roots": args.extra_root or None,
        "tables": (args.tables if args.tables == "all" else _split(args.tables)) if args.tables else None,
        "chunksize": args.chunksize,
        "event_window_hours": args.event_window_hours,
        "sample_encounters": args.sample_encounters,
        "seed": args.seed,
        "encoding": args.encoding,
        "site_id": args.site_id,
        "verbose": args.verbose,
        "metadata": getattr(args, "metadata", None),
    }
    return {k: v for k, v in candidates.items() if v is not None and k in params}


def _open(args):
    from .adapters import get_adapter

    cls = get_adapter(args.adapter)
    kwargs = _source_kwargs(cls, args)
    return cls(args.root, **kwargs)


def _audit_kwargs(args) -> Dict[str, object]:
    out = {}
    for key in ("window_hours", "lab_window_days", "bootstrap", "seed", "min_encounters", "max_chunks"):
        v = getattr(args, key, None)
        if v is not None:
            out[key] = v
    if getattr(args, "group_by", None):
        out["group_by"] = tuple(_split(args.group_by))
    out["verbose"] = bool(getattr(args, "verbose", False))
    return out


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("adapter", help="Adapter name (see 'dhmaudit adapters'), e.g. mimic-iv, eicu, zigong, omop, fhir")
    p.add_argument("--root", required=True, help="Folder (or file) containing the source data")
    p.add_argument("--extra-root", action="append", default=[],
                   help="Additional folder searched first, e.g. Parquet copies of the tables (repeatable)")
    p.add_argument("--tables", help="Comma-separated event tables to read, or 'all'")
    p.add_argument("--chunksize", type=int, default=None, help="Rows per chunk when streaming")
    p.add_argument("--event-window-hours", type=float, default=None,
                   help="Drop events later than this many hours after encounter start while reading")
    p.add_argument("--sample-encounters", type=int, default=None, help="Audit a random subset (pilot run)")
    p.add_argument("--encoding", default=None, help="Text encoding of CSV files (detected when omitted)")
    p.add_argument("--site-id", default=None, help="Site label for single-site sources")
    p.add_argument("--metadata", default=None, help="Metadata file (DHIS2 data element definitions)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--verbose", "-v", action="store_true")


def _add_audit_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--group-by", default=None, help="Comma-separated grouping columns (default site_id)")
    p.add_argument("--window-hours", type=int, default=None, help="Observation window in hours (1 to 64)")
    p.add_argument("--lab-window-days", type=int, default=None)
    p.add_argument("--bootstrap", type=int, default=None, help="Bootstrap replicates (0 disables intervals)")
    p.add_argument("--min-encounters", type=int, default=None)
    p.add_argument("--max-chunks", type=int, default=None, help="Stop after this many chunks (quick test)")
    p.add_argument("--config", default=None, help="JSON or YAML file with audit, indicators and profiles sections")


# ---------------------------------------------------------------------------------------------------------
def cmd_run(args) -> int:
    from .audit import MaturityAudit

    source = _open(args)
    result = MaturityAudit(config_file=args.config, **_audit_kwargs(args)).run(source)
    out = result.save(args.out, encounter_metrics=not args.no_encounter_metrics, cards=args.cards)
    if args.federated:
        from .federated import save_federated

        save_federated(result.to_federated(min_cell=args.min_cell, node=args.node), out / "federated_summary.json")
    _print_stages(result)
    print(f"\nResults written to {out.resolve()}")
    return 0


def cmd_demo(args) -> int:
    from .audit import MaturityAudit
    from .synthetic import SyntheticSource

    source = SyntheticSource(n_sites=args.sites, seed=args.seed)
    result = MaturityAudit(bootstrap=args.bootstrap).run(source)
    out = result.save(args.out, cards=True)
    truth = source.sites()[["site_id", "latent_maturity"]]
    gen = result.measure("profile:general").merge(truth, on="site_id")
    from scipy import stats as st

    rho = st.spearmanr(gen["profile:general"], gen["latent_maturity"])[0]
    _print_stages(result)
    print(f"\nSpearman correlation between the general maturity score and the simulated latent maturity: {rho:.2f}")
    print(f"Results written to {out.resolve()} (open benchmark.html in a browser)")
    return 0


def cmd_check(args) -> int:
    """Read the encounter table and the first chunk(s) of every event table and report the mapping."""

    source = _open(args)
    enc = source.encounters()
    print(f"Adapter: {source.name} ({source.title})")
    print(f"Encounters: {len(enc):,}")
    filled = enc.notna().mean().round(3)
    print("Encounter fields filled:")
    for col, share in filled.items():
        print(f"  {col:<16} {share:6.1%}")
    seen = {}
    n_chunks = 0
    for chunk in source.iter_events():
        table = str(chunk["source_table"].iloc[0]) if "source_table" in chunk.columns and len(chunk) else "?"
        info = seen.setdefault(table, {"rows": 0, "concept": 0, "timed": 0, "domains": set()})
        info["rows"] += len(chunk)
        if "concept" in chunk.columns:
            info["concept"] += int(chunk["concept"].notna().sum())
        if "t_event_h" in chunk.columns:
            info["timed"] += int(chunk["t_event_h"].notna().sum())
        info["domains"].update(map(str, chunk["domain"].astype(object).dropna().unique()))
        n_chunks += 1
        if n_chunks >= args.chunks:
            break
    print(f"\nFirst {n_chunks} chunk(s):")
    print(f"  {'table':<22}{'rows':>12}{'core concept':>14}{'timed':>9}  domains")
    for table, info in seen.items():
        rows = max(info["rows"], 1)
        print(f"  {table:<22}{info['rows']:>12,}{info['concept'] / rows:>14.1%}{info['timed'] / rows:>9.1%}  "
              f"{', '.join(sorted(info['domains']))}")
    desc = source.describe()
    if desc.get("tables_missing"):
        print(f"\nTables not found: {', '.join(desc['tables_missing'])}")
    return 0


def cmd_perturb(args) -> int:
    from .audit import MaturityAudit
    from .perturb import Defect, responsiveness

    source = _open(args)
    defects = None
    if args.defects:
        defects = [Defect(name, rate=args.rate) for name in _split(args.defects)]
    res = responsiveness(source, defects=defects, audit=MaturityAudit(config_file=args.config, **_audit_kwargs(args)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.summary.to_csv(out / "responsiveness_summary.csv", index=False)
    res.detail.to_csv(out / "responsiveness_detail.csv", index=False)
    res.matrix.to_csv(out / "responsiveness_matrix.csv")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(res.summary[["defect_name", "indicator", "expected_direction", "mean_change", "share_responding",
                           "responds"]].to_string(index=False))
    print(f"\n{int(res.summary['responds'].sum())} of {len(res.summary)} expected responses detected. "
          f"Written to {out.resolve()}")
    return 0


def cmd_indicators(args) -> int:
    from .indicators import catalogue_frame

    cat = catalogue_frame()
    if args.format == "csv":
        text = cat.to_csv(index=False)
    elif args.format == "json":
        text = cat.to_json(orient="records", indent=2)
    elif args.format == "markdown":
        rows = ["| ID | Name | Dimension | Stage | Direction | Floor | Target | Definition |",
                "|---|---|---|---:|---|---:|---:|---|"]
        for _, r in cat.iterrows():
            rows.append(f"| {r['id']} | {r['name']} | {r['dimension']} | {r['stage']} | {r['direction']} | "
                        f"{r['floor']:g} | {r['target']:g} | {r['description']} |")
        text = "\n".join(rows) + "\n"
    else:
        with pd.option_context("display.width", 160, "display.max_colwidth", 48, "display.max_rows", 200):
            text = cat[["id", "name", "dimension", "stage", "direction", "floor", "target"]].to_string(index=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def cmd_profiles(args) -> int:
    from .profiles import BUILTIN_PROFILES

    for p in BUILTIN_PROFILES.values():
        print(f"{p.name}: {p.title}\n  {p.description}")
        weights = ", ".join(f"{k}={v:g}" for k, v in p.weights.items())
        print(f"  weights: {weights}")
        if p.gates:
            print("  minimum scores: " + ", ".join(f"{k}>={v:g}" for k, v in p.gates.items()))
        print(f"  ready >= {p.ready_threshold:g}, conditional >= {p.conditional_threshold:g}\n")
    return 0


def cmd_adapters(args) -> int:
    from .adapters import available_adapters

    for name, cls in sorted(available_adapters().items()):
        doc = (cls.__doc__ or "").strip().splitlines()
        print(f"{name:<12} {getattr(cls, 'title', '')}  {doc[0] if doc else ''}")
    return 0


def cmd_card(args) -> int:
    from .results import AuditResult

    result = AuditResult.load(args.results)
    keys = _parse_keys(args.group)
    text = result.card(args.out, fmt=args.format, **keys)
    if not args.out:
        print(text)
    else:
        print(f"Card written to {Path(args.out).resolve()}")
    return 0


def cmd_gate(args) -> int:
    """Exit with status 0 if the data meet the required verdict, 1 otherwise (for automated pipelines)."""
    from .results import AuditResult

    result = AuditResult.load(args.results)
    prof = result.profiles[result.profiles["profile"] == args.profile]
    if prof.empty:
        print(f"Unknown profile '{args.profile}'. Available: {sorted(result.profiles['profile'].unique())}")
        return 2
    keys = _parse_keys(args.group)
    for k, v in keys.items():
        prof = prof[prof[k].astype(str) == v]
    if prof.empty:
        print("No group matches the selection")
        return 2
    need = VERDICT_RANK[args.min_verdict]
    failed = prof[prof["verdict"].map(VERDICT_RANK) < need]
    for _, r in prof.iterrows():
        label = ", ".join(f"{c}={r[c]}" for c in result.group_cols)
        mark = "PASS" if VERDICT_RANK[r["verdict"]] >= need else "FAIL"
        score = f"{r['score']:.2f}" if pd.notna(r["score"]) else "n/a"
        print(f"{mark}  {label}  {args.profile}: {r['verdict']} (score {score}, evidence "
              f"{r['assessable_weight']:.0%}){'  failed: ' + r['failed_gates'] if r['failed_gates'] else ''}")
    return 0 if failed.empty else 1


def cmd_federate(args) -> int:
    from .federated import combine_federated

    result = combine_federated(args.summaries)
    out = result.save(args.out, encounter_metrics=False)
    _print_stages(result)
    print(f"\nNetwork benchmark written to {out.resolve()}")
    return 0


def cmd_export(args) -> int:
    from .adapters import export_canonical

    out = export_canonical(_open(args), args.out, fmt=args.format)
    print(f"Canonical data written to {out.resolve()}; audit it with 'dhmaudit run canonical --root {out}'")
    return 0


def cmd_sample(args) -> int:
    from .samples import write_sample

    folder = write_sample(args.kind, args.out, seed=args.seed)
    print(f"Synthetic {args.kind} sample (no real patient data) written to {Path(folder).resolve()}")
    print(f"Try: dhmaudit run {args.kind} --root {folder} --out {args.kind}_sample_audit")
    return 0


def _print_stages(result) -> None:
    cols = result.group_cols
    table = result.stages[cols + ["stage", "stage_label"]].merge(
        result.measure("profile:general"), on=cols, how="left").merge(
        result.groups[cols + ["n_encounters"]], on=cols, how="left")
    table = table.sort_values("profile:general", ascending=False)
    with pd.option_context("display.width", 160, "display.max_rows", 60):
        print(table.rename(columns={"profile:general": "general_score"}).to_string(index=False,
                                                                                   float_format=lambda x: f"{x:.2f}"))


# ---------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dhmaudit",
        description="Data-derived digital health maturity audit for electronic health record data.")
    parser.add_argument("--version", action="version",
                        version=f"dhmaudit {__version__} (indicator catalogue {CATALOGUE_VERSION})")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="Audit a data source and write results")
    _add_source_args(p)
    _add_audit_args(p)
    p.add_argument("--out", required=True, help="Output folder")
    p.add_argument("--cards", action="store_true", help="Also write one maturity card per group")
    p.add_argument("--federated", action="store_true", help="Also write an aggregate-only summary for sharing")
    p.add_argument("--min-cell", type=int, default=10, help="Small-cell suppression threshold for sharing")
    p.add_argument("--node", default=None, help="Organisation label used in the shared summary")
    p.add_argument("--no-encounter-metrics", action="store_true", help="Do not write encounter-level metrics")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("demo", help="Run the audit on synthetic multi-site data")
    p.add_argument("--out", default="dhmaudit_demo")
    p.add_argument("--sites", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=100)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("check", help="Check that a source can be read and mapped")
    _add_source_args(p)
    p.add_argument("--chunks", type=int, default=20, help="Number of chunks to inspect")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("perturb", help="Inject known defects and check that indicators respond")
    _add_source_args(p)
    _add_audit_args(p)
    p.add_argument("--defects", default=None, help="Comma-separated defect names (default: all)")
    p.add_argument("--rate", type=float, default=0.3)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_perturb)

    p = sub.add_parser("indicators", help="Show the indicator catalogue")
    p.add_argument("--format", choices=["table", "csv", "markdown", "json"], default="table")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_indicators)

    p = sub.add_parser("profiles", help="Show the built-in fitness-for-purpose profiles")
    p.set_defaults(func=cmd_profiles)

    p = sub.add_parser("adapters", help="List available data source adapters")
    p.set_defaults(func=cmd_adapters)

    p = sub.add_parser("card", help="Render a maturity card from saved results")
    p.add_argument("results", help="Folder written by 'dhmaudit run'")
    p.add_argument("--group", action="append", help="Group selection, e.g. --group site_id=73 (repeatable)")
    p.add_argument("--format", choices=["html", "md"], default="html")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_card)

    p = sub.add_parser("gate", help="Pass or fail data readiness for an intended use (exit status 0 or 1)")
    p.add_argument("results", help="Folder written by 'dhmaudit run'")
    p.add_argument("--profile", required=True)
    p.add_argument("--min-verdict", choices=["conditional", "ready"], default="ready")
    p.add_argument("--group", action="append")
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("federate", help="Combine aggregate summaries from several organisations")
    p.add_argument("summaries", nargs="+", help="federated_summary.json files")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_federate)

    p = sub.add_parser("sample", help="Write a small synthetic database in a supported native layout")
    p.add_argument("kind", choices=["mimic-iv", "eicu", "zigong", "omop", "fhir", "dhis2"])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("export", help="Convert a source to the canonical format")
    _add_source_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    p.set_defaults(func=cmd_export)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
                        format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
