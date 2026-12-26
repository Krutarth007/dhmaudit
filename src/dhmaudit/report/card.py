"""One-page digital maturity card for a single group (site, unit or period)."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

from ..indicators import DIMENSIONS, STAGE_LABELS
from ._html import chip, esc, fmt_ci, fmt_value, is_num, ladder_svg, page, radar_svg, score_bar

#: Improvement actions shown for the lowest-scoring indicators.
RECOMMENDATIONS: Dict[str, str] = {
    "CMP01": "Make core vital signs mandatory fields in admission and shift documentation templates.",
    "CMP02": "Review admission order sets so core laboratory panels are ordered and resulted electronically.",
    "CMP03": "Enforce age and sex capture at registration and reconcile with the master patient index.",
    "CMP04": "Close the loop between discharge workflows and the record so every encounter has an outcome.",
    "CMP05": "Introduce coded problem lists or clinical coding at discharge for every encounter.",
    "CMP06": "Move medication orders and administrations from paper or free text into the electronic record.",
    "CMP07": "Extend electronic documentation to the domains still recorded on paper or in separate systems.",
    "CNF01": "Validate numeric result fields at the interface and reject non-numeric placeholders.",
    "CNF02": "Check clock synchronisation and time zone handling across devices, interfaces and the record.",
    "CNF03": "Require event timestamps in templates and interfaces rather than relying on storage time.",
    "CNF04": "Configure laboratory interfaces to always transmit units with results.",
    "CNF05": "Harmonise laboratory units across analysers and sites, or convert on receipt.",
    "PLS01": "Add plausibility limits and confirmation prompts to manual entry of measurements.",
    "PLS02": "Audit unit mappings: values are plausible only under a different unit than the one recorded.",
    "PLS03": "Investigate interface retransmissions and copy-forward documentation that create duplicates.",
    "STD01": "Code diagnoses, procedures, tests and medications at the point of entry.",
    "STD02": "Map local codes to LOINC, SNOMED CT, RxNorm or ICD and maintain the mappings.",
    "STD03": "Map local unit spellings to UCUM.",
    "STD04": "Replace free-text result and assessment fields with structured values or coded answers.",
    "TML02": "Support point-of-care documentation (mobile devices, bedside terminals) to reduce batch charting.",
    "TML03": "Monitor retrospective documentation and address workflow causes of end-of-shift charting.",
    "TML04": "Review default times in templates that place entries before the event they describe.",
    "TML06": "Review laboratory turnaround and interface queues for slow result delivery.",
    "CNT01": "Increase observation frequency or integrate monitors so vital signs are recorded every hour.",
    "CNT02": "Reduce long gaps in observations through device integration or escalation rules.",
    "CNT04": "Review daily laboratory monitoring practice for patients staying more than one day.",
    "AUT01": "Integrate bedside monitors and devices with the record to capture vital signs automatically.",
    "AUT02": "Reduce manual transcription of vital signs; rounding to 0 or 5 indicates hand entry.",
    "AUT05": "Implement or enforce barcode medication administration at the bedside.",
    "AUT06": "Ensure every administration is linked to an electronic order (closed-loop medication).",
    "AUT07": "Require an administration status (given, held, refused) for every scheduled dose.",
    "AIR01": "Prioritise the gaps that prevent encounters from having a complete model feature set.",
    "AIR02": "Record events with minute-level timestamps rather than dates or hours only.",
    "EQT01": "Investigate why data completeness differs between women and men.",
    "EQT02": "Investigate why data completeness differs between population groups.",
}


def _select(result, keys: Optional[Mapping[str, object]]):
    groups = result.groups
    if keys is None:
        if len(groups) != 1:
            raise ValueError("The result has several groups; pass the group, e.g. card(site_id='73')")
        keys = {c: groups.iloc[0][c] for c in result.group_cols}
    unknown = set(keys) - set(result.group_cols)
    if unknown:
        raise KeyError(f"{sorted(unknown)} are not grouping columns ({result.group_cols})")
    sel = result.for_group(**keys)
    if sel["groups"].empty:
        raise KeyError(f"No group matches {dict(keys)}")
    return dict(keys), sel


def render_card(result, keys: Optional[Mapping[str, object]] = None, fmt: str = "html") -> str:
    """Render the card as HTML (default) or Markdown."""
    keys, sel = _select(result, keys)
    if fmt in ("md", "markdown"):
        return _markdown(result, keys, sel)
    return _html(result, keys, sel)


def _priorities(ind: pd.DataFrame, n: int = 3):
    scored = ind[ind["scored"] & ind["score"].notna()]
    weak = scored.sort_values(["score", "stage"]).head(n)
    strong = scored[scored["score"] >= 0.99].sort_values("stage", ascending=False).head(n)
    if strong.empty:
        strong = scored.sort_values("score", ascending=False).head(n)
    return weak, strong


def _html(result, keys, sel) -> str:
    g = sel["groups"].iloc[0]
    st = sel["stages"].iloc[0] if len(sel["stages"]) else None
    ind = sel["indicators"].copy()
    dims = sel["dimensions"].set_index("dimension")["score"] if len(sel["dimensions"]) else pd.Series(dtype=float)
    prof = sel["profiles"]
    label = ", ".join(f"{k} = {v}" for k, v in keys.items())
    summary = result.summary
    src = summary.get("source", {}) or {}
    body = [f"<h1>Digital maturity card</h1><div class='muted'>{esc(label)} &middot; "
            f"{esc(src.get('title', src.get('adapter', '')))}</div>"]
    stage = int(st["stage"]) if st is not None else 1
    body.append("<div class='kpis'>")
    body.append(f"<div class='kpi'><div class='l'>Maturity stage</div><div class='v'>{stage} of 5</div>"
                f"<div class='small'>{esc(STAGE_LABELS[stage])}</div></div>")
    gen = prof[prof["profile"] == "general"]
    if len(gen) and is_num(gen.iloc[0]["score"]):
        body.append(f"<div class='kpi'><div class='l'>General maturity score</div>"
                    f"<div class='v'>{gen.iloc[0]['score']:.2f}</div><div class='small'>0 to 1</div></div>")
    body.append(f"<div class='kpi'><div class='l'>Encounters</div><div class='v'>{int(g['n_encounters']):,}</div></div>")
    body.append(f"<div class='kpi'><div class='l'>Events analysed</div><div class='v'>{int(g['n_events']):,}</div></div>")
    n_ass = int(ind.loc[ind["scored"], "assessable"].sum())
    n_sc = int(ind["scored"].sum())
    body.append(f"<div class='kpi'><div class='l'>Indicators assessable</div><div class='v'>{n_ass} / {n_sc}</div>"
                f"</div></div>")
    if st is not None:
        body.append(f"<p class='muted'>{esc(st['evidence_note'])}</p>")
    ladder = [(s, STAGE_LABELS[s], st[f"stage{s}_score"] if st is not None else np.nan,
               st[f"stage{s}_assessable"] if st is not None else 0.0, stage >= s) for s in (2, 3, 4, 5)]
    shown = [d for d in DIMENSIONS if d in dims.index]
    radar = radar_svg([d.replace("_", " ") for d in shown], [dims.get(d, np.nan) for d in shown])
    body.append("<div class='grid'>")
    body.append(f"<div class='panel'><h3>Stages</h3>{ladder_svg(ladder, result.config.stage_threshold)}"
                f"<p class='small muted'>A stage is reached when its indicators and those of every lower stage "
                f"score at least {result.config.stage_threshold:.2f} on average.</p></div>")
    body.append(f"<div class='panel'><h3>Dimensions</h3>{radar}</div>")
    body.append("</div>")
    body.append("<h2>Fitness for purpose</h2><table><tr><th>Intended use</th><th class='num'>Score</th>"
                "<th>Verdict</th><th class='num'>Evidence</th><th>Failed minimum requirements</th></tr>")
    for _, r in prof.iterrows():
        sc = f"{r['score']:.2f}" if is_num(r["score"]) else "n/a"
        body.append(f"<tr><td>{esc(r['profile_title'])}</td><td class='num'>{sc}</td><td>{chip(r['verdict'])}</td>"
                    f"<td class='num'>{r['assessable_weight']:.0%}</td><td>{esc(r['failed_gates'])}</td></tr>")
    body.append("</table><p class='small muted'>Evidence is the share of the profile weight that could be "
                "assessed with the available data.</p>")
    weak, strong = _priorities(ind)
    body.append("<div class='grid'><div class='panel'><h3>Improvement priorities</h3><ol>")
    for _, r in weak.iterrows():
        body.append(f"<li><b>{esc(r['name'])}</b> ({esc(r['indicator'])}, {fmt_value(r['value'], r['unit'])}, "
                    f"score {r['score']:.2f})<br><span class='small'>"
                    f"{esc(RECOMMENDATIONS.get(r['indicator'], ''))}</span></li>")
    body.append("</ol></div><div class='panel'><h3>Strengths</h3><ul>")
    for _, r in strong.iterrows():
        body.append(f"<li><b>{esc(r['name'])}</b> ({fmt_value(r['value'], r['unit'])})</li>")
    body.append("</ul></div></div>")
    body.append("<h2>Indicators</h2><table><tr><th>ID</th><th>Indicator</th><th class='num'>Value</th>"
                "<th class='num'>95% CI</th><th>Score</th><th class='num'>Stage</th><th class='num'>n</th>"
                "<th>Note</th></tr>")
    for dim in DIMENSIONS:
        part = ind[ind["dimension"] == dim]
        if part.empty:
            continue
        body.append(f"<tr><td colspan='8'><b>{esc(dim.replace('_', ' ').capitalize())}</b></td></tr>")
        for _, r in part.iterrows():
            stage_txt = str(int(r["stage"])) if int(r["stage"]) > 0 else "descriptive"
            note = r["reason"] if not r["assessable"] else ""
            cls = " class='na'" if not r["assessable"] else ""
            body.append(f"<tr{cls}><td>{esc(r['indicator'])}</td><td>{esc(r['name'])}</td>"
                        f"<td class='num'>{fmt_value(r['value'], r['unit'])}</td>"
                        f"<td class='num'>{fmt_ci(r['ci_low'], r['ci_high'], r['unit'])}</td>"
                        f"<td>{score_bar(r['score']) if r['scored'] else ''}</td><td class='num'>{stage_txt}</td>"
                        f"<td class='num'>{int(r['n_encounters']):,}</td><td class='small'>{esc(note)}</td></tr>")
    body.append("</table>")
    body.append(_footer(result))
    return page(f"Digital maturity card: {label}", "".join(body))


def _footer(result) -> str:
    s = result.summary
    src = s.get("source", {}) or {}
    manifest = src.get("manifest") or []
    return (f"<footer>Generated by dhmaudit {esc(s.get('package_version'))} (indicator catalogue "
            f"{esc(s.get('catalogue_version'))}) on {esc(s.get('run_utc', ''))}. Source adapter: "
            f"{esc(src.get('adapter'))}; {len(manifest)} input file(s) fingerprinted; observation window "
            f"{result.config.window_hours} h; bootstrap replicates {result.config.bootstrap}. "
            f"Scores are linear between published floor and target values and can be re-scored with other "
            f"thresholds. This card describes data, not the quality of care.</footer>")


def _markdown(result, keys, sel) -> str:
    st = sel["stages"].iloc[0] if len(sel["stages"]) else None
    g = sel["groups"].iloc[0]
    ind = sel["indicators"]
    stage = int(st["stage"]) if st is not None else 1
    label = ", ".join(f"{k} = {v}" for k, v in keys.items())
    lines = [f"# Digital maturity card: {label}", "",
             f"* Stage: **{stage} of 5** ({STAGE_LABELS[stage]})",
             f"* Encounters: {int(g['n_encounters']):,}; events analysed: {int(g['n_events']):,}"]
    if st is not None:
        lines.append(f"* {st['evidence_note']}")
    lines += ["", "## Fitness for purpose", "", "| Intended use | Score | Verdict | Evidence | Failed requirements |",
              "|---|---:|---|---:|---|"]
    for _, r in sel["profiles"].iterrows():
        sc = f"{r['score']:.2f}" if is_num(r["score"]) else "n/a"
        lines.append(f"| {r['profile_title']} | {sc} | {r['verdict']} | {r['assessable_weight']:.0%} | "
                     f"{r['failed_gates']} |")
    weak, _ = _priorities(ind)
    lines += ["", "## Improvement priorities", ""]
    for i, (_, r) in enumerate(weak.iterrows(), 1):
        lines.append(f"{i}. **{r['name']}** ({r['indicator']}, {fmt_value(r['value'], r['unit'])}): "
                     f"{RECOMMENDATIONS.get(r['indicator'], '')}")
    lines += ["", "## Indicators", "", "| ID | Indicator | Value | 95% CI | Score | Note |", "|---|---|---:|---:|---:|---|"]
    for _, r in ind.iterrows():
        sc = f"{r['score']:.2f}" if is_num(r["score"]) else ""
        lines.append(f"| {r['indicator']} | {r['name']} | {fmt_value(r['value'], r['unit'])} | "
                     f"{fmt_ci(r['ci_low'], r['ci_high'], r['unit'])} | {sc} | "
                     f"{'' if r['assessable'] else r['reason']} |")
    lines += ["", f"_dhmaudit {result.summary.get('package_version')}, catalogue "
                  f"{result.summary.get('catalogue_version')}_", ""]
    return "\n".join(lines)
