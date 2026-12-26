"""Multi-group benchmark report."""

from __future__ import annotations

import numpy as np

from ..indicators import DIMENSIONS, STAGE_LABELS, catalogue_frame
from ._html import chip, esc, fmt_value, is_num, page, score_colour

MAX_HEAT_ROWS = 400


def render_benchmark(result) -> str:
    cols = result.group_cols
    s = result.summary
    src = s.get("source", {}) or {}
    ind = result.indicators
    groups = result.groups.copy()
    for c in cols:
        groups[c] = groups[c].astype(str)
    body = ["<h1>Digital maturity benchmark</h1>",
            f"<div class='muted'>{esc(src.get('title', src.get('adapter', '')))} &middot; grouped by "
            f"{esc(', '.join(cols))}</div>"]
    body.append("<div class='kpis'>")
    for label, value in (("Groups", len(groups)), ("Encounters", s.get("n_encounters", 0)),
                         ("Events analysed", s.get("events_read", 0))):
        body.append(f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{int(value or 0):,}</div></div>")
    body.append("</div>")
    for w in s.get("warnings", []) or []:
        body.append(f"<div class='warn'>{esc(w)}</div>")

    # stage distribution
    stages = result.stages.copy()
    for c in cols:
        stages[c] = stages[c].astype(str)
    if len(stages):
        counts = stages["stage"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        body.append("<h2>Stage distribution</h2><table><tr><th>Stage</th><th class='num'>Groups</th><th></th></tr>")
        top = max(int(counts.max()), 1)
        for st_, n in counts.items():
            body.append(f"<tr><td>{st_}: {esc(STAGE_LABELS[int(st_)])}</td><td class='num'>{int(n)}</td>"
                        f"<td><span class='bar' style='width:240px'><span style='width:{100 * n / top:.0f}%'>"
                        f"</span></span></td></tr>")
        body.append("</table>")

    # overview
    prof = result.profiles.copy()
    for c in cols:
        prof[c] = prof[c].astype(str)
    names = list(dict.fromkeys(prof["profile"])) if len(prof) else []
    titles = dict(zip(prof["profile"], prof["profile_title"])) if len(prof) else {}
    gen = prof[prof["profile"] == "general"][cols + ["score"]].rename(columns={"score": "general"})
    overview = groups[cols + ["n_encounters"]].merge(stages[cols + ["stage"]], on=cols, how="left") \
        .merge(gen, on=cols, how="left").sort_values("general", ascending=False, na_position="last")
    body.append("<h2>Overview</h2><table><tr>" + "".join(f"<th>{esc(c)}</th>" for c in cols) +
                "<th class='num'>Encounters</th><th class='num'>Stage</th><th class='num'>General score</th>" +
                "".join(f"<th>{esc(titles.get(n, n))}</th>" for n in names if n != "general") + "</tr>")
    verdicts = {(tuple(r[c] for c in cols), r["profile"]): r["verdict"] for _, r in prof.iterrows()}
    for _, r in overview.head(MAX_HEAT_ROWS).iterrows():
        key = tuple(r[c] for c in cols)
        cells = "".join(f"<td>{esc(r[c])}</td>" for c in cols)
        gs = f"{r['general']:.2f}" if is_num(r["general"]) else "n/a"
        st_ = int(r["stage"]) if is_num(r["stage"]) else ""
        cells += f"<td class='num'>{int(r['n_encounters']):,}</td><td class='num'>{st_}</td><td class='num'>{gs}</td>"
        cells += "".join(f"<td>{chip(verdicts.get((key, n), 'insufficient evidence'))}</td>"
                         for n in names if n != "general")
        body.append(f"<tr>{cells}</tr>")
    body.append("</table>")

    # heatmap
    order = [i.id for i in result.catalogue if i.scored]
    piv = ind[ind["scored"]].copy()
    for c in cols:
        piv[c] = piv[c].astype(str)
    piv = piv.pivot_table(index=cols, columns="indicator", values="score", aggfunc="first").reindex(columns=order)
    vals = ind.copy()
    for c in cols:
        vals[c] = vals[c].astype(str)
    raw = vals.pivot_table(index=cols, columns="indicator", values="value", aggfunc="first")
    units = dict(zip(ind["indicator"], ind["unit"]))
    names_by_id = dict(zip(ind["indicator"], ind["name"]))
    keys_sorted = [tuple(r[c] for c in cols) for _, r in overview.iterrows()]
    body.append("<h2>Indicator scores</h2><p class='small muted'>Darker cells score higher (0 to 1). Hatched "
                "cells could not be assessed with the available data. Hover for values.</p>")
    body.append("<div style='overflow-x:auto'><table class='heat'><tr><th>" + esc(" / ".join(cols)) + "</th>" +
                "".join(f"<th class='rot'><div>{esc(i)}</div></th>" for i in order) + "</tr>")
    for key in keys_sorted[:MAX_HEAT_ROWS]:
        k = key if len(cols) > 1 else key[0]
        row = [f"<td style='text-align:left;white-space:nowrap'>{esc(' / '.join(key))}</td>"]
        for i in order:
            sc = piv.at[k, i] if k in piv.index and i in piv.columns else np.nan
            v = raw.at[k, i] if k in raw.index and i in raw.columns else np.nan
            if is_num(sc):
                bg, fg = score_colour(sc)
                row.append(f"<td style='background:{bg};color:{fg}' title='{esc(names_by_id.get(i, i))}: "
                           f"{esc(fmt_value(v, units.get(i, '')))}'>{sc:.2f}</td>")
            else:
                row.append(f"<td class='na' title='{esc(names_by_id.get(i, i))}: not assessable'>&middot;</td>")
        body.append("<tr>" + "".join(row) + "</tr>")
    body.append("</table></div>")
    if len(keys_sorted) > MAX_HEAT_ROWS:
        body.append(f"<p class='small muted'>Showing the first {MAX_HEAT_ROWS} of {len(keys_sorted)} groups; "
                    f"see indicators.csv for all.</p>")

    # dimension means across groups
    dims = result.dimensions
    if len(dims):
        body.append("<h2>Dimensions across groups</h2><table><tr><th>Dimension</th><th class='num'>Median</th>"
                    "<th class='num'>Lowest</th><th class='num'>Highest</th><th class='num'>Groups assessable</th></tr>")
        for d in DIMENSIONS:
            part = dims[dims["dimension"] == d]["score"]
            ok = part.dropna()
            if part.empty:
                continue
            med = f"{ok.median():.2f}" if len(ok) else "n/a"
            lo = f"{ok.min():.2f}" if len(ok) else ""
            hi = f"{ok.max():.2f}" if len(ok) else ""
            body.append(f"<tr><td>{esc(d.replace('_', ' ').capitalize())}</td><td class='num'>{med}</td>"
                        f"<td class='num'>{lo}</td><td class='num'>{hi}</td><td class='num'>{len(ok)} / "
                        f"{len(part)}</td></tr>")
        body.append("</table>")

    # variance partition
    var = result.variance
    if var is not None and len(var) and var["icc"].notna().any():
        v = var.dropna(subset=["icc"]).sort_values("icc", ascending=False)
        body.append("<h2>Between-group variation</h2><p class='small muted'>Intraclass correlation: the share "
                    "of encounter-level variation explained by the grouping. High values show indicators that "
                    "reflect organisational practice rather than patient differences.</p><table><tr>"
                    "<th>Indicator</th><th class='num'>ICC</th><th></th><th class='num'>Groups</th>"
                    "<th class='num'>Encounters</th></tr>")
        for _, r in v.iterrows():
            pct = float(np.clip(r["icc"], 0, 1)) * 100
            body.append(f"<tr><td>{esc(r['indicator'])} {esc(names_by_id.get(r['indicator'], ''))}</td>"
                        f"<td class='num'>{r['icc']:.2f}</td><td><span class='bar' style='width:200px'>"
                        f"<span style='width:{pct:.0f}%'></span></span></td><td class='num'>{int(r['n_groups'])}"
                        f"</td><td class='num'>{int(r['n']):,}</td></tr>")
        body.append("</table>")

    # not assessable
    na = ind[~ind["assessable"]].groupby(["indicator", "reason"]).size().reset_index(name="groups")
    if len(na):
        body.append("<h2>Evidence gaps</h2><table><tr><th>Indicator</th><th>Reason</th>"
                    "<th class='num'>Groups</th></tr>")
        for _, r in na.iterrows():
            body.append(f"<tr><td>{esc(r['indicator'])} {esc(names_by_id.get(r['indicator'], ''))}</td>"
                        f"<td>{esc(r['reason'])}</td><td class='num'>{int(r['groups'])}</td></tr>")
        body.append("</table>")

    # catalogue appendix
    cat = catalogue_frame(result.catalogue)
    body.append("<h2>Indicator definitions</h2><table><tr><th>ID</th><th>Name</th><th>Dimension</th>"
                "<th class='num'>Stage</th><th>Direction</th><th class='num'>Floor</th><th class='num'>Target</th>"
                "<th>Definition</th></tr>")
    for _, r in cat.iterrows():
        body.append(f"<tr><td>{esc(r['id'])}</td><td>{esc(r['name'])}</td><td>{esc(r['dimension'])}</td>"
                    f"<td class='num'>{int(r['stage']) if r['stage'] else 'descr.'}</td><td>{esc(r['direction'])}</td>"
                    f"<td class='num'>{r['floor']:g}</td><td class='num'>{r['target']:g}</td>"
                    f"<td class='small'>{esc(r['description'])}</td></tr>")
    body.append("</table>")
    body.append(f"<footer>Generated by dhmaudit {esc(s.get('package_version'))} (indicator catalogue "
                f"{esc(s.get('catalogue_version'))}) on {esc(s.get('run_utc', ''))}. Runtime "
                f"{esc(s.get('runtime_seconds', ''))} s. This report describes data, not the quality of care.</footer>")
    return page("Digital maturity benchmark", "".join(body))
