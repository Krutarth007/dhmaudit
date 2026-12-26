"""Shared helpers for the HTML reports: styles, colours, formatting, SVG."""

from __future__ import annotations

import html
import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: Okabe-Ito colours for verdicts (always shown together with a text label).
VERDICT_COLOURS = {
    "ready": "#009E73",
    "conditional": "#E69F00",
    "not ready": "#D55E00",
    "insufficient evidence": "#8C8C8C",
}

_SCALE = ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]

CSS = """
:root { --ink:#1f2933; --muted:#616e7c; --line:#d9e2ec; --bg:#ffffff; --panel:#f5f7fa; --accent:#2171b5; }
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
       color: var(--ink); background: var(--bg); margin: 0; padding: 24px; line-height: 1.45; font-size: 14px; }
main { max-width: 1180px; margin: 0 auto; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 28px 0 10px; border-bottom: 1px solid var(--line);
     padding-bottom: 4px; } h3 { font-size: 15px; margin: 18px 0 6px; }
.muted { color: var(--muted); } .small { font-size: 12px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; }
.kpis { display: flex; flex-wrap: wrap; gap: 12px; margin: 14px 0; }
.kpi { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px; min-width: 150px; }
.kpi .v { font-size: 22px; font-weight: 600; } .kpi .l { font-size: 12px; color: var(--muted); }
.stage { display: inline-block; font-size: 20px; font-weight: 700; color: #fff; background: var(--accent);
         border-radius: 8px; padding: 8px 14px; }
.chip { display: inline-block; border-radius: 10px; padding: 1px 9px; font-size: 12px; font-weight: 600; color: #fff;
        white-space: nowrap; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { border-bottom: 1px solid var(--line); padding: 5px 7px; text-align: left; vertical-align: top; }
th { background: var(--panel); font-weight: 600; position: sticky; top: 0; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.bar { background: #e4e7eb; border-radius: 3px; height: 9px; width: 110px; display: inline-block; vertical-align: middle; }
.bar > span { display: block; height: 9px; border-radius: 3px; background: var(--accent); }
.heat td { text-align: center; font-size: 11px; padding: 3px 2px; min-width: 30px; border: 1px solid #fff; }
.heat th.rot { height: 90px; white-space: nowrap; vertical-align: bottom; padding: 0 2px; }
.heat th.rot > div { transform: rotate(-60deg); width: 22px; transform-origin: left bottom; margin-left: 12px; }
.na { background: repeating-linear-gradient(45deg, #f0f0f0, #f0f0f0 4px, #e3e3e3 4px, #e3e3e3 8px); color: #7b8794; }
.warn { background: #fff8e1; border: 1px solid #f0d58c; border-radius: 6px; padding: 8px 12px; margin: 10px 0; }
footer { margin-top: 32px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--line); padding-top: 10px; }
@media print { body { padding: 0; } th { position: static; } .panel, .kpi { break-inside: avoid; } }
"""


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def is_num(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def score_colour(score) -> Tuple[str, str]:
    """Background and text colour for a 0 to 1 score."""
    if not is_num(score):
        return "", ""
    i = int(round(float(np.clip(score, 0, 1)) * (len(_SCALE) - 1)))
    return _SCALE[i], ("#ffffff" if i >= 5 else "#1f2933")


def chip(verdict: str) -> str:
    colour = VERDICT_COLOURS.get(verdict, "#8C8C8C")
    return f'<span class="chip" style="background:{colour}">{esc(verdict)}</span>'


def fmt_value(value, unit: str) -> str:
    if not is_num(value):
        return "n/a"
    v = float(value)
    if unit == "proportion":
        return f"{v * 100:.1f}%"
    if unit == "minutes":
        return f"{v:.0f} min"
    if unit == "hours":
        return f"{v:.1f} h"
    if unit in ("count", "ratio", "index", "absolute difference"):
        return f"{v:.2f}" if unit != "absolute difference" else f"{v * 100:.1f} pts"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:.2g}" if abs(v) < 1 else f"{v:.1f}"


def fmt_ci(lo, hi, unit: str) -> str:
    if not (is_num(lo) and is_num(hi)):
        return ""
    return f"{fmt_value(lo, unit)} to {fmt_value(hi, unit)}"


def score_bar(score) -> str:
    if not is_num(score):
        return '<span class="muted small">not scored</span>'
    pct = float(np.clip(score, 0, 1)) * 100
    return f'<span class="bar" title="score {score:.2f}"><span style="width:{pct:.0f}%"></span></span> ' \
           f'<span class="small">{score:.2f}</span>'


def page(title: str, body: str) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{esc(title)}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>')


def radar_svg(labels: Sequence[str], values: Sequence[Optional[float]], size: int = 320) -> str:
    """Radar chart of 0 to 1 values; missing values are drawn as open markers at the centre."""
    n = len(labels)
    if n < 3:
        return ""
    width = size + 200
    cx, cy = width / 2, size / 2
    r = size / 2 - 34
    parts: List[str] = [f'<svg viewBox="0 0 {width} {size}" width="100%" style="max-width:{width}px" role="img" '
                        f'aria-label="Dimension scores">']
    for ring in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{cx + r * ring * math.sin(2 * math.pi * i / n):.1f},"
                       f"{cy - r * ring * math.cos(2 * math.pi * i / n):.1f}" for i in range(n))
        parts.append(f'<polygon points="{pts}" fill="none" stroke="#d9e2ec" stroke-width="1"/>')
    for i, lab in enumerate(labels):
        a = 2 * math.pi * i / n
        x, y = cx + r * math.sin(a), cy - r * math.cos(a)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#d9e2ec"/>')
        lx, ly = cx + (r + 14) * math.sin(a), cy - (r + 14) * math.cos(a)
        anchor = "middle" if abs(math.sin(a)) < 0.2 else ("start" if math.sin(a) > 0 else "end")
        v = values[i]
        txt = f"{esc(lab)} ({v:.2f})" if is_num(v) else f"{esc(lab)} (n/a)"
        parts.append(f'<text x="{lx:.1f}" y="{ly + 4:.1f}" font-size="10" text-anchor="{anchor}" '
                     f'fill="#3e4c59">{txt}</text>')
    pts = []
    for i, v in enumerate(values):
        a = 2 * math.pi * i / n
        rr = r * (float(v) if is_num(v) else 0.0)
        pts.append(f"{cx + rr * math.sin(a):.1f},{cy - rr * math.cos(a):.1f}")
    parts.append(f'<polygon points="{" ".join(pts)}" fill="rgba(33,113,181,0.25)" stroke="#2171b5" stroke-width="2"/>')
    for i, v in enumerate(values):
        a = 2 * math.pi * i / n
        rr = r * (float(v) if is_num(v) else 0.0)
        fill = "#2171b5" if is_num(v) else "#ffffff"
        parts.append(f'<circle cx="{cx + rr * math.sin(a):.1f}" cy="{cy - rr * math.cos(a):.1f}" r="3.2" '
                     f'fill="{fill}" stroke="#2171b5"/>')
    parts.append("</svg>")
    return "".join(parts)


def ladder_svg(stages: Iterable[Tuple[int, str, Optional[float], float, bool]], threshold: float,
               width: int = 560) -> str:
    """Stage ladder: one bar per stage with its mean score and the threshold."""
    rows = list(stages)
    h = 30 * len(rows) + 24
    x0, bw = 250, width - 380
    out = [f'<svg viewBox="0 0 {width} {h}" width="100%" style="max-width:{width}px" role="img" '
           f'aria-label="Maturity stages">']
    for i, (stage, label, score, assessable, achieved) in enumerate(reversed(rows)):
        y = 8 + i * 30
        out.append(f'<text x="0" y="{y + 14}" font-size="11" fill="#1f2933">Stage {stage}: {esc(label)}</text>')
        out.append(f'<rect x="{x0}" y="{y}" width="{bw}" height="18" fill="#e4e7eb" rx="3"/>')
        if is_num(score):
            colour = "#2171b5" if achieved else "#9ecae1"
            out.append(f'<rect x="{x0}" y="{y}" width="{bw * float(np.clip(score, 0, 1)):.1f}" height="18" '
                       f'fill="{colour}" rx="3"/>')
            txt = f"{score:.2f}" + ("" if assessable >= 0.999 else f" ({assessable:.0%} assessed)")
        else:
            txt = "not assessable"
        out.append(f'<text x="{x0 + bw + 6}" y="{y + 14}" font-size="10" fill="#3e4c59">{txt}</text>')
    tx = x0 + bw * threshold
    out.append(f'<line x1="{tx:.1f}" y1="2" x2="{tx:.1f}" y2="{h - 14}" stroke="#D55E00" stroke-dasharray="4,3"/>')
    out.append(f'<text x="{tx:.1f}" y="{h - 2}" font-size="10" text-anchor="middle" fill="#D55E00">'
               f'threshold {threshold:.2f}</text>')
    out.append("</svg>")
    return "".join(out)
