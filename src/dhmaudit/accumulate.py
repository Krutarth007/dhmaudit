"""Streaming accumulation of per-encounter statistics.

The engine never holds the event stream in memory. Each chunk is reduced to
additive per-encounter counters (stored in dense NumPy arrays indexed by
encounter position), hourly presence bit masks for tracked concepts, and a
few small group-level tables. Memory therefore grows with the number of
encounters, not with the number of events, and billions of events can be
processed on an ordinary laptop.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import re

import numpy as np
import pandas as pd

from . import concepts as C
from .config import AuditConfig
from .schema import (
    CODABLE_DOMAINS, DOMAIN_INDEX, DOMAINS, NO_LINK, STANDARD_CODE_SYSTEMS, STREAM_INDEX, STREAMS, UNTIMED_DOMAINS,
)
from .units import CONVERSIONS, KNOWN_UNITS, normalise_units

COUNTERS: Tuple[str, ...] = (
    "n_events", "n_timeable", "n_timeable_timed", "n_tcheck", "n_tbound", "n_reskn", "n_fine",
    "n_numexp", "n_numok", "n_val", "n_struct",
    "n_labev", "n_labunit", "n_labunit_rec",
    "n_plchk", "n_plok", "n_plamb",
    "n_digit", "n_digit05", "n_dup",
    "n_codable", "n_coded", "n_stdcode", "n_dxcoded",
    "n_doc_entry", "n_doc_late", "n_doc_retro", "n_doc_early",
    "n_lab_entry", "n_lab_slow",
    "n_updknown", "n_updated",
    "n_vstream", "n_vdevice",
    "n_clock", "n_onhour",
    "n_admin", "n_admin_vknown", "n_admin_ver", "n_admin_oknown", "n_admin_order", "n_admin_status",
    "n_charted", "n_lab_core", "n_vwin",
    "n_admin_sknown", "n_dupchk", "n_vwin_fine",
)

#: Latency histogram bin edges in minutes (open-ended first and last bins).
LATENCY_EDGES = np.array(
    [-np.inf, -5, 0, 1, 2, 5, 10, 15, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1080, 1440, 2880, 4320,
     10080, np.inf]
)
N_BINS = len(LATENCY_EDGES) - 1

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount(x: np.ndarray) -> np.ndarray:
    """Number of set bits of each element of an unsigned integer array."""
    x = np.ascontiguousarray(x)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int64)
    width = x.dtype.itemsize
    return _POP8[x.view(np.uint8)].reshape(x.shape + (width,)).sum(-1).astype(np.int64)


_LETTER = re.compile(r"[^\W\d_]")


def window_bits(n_bits: np.ndarray, dtype=np.uint64) -> np.ndarray:
    """Masks with the lowest ``n_bits`` bits set (vectorised, safe for 64)."""
    width = np.dtype(dtype).itemsize * 8
    n = np.clip(np.asarray(n_bits, dtype=np.int64), 0, width)
    out = np.zeros(n.shape, dtype=dtype)
    full = n >= width
    part = (n > 0) & ~full
    out[full] = np.iinfo(dtype).max
    out[part] = (np.left_shift(np.ones(part.sum(), dtype=dtype), n[part].astype(dtype)) - dtype(1))
    return out


def _codes(series: Optional[pd.Series], categories: Tuple[str, ...], n: int, default: int) -> np.ndarray:
    if series is None:
        return np.full(n, default, dtype=np.int16)
    if isinstance(series.dtype, pd.CategoricalDtype) and tuple(series.cat.categories) == categories:
        codes = series.cat.codes.to_numpy().astype(np.int16)
    else:
        codes = pd.Categorical(series.astype(object), categories=list(categories)).codes.astype(np.int16)
    codes[codes < 0] = default
    return codes


def _float(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    if col not in df.columns:
        return np.full(n, np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def _present(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    if col not in df.columns:
        return np.zeros(n, dtype=bool)
    s = df[col]
    mask = s.notna().to_numpy()
    if (s.dtype == object or pd.api.types.is_string_dtype(s)) and mask.any():
        mask = mask & (s.astype(str).str.len() > 0).to_numpy()
    return mask


@dataclass
class EncounterStats:
    """Result of accumulation: per-encounter counters and derived metrics."""

    counters: Dict[str, np.ndarray]
    derived: Dict[str, np.ndarray]
    domain_counts: np.ndarray
    group_codes: np.ndarray
    group_table: pd.DataFrame
    hist_doc: np.ndarray
    hist_lab: np.ndarray
    unit_counts: Dict[Tuple[int, int, str], int]
    labels: Set[Tuple[int, int, object]]
    total_events: int
    unlinked_events: int
    table_rows: Dict[str, int] = field(default_factory=dict)
    stream_rows: Dict[str, int] = field(default_factory=dict)
    domain_rows: Dict[str, int] = field(default_factory=dict)


class Accumulator:
    """Reduce event chunks to per-encounter statistics."""

    def __init__(self, encounters: pd.DataFrame, config: AuditConfig) -> None:
        self.cfg = config
        self.enc = encounters
        self.index = pd.Index(encounters["encounter_id"])
        if not self.index.is_unique:
            raise ValueError("encounter_id must be unique")
        self.n = len(encounters)
        self.los = encounters["los_h"].to_numpy(dtype=float)
        self.clock = encounters["t0_clock_min"].to_numpy(dtype=float)
        missing = [g for g in config.group_by if g not in encounters.columns]
        if missing:
            raise ValueError(f"group_by columns not in the encounter table: {missing}")
        keys = encounters[list(config.group_by)].astype(object).where(encounters[list(config.group_by)].notna(),
                                                                       "(missing)")
        self.group_codes, uniques = pd.factorize(pd.MultiIndex.from_frame(keys), sort=True)
        self.group_table = pd.DataFrame(list(uniques), columns=list(config.group_by))
        self.n_groups = len(self.group_table)

        self.c: Dict[str, np.ndarray] = {name: np.zeros(self.n) for name in COUNTERS}
        self.dom = np.zeros((self.n, len(DOMAINS)))
        n_concepts = len(C.CONCEPT_KEYS)
        self.track = C.TRACKED_CONCEPTS
        self.track_lut = np.full(n_concepts + 1, -1, dtype=np.int64)
        for i, key in enumerate(self.track):
            self.track_lut[C.CONCEPT_INDEX[key]] = i
        self.masks = np.zeros((self.n, len(self.track), 2), dtype=np.uint64)
        self.labdays = np.zeros(self.n, dtype=np.uint32)
        self.cpresent = np.zeros((self.n, len(self.track)), dtype=bool)

        def flag(keys):
            lut = np.zeros(n_concepts + 1, dtype=bool)
            for k in keys:
                lut[C.CONCEPT_INDEX[k]] = True
            return lut

        self.is_core_vital = flag(C.CORE_VITALS)
        self.is_core_lab = flag(C.CORE_LABS)
        self.is_integer = flag(C.INTEGER_VALUED)
        self.low = np.array([c.low for c in C.CONCEPTS] + [np.nan])
        self.high = np.array([c.high for c in C.CONCEPTS] + [np.nan])
        self.has_range = np.isfinite(self.low) & np.isfinite(self.high)
        self.conv = {
            (C.CONCEPT_INDEX[concept], unit): so
            for concept, units in CONVERSIONS.items() for unit, so in units.items()
        }
        self.alt_conv = {
            C.CONCEPT_INDEX[concept]: [so for unit, so in units.items() if unit != C.CONCEPT_BY_KEY[concept].unit]
            for concept, units in CONVERSIONS.items()
        }
        self.hist_doc = np.zeros((self.n_groups, N_BINS), dtype=np.int64)
        self.hist_lab = np.zeros((self.n_groups, N_BINS), dtype=np.int64)
        self.unit_counts: Counter = Counter()
        self.labels: Set[Tuple[int, int, object]] = set()
        self.user_parts: List[np.ndarray] = []
        self.user_size = 0
        self.user_codes: Dict[object, int] = {}
        self.table_rows: Counter = Counter()
        self.stream_rows: Counter = Counter()
        self.domain_rows: Counter = Counter()
        self.total = 0
        self.unlinked = 0
        self._domain_codes = {name: DOMAIN_INDEX[name] for name in DOMAINS}
        self._untimed = np.array([DOMAIN_INDEX[d] for d in UNTIMED_DOMAINS])
        self._codable = np.array([DOMAIN_INDEX[d] for d in CODABLE_DOMAINS])

    # ------------------------------------------------------------------
    def _add(self, name: str, e: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        if mask is None:
            self.c[name] += np.bincount(e, minlength=self.n)
        elif mask.any():
            self.c[name] += np.bincount(e[mask], minlength=self.n)

    def update(self, df: pd.DataFrame) -> None:
        """Add one canonical event chunk."""
        n0 = len(df)
        if n0 == 0:
            return
        self.total += n0
        if "source_table" in df.columns:
            self.table_rows.update(df["source_table"].astype(str).value_counts().to_dict())
        e = self.index.get_indexer(df["encounter_id"])
        linked = e >= 0
        if not linked.all():
            self.unlinked += int((~linked).sum())
            df = df[linked]
            e = e[linked]
        n = len(df)
        if n == 0:
            return
        e = e.astype(np.int64)
        cfg = self.cfg
        D = DOMAIN_INDEX
        d = _codes(df["domain"] if "domain" in df.columns else None, DOMAINS, n, D["other"])
        s = _codes(df["stream"] if "stream" in df.columns else None, STREAMS, n, STREAM_INDEX["unknown"])
        concept = C.concept_codes(df["concept"] if "concept" in df.columns else None, n).astype(np.int64)
        cidx = np.where(concept >= 0, concept, len(C.CONCEPT_KEYS))
        self.domain_rows.update(dict(zip(*np.unique(d, return_counts=True))))
        self.stream_rows.update(dict(zip(*np.unique(s, return_counts=True))))

        t = _float(df, "t_event_h", n)
        te = _float(df, "t_entry_h", n)
        tu = _float(df, "t_update_h", n)
        vnum = _float(df, "value_num", n)
        res = _float(df, "time_res_min", n)
        verified = _float(df, "verified", n)
        unit_std = _float(df, "unit_std", n)
        vtext = _present(df, "value_text", n)
        code_present = _present(df, "code", n)
        status_present = _present(df, "status", n)
        if "code_system" in df.columns:
            code_std = df["code_system"].isin(STANDARD_CODE_SYSTEMS).to_numpy() & code_present
        else:
            code_std = np.zeros(n, dtype=bool)
        tokens = normalise_units(df["unit"]) if "unit" in df.columns else pd.Series([None] * n, dtype=object)
        tok = tokens.to_numpy()
        unit_present = tokens.notna().to_numpy()
        if "unit_implied" in df.columns:
            implied = normalise_units(df["unit_implied"]).to_numpy()
            tok_interp = np.where(unit_present, tok, implied)
        else:
            tok_interp = tok

        timed = ~np.isnan(t)
        vnum_ok = ~np.isnan(vnum)
        g = self.group_codes[e]
        # events known only to a coarse interval (for example a date) are positioned at its midpoint
        coarse = timed & ~np.isnan(res) & (res > cfg.coarse_time_minutes)
        t_pos = np.where(coarse, t + np.nan_to_num(res) / 120.0, t)

        # -- general and temporal conformance --------------------------
        self._add("n_events", e)
        self.dom += np.bincount(e * len(DOMAINS) + d, minlength=self.n * len(DOMAINS)).reshape(self.n, len(DOMAINS))
        timeable = ~np.isin(d, self._untimed)
        self._add("n_timeable", e, timeable)
        self._add("n_timeable_timed", e, timeable & timed)
        los_e = self.los[e]
        tcheck = timed & ~np.isnan(los_e)
        self._add("n_tcheck", e, tcheck)
        self._add("n_tbound", e,
                  tcheck & (t_pos >= -cfg.temporal_pre_hours) & (t_pos <= los_e + cfg.temporal_post_hours))
        reskn = ~np.isnan(res)
        self._add("n_reskn", e, reskn)
        self._add("n_fine", e, reskn & (res <= 60))

        # -- values ----------------------------------------------------
        num_expected = concept >= 0
        self._add("n_numexp", e, num_expected)
        self._add("n_numok", e, num_expected & vnum_ok)
        valued = vnum_ok | vtext | code_present
        self._add("n_val", e, valued)
        listed = self._label_text(df, vtext & ~vnum_ok & ~code_present & (d != D["note"]))
        self._add("n_struct", e, valued & (vnum_ok | code_present | listed))
        is_lab = d == D["lab"]
        self._add("n_labev", e, is_lab)
        self._add("n_labunit", e, is_lab & unit_present)
        recognised = unit_present & (pd.Series(tok).isin(KNOWN_UNITS).to_numpy() | (unit_std == 1))
        self._add("n_labunit_rec", e, is_lab & recognised)

        # -- plausibility --------------------------------------------------
        plchk = (concept >= 0) & vnum_ok & self.has_range[cidx]
        if plchk.any():
            ok, amb = self._plausibility(concept[plchk], vnum[plchk], tok_interp[plchk])
            ep = e[plchk]
            self.c["n_plchk"] += np.bincount(ep, minlength=self.n)
            if ok.any():
                self.c["n_plok"] += np.bincount(ep[ok], minlength=self.n)
            if amb.any():
                self.c["n_plamb"] += np.bincount(ep[amb], minlength=self.n)

        # -- capture signatures -------------------------------------------
        rounded = np.round(vnum)
        dig = self.is_integer[cidx] & vnum_ok & (vnum >= 10) & (np.abs(vnum - rounded) < 1e-6)
        self._add("n_digit", e, dig)
        self._add("n_digit05", e, dig & (np.mod(rounded, 5) == 0))
        dupcand = timed & (vnum_ok | vtext) & ~coarse
        self._add("n_dupchk", e, dupcand)
        if dupcand.any():
            key = pd.DataFrame({"e": e[dupcand], "t": t[dupcand], "v": vnum[dupcand]})
            if "variable" in df.columns:
                key["var"] = df["variable"].to_numpy()[dupcand]
            if "value_text" in df.columns:
                key["txt"] = df["value_text"].to_numpy()[dupcand]
            dup = key.duplicated().to_numpy()
            if dup.any():
                self.c["n_dup"] += np.bincount(e[dupcand][dup], minlength=self.n)

        # -- coding --------------------------------------------------------
        codable = np.isin(d, self._codable)
        self._add("n_codable", e, codable)
        self._add("n_coded", e, codable & code_present)
        self._add("n_stdcode", e, codable & code_std)
        self._add("n_dxcoded", e, (d == D["diagnosis"]) & code_std)

        # -- timeliness ------------------------------------------------------
        entry_ok = timed & ~np.isnan(te)
        if entry_ok.any():
            lat = (te - t) * 60.0
            charted = s == STREAM_INDEX["charted"]
            doc = entry_ok & charted
            if doc.any():
                self._add("n_doc_entry", e, doc)
                self._add("n_doc_late", e, doc & (lat > cfg.late_minutes))
                self._add("n_doc_retro", e, doc & (lat > cfg.retrospective_minutes))
                self._add("n_doc_early", e, doc & (lat < -cfg.early_minutes))
                bins = np.clip(np.searchsorted(LATENCY_EDGES, lat[doc], side="right") - 1, 0, N_BINS - 1)
                self.hist_doc += np.bincount(g[doc] * N_BINS + bins,
                                             minlength=self.n_groups * N_BINS).reshape(self.n_groups, N_BINS)
            labent = entry_ok & is_lab & ((s == STREAM_INDEX["interface"]) | (s == STREAM_INDEX["unknown"]))
            if labent.any():
                self._add("n_lab_entry", e, labent)
                self._add("n_lab_slow", e, labent & (lat > cfg.lab_slow_minutes))
                bins = np.clip(np.searchsorted(LATENCY_EDGES, lat[labent], side="right") - 1, 0, N_BINS - 1)
                self.hist_lab += np.bincount(g[labent] * N_BINS + bins,
                                             minlength=self.n_groups * N_BINS).reshape(self.n_groups, N_BINS)
        updk = ~np.isnan(tu) & ~np.isnan(te)
        self._add("n_updknown", e, updk)
        self._add("n_updated", e, updk & (tu > te + 1.0 / 60.0))

        # -- capture stream ----------------------------------------------------
        vit = d == D["vital"]
        dev = s == STREAM_INDEX["device"]
        self._add("n_vstream", e, vit & (dev | (s == STREAM_INDEX["charted"])))
        self._add("n_vdevice", e, vit & dev)
        cv = self.is_core_vital[cidx]
        clk = self.clock[e]
        clock_ok = cv & timed & ~dev & ~np.isnan(clk) & (np.isnan(res) | (res <= 1))
        if clock_ok.any():
            minute = np.mod(clk[clock_ok] + t[clock_ok] * 60.0, 60.0)
            onhour = (minute < 0.5) | (minute > 59.5)
            self._add("n_clock", e, clock_ok)
            eo = e[clock_ok]
            if onhour.any():
                self.c["n_onhour"] += np.bincount(eo[onhour], minlength=self.n)

        # -- medication administration -------------------------------------------
        adm = d == D["med_admin"]
        if adm.any():
            self._add("n_admin", e, adm)
            self._add("n_admin_vknown", e, adm & ~np.isnan(verified))
            self._add("n_admin_ver", e, adm & (verified == 1))
            if "order_ref" in df.columns:
                order = df["order_ref"]
                known = adm & order.notna().to_numpy()
                self._add("n_admin_oknown", e, known)
                self._add("n_admin_order", e, known & (order.astype(object) != NO_LINK).to_numpy())
            if "status" in df.columns:
                self._add("n_admin_sknown", e, adm)
                self._add("n_admin_status", e, adm & status_present)

        # -- workload and windows ---------------------------------------------------
        self._add("n_charted", e, s == STREAM_INDEX["charted"])
        self._add("n_lab_core", e, self.is_core_lab[cidx] & vnum_ok)
        W = cfg.window_hours
        observed = vnum_ok | vtext
        in_window = timed & (t_pos >= 0) & (t_pos < W) & observed
        self._add("n_vwin", e, cv & in_window)
        self._add("n_vwin_fine", e, cv & in_window & ~coarse)
        tr = self.track_lut[cidx]
        sel = (tr >= 0) & in_window
        csel = sel & coarse
        if csel.any():
            self.cpresent[e[csel], tr[csel]] = True
        sel = sel & ~coarse
        if sel.any():
            bit = np.floor(t[sel]).astype(np.int64)
            other = (s[sel] != STREAM_INDEX["device"]).astype(np.int64)
            key = (e[sel] * len(self.track) + tr[sel]) * 2 + other
            self._or_into(self.masks.reshape(-1), key, np.left_shift(np.uint64(1), bit.astype(np.uint64)))
        labsel = self.is_core_lab[cidx] & timed & (t_pos >= 0) & (t_pos < cfg.lab_window_days * 24) & vnum_ok
        if labsel.any():
            day = np.floor(t_pos[labsel] / 24.0).astype(np.int64)
            self._or_into(self.labdays, e[labsel], np.left_shift(np.uint32(1), day.astype(np.uint32)))

        # -- users, units and labels --------------------------------------------------
        if "user_id" in df.columns:
            users = df["user_id"]
            um = users.notna().to_numpy()
            if um.any():
                local, uniq = pd.factorize(users[um].astype(str))
                mapping = np.empty(len(uniq), dtype=np.int64)
                for i, u in enumerate(uniq):
                    code = self.user_codes.get(u)
                    if code is None:
                        code = len(self.user_codes)
                        self.user_codes[u] = code
                    mapping[i] = code
                keys = np.unique(e[um] * (1 << 32) + mapping[local])
                self.user_parts.append(keys)
                self.user_size += keys.size
                if self.user_size > 5_000_000:
                    merged = np.unique(np.concatenate(self.user_parts))
                    self.user_parts = [merged]
                    self.user_size = merged.size
        unit_sel = self.is_core_lab[cidx] & unit_present
        if unit_sel.any():
            counts = pd.DataFrame({"g": g[unit_sel], "c": concept[unit_sel], "u": tok[unit_sel]}).value_counts()
            for (gg, cc, uu), cnt in counts.items():
                self.unit_counts[(int(gg), int(cc), uu)] += int(cnt)
        if "variable" in df.columns:
            lab_sel = (concept >= 0) & _present(df, "variable", n)
            if lab_sel.any():
                frame = pd.DataFrame({"g": g[lab_sel], "c": concept[lab_sel],
                                      "v": df["variable"].to_numpy()[lab_sel]}).drop_duplicates()
                self.labels.update(map(tuple, frame.itertuples(index=False, name=None)))

    @staticmethod
    def _or_into(target: np.ndarray, keys: np.ndarray, bits: np.ndarray) -> None:
        order = np.argsort(keys, kind="stable")
        ks = keys[order]
        bs = bits[order]
        uniq, start = np.unique(ks, return_index=True)
        reduced = np.bitwise_or.reduceat(bs, start)
        target[uniq] |= reduced.astype(target.dtype)

    def _label_text(self, df: pd.DataFrame, candidate: np.ndarray) -> np.ndarray:
        """Flag text values that are short labels (as produced by pick lists) rather than free text.

        The rule looks at each value on its own, so results do not depend on how
        events are split into chunks."""
        out = np.zeros(len(df), dtype=bool)
        if not candidate.any() or "value_text" not in df.columns:
            return out
        idx = np.flatnonzero(candidate)
        limit = int(self.cfg.value_label_max_chars)
        # a label is short and contains a letter (any script); numbers typed into text fields are not labels
        out[idx] = np.fromiter(
            (len(t) <= limit and _LETTER.search(t) is not None
             for t in (str(x).strip() for x in df["value_text"].to_numpy()[idx])),
            dtype=bool, count=idx.size)
        return out

    def _plausibility(self, concept: np.ndarray, value: np.ndarray, tokens: np.ndarray):
        tok_codes, tok_uniques = pd.factorize(pd.Series(tokens, dtype=object))
        n_tok = len(tok_uniques) + 1
        pair = concept * n_tok + (tok_codes + 1)
        uniq_pairs, inverse = np.unique(pair, return_inverse=True)
        scale = np.full(len(uniq_pairs), np.nan)
        offset = np.zeros(len(uniq_pairs))
        for i, p in enumerate(uniq_pairs):
            cc, tc = divmod(int(p), n_tok)
            unit = tok_uniques[tc - 1] if tc > 0 else None
            so = self.conv.get((cc, unit)) if unit is not None else None
            if so is not None:
                scale[i], offset[i] = so
        sc, of = scale[inverse], offset[inverse]
        known = ~np.isnan(sc)
        canonical = np.where(known, value * np.where(known, sc, 1.0) + of, value)
        lo, hi = self.low[concept], self.high[concept]
        ok = (canonical >= lo) & (canonical <= hi)
        amb = np.zeros(value.shape, dtype=bool)
        cand = ~ok & ~known
        if cand.any():
            for cc in np.unique(concept[cand]):
                sel = cand & (concept == cc)
                for s_, o_ in self.alt_conv.get(int(cc), []):
                    alt = value * s_ + o_
                    amb |= sel & (alt >= lo) & (alt <= hi)
        return ok, amb

    # ------------------------------------------------------------------
    def finalize(self) -> EncounterStats:
        cfg = self.cfg
        W = cfg.window_hours
        los = self.los
        eff_w = np.where(np.isnan(los), W, np.clip(np.ceil(np.maximum(los, 0)), 0, W)).astype(np.int64)
        cov_ok = eff_w >= max(cfg.min_window_hours, 1)
        wb = window_bits(eff_w)
        any_mask = self.masks[:, :, 0] | self.masks[:, :, 1]
        within = any_mask & wb[:, None]
        present = (within != 0) | (self.cpresent & (eff_w >= 1)[:, None])
        # hour-level continuity needs hour-level times; encounters whose vital signs are
        # all known only to a coarser interval are not assessable for it
        cont_ok = cov_ok & ~((self.c["n_vwin_fine"] == 0) & (self.c["n_vwin"] > 0))
        # when most vital signs of a group are timed only coarsely, hour-level continuity is not
        # assessable for any of its encounters (otherwise only encounters without vital signs,
        # scored as zero, would remain)
        fine_g = np.bincount(self.group_codes, weights=self.c["n_vwin_fine"].astype(float), minlength=self.n_groups)
        all_g = np.bincount(self.group_codes, weights=self.c["n_vwin"].astype(float), minlength=self.n_groups)
        coarse_group = (all_g > 0) & (fine_g < 0.5 * all_g)
        cont_ok &= ~coarse_group[self.group_codes]
        ti = {k: i for i, k in enumerate(self.track)}
        cv = [ti[k] for k in C.CORE_VITALS]
        cl = [ti[k] for k in C.CORE_LABS]
        ai = [ti[k] for k in cfg.ai_features if k in ti]
        has_window = eff_w >= 1
        nan = np.full(self.n, np.nan)

        derived: Dict[str, np.ndarray] = {}
        derived["core_vital_presence"] = np.where(has_window, present[:, cv].mean(1), nan)
        derived["core_lab_presence"] = np.where(has_window, present[:, cl].mean(1), nan)
        pop = popcount(within).astype(float)
        hourly = pop[:, cv] / np.maximum(eff_w, 1)[:, None]
        derived["vital_hourly_coverage"] = np.where(cont_ok, hourly.mean(1), nan)
        union = np.bitwise_or.reduce(within[:, cv], axis=1)
        derived["longest_vital_gap_h"] = np.where(cont_ok, self._longest_gap(union, eff_w), nan)
        derived["vital_density_per_h"] = np.where(cov_ok, self.c["n_vwin"] / np.maximum(eff_w, 1), nan)
        dev = self.masks[:, cv, 0] & wb[:, None]
        oth = self.masks[:, cv, 1] & wb[:, None]
        dev_bits = popcount(dev).sum(1).astype(float)
        both_bits = popcount(dev & oth).sum(1).astype(float)
        derived["redundant_capture"] = np.where(dev_bits > 0, both_bits / np.where(dev_bits > 0, dev_bits, 1), nan)
        feat = present[:, ai].mean(1) if ai else nan
        derived["feature_availability"] = np.where(cov_ok, feat, nan)
        died = self.enc["died"].to_numpy(dtype=float)
        ready = (feat >= cfg.model_ready_threshold) & ~np.isnan(died)
        derived["model_ready"] = np.where(cov_ok, ready.astype(float), nan)
        D = cfg.lab_window_days
        eff_d = np.where(np.isnan(los), D, np.clip(np.ceil(np.maximum(los, 0) / 24.0), 1, D)).astype(np.int64)
        db = window_bits(eff_d, np.uint32)
        derived["lab_daily_coverage"] = popcount(self.labdays & db) / np.maximum(eff_d, 1)
        if self.user_parts:
            keys = np.unique(np.concatenate(self.user_parts))
            n_users = np.bincount((keys >> 32).astype(np.int64), minlength=self.n).astype(float)
        else:
            n_users = nan.copy()
        derived["n_users"] = n_users
        los_days = np.where(los > 0, los / 24.0, nan)
        derived["los_days"] = los_days
        return EncounterStats(
            counters=self.c, derived=derived, domain_counts=self.dom, group_codes=self.group_codes,
            group_table=self.group_table, hist_doc=self.hist_doc, hist_lab=self.hist_lab,
            unit_counts=dict(self.unit_counts), labels=self.labels, total_events=self.total,
            unlinked_events=self.unlinked, table_rows=dict(self.table_rows),
            stream_rows={STREAMS[int(k)]: int(v) for k, v in self.stream_rows.items()},
            domain_rows={DOMAINS[int(k)]: int(v) for k, v in self.domain_rows.items()},
        )

    @staticmethod
    def _longest_gap(mask: np.ndarray, eff_w: np.ndarray) -> np.ndarray:
        run = np.zeros(mask.shape[0], dtype=np.int64)
        best = np.zeros(mask.shape[0], dtype=np.int64)
        for k in range(int(eff_w.max()) if eff_w.size else 0):
            bit = (mask >> np.uint64(k)) & np.uint64(1)
            empty = (bit == 0) & (k < eff_w)
            run = np.where(empty, run + 1, 0)
            best = np.maximum(best, run)
        return best.astype(float)
