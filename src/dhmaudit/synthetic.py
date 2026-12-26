"""Synthetic multi-site data with known digital maturity.

Every site receives a latent maturity between 0 and 1 that drives how its
data are captured: device integration, charting frequency and delay,
manual rounding, laboratory coverage, unit and coding standards, barcode
verification, implausible and duplicate records and documentation gaps that
affect some population groups more than others. Because the truth is known,
the generator is used for demonstrations, teaching, unit tests and for
checking that the indicators recover the latent maturity ordering.

No real patient data are used or imitated.
"""

from __future__ import annotations

from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .adapters.base import DataSource
from .schema import NO_LINK

_VITALS = (  # concept, mean, sd, integer
    ("heart_rate", 88, 16, True), ("resp_rate", 19, 5, True), ("spo2", 96, 2.5, True), ("sbp", 122, 20, True),
    ("dbp", 65, 12, True), ("temperature", 37.0, 0.6, False),
)
_LABS = (  # concept, mean, sd, canonical unit, alternative unit, factor to alternative, LOINC
    ("creatinine", 1.2, 0.6, "mg/dL", "umol/L", 88.42, "2160-0"),
    ("sodium", 139, 4, "mmol/L", "mEq/L", 1.0, "2951-2"),
    ("potassium", 4.1, 0.5, "mmol/L", "mEq/L", 1.0, "2823-3"),
    ("haemoglobin", 10.5, 2.0, "g/dL", "g/L", 10.0, "718-7"),
    ("wbc", 11.0, 4.0, "K/uL", "10^9/L", 1.0, "6690-2"),
    ("platelets", 210, 80, "K/uL", "10^9/L", 1.0, "777-3"),
    ("glucose", 135, 40, "mg/dL", "mmol/L", 1 / 18.016, "2345-7"),
    ("lactate", 1.8, 1.0, "mmol/L", "mg/dL", 9.008, "2524-7"),
)
_ICD10 = ("A41.9", "J18.9", "N17.9", "I50.9", "J96.0", "E11.9", "I10", "K92.2", "R65.21", "I21.4")
_DRUGS = (("norepinephrine", "7512"), ("piperacillin-tazobactam", "74169"), ("heparin", "5224"),
          ("furosemide", "4603"), ("insulin", "5856"), ("propofol", "8782"), ("vancomycin", "11124"))


def make_synthetic(n_sites: int = 12, encounters_per_site: Tuple[int, int] = (60, 220), hours: int = 48,
                   maturity: Optional[Sequence[float]] = None, seed: int = 0
                   ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate (events, encounters, sites) in the canonical schema."""
    rng = np.random.default_rng(seed)
    if maturity is None:
        maturity = np.linspace(0.1, 0.95, n_sites)
        rng.shuffle(maturity)
    maturity = np.asarray(maturity, dtype=float)
    n_sites = len(maturity)
    enc_parts, ev_parts, site_rows = [], [], []
    next_id = 100000
    for s, m in enumerate(maturity):
        site = f"S{s + 1:02d}"
        n = int(rng.integers(encounters_per_site[0], encounters_per_site[1] + 1))
        ids = np.arange(next_id, next_id + n)
        next_id += n
        los = np.clip(rng.lognormal(np.log(70), 0.7, n), 6, 600)
        age = np.clip(rng.normal(62, 16, n), 18, 98).round()
        sex = rng.choice(["F", "M"], n)
        sex = np.where(rng.random(n) < (1 - m) * 0.08, None, sex)
        group = rng.choice(["A", "B", "C"], n, p=[0.55, 0.3, 0.15])
        logit = -4.2 + 0.04 * (age - 60) + rng.normal(0, 0.6, n)
        risk = 1 / (1 + np.exp(-logit))
        died = (rng.random(n) < risk).astype(float)
        died[rng.random(n) < (1 - m) * 0.12] = np.nan
        has_score = rng.random() < 0.3 + 0.7 * m
        enc_parts.append(pd.DataFrame({
            "encounter_id": ids, "site_id": site, "patient_id": [f"P{i}" for i in ids],
            "unit_id": rng.choice(["MICU", "SICU", "CCU"], n), "period": rng.choice(["2023", "2024"], n),
            "los_h": los, "t0_clock_min": rng.integers(0, 1440, n).astype(float), "age": age, "sex": sex,
            "group": group, "died": died,
            "expected_risk": np.clip(risk + rng.normal(0, 0.03, n), 0.001, 0.999) if has_score else np.nan,
        }))
        site_rows.append({"site_id": site, "latent_maturity": float(m),
                          "teaching": "teaching" if m > 0.55 else "non-teaching",
                          "bed_size": rng.choice(["<100", "100-249", "250-499", ">=500"])})
        ev_parts.append(_site_events(rng, ids, los, group, m, hours))
    encounters = pd.concat(enc_parts, ignore_index=True)
    events = pd.concat(ev_parts, ignore_index=True)
    sites = pd.DataFrame(site_rows)
    return events, encounters, sites


def _site_events(rng, ids, los, group, m, hours) -> pd.DataFrame:
    frames = []
    device = rng.random() < m
    manual_step = 1 + int(round((1 - m) * 4))
    for concept, mean, sd, integer in _VITALS:
        times, enc, streams = [], [], []
        for i, (eid, l) in enumerate(zip(ids, los)):
            horizon = min(hours, l)
            if device:
                t_dev = np.arange(rng.uniform(0, 0.25), horizon, 0.25)
                times.append(t_dev)
                enc.append(np.full(t_dev.size, eid))
                streams.append(np.full(t_dev.size, "device", dtype=object))
            start = rng.integers(0, manual_step)
            t_man = np.arange(start, horizon, manual_step).astype(float)
            keep = rng.random(t_man.size) > (1 - m) * 0.25
            t_man = t_man[keep]
            if rng.random() < (1 - m) * 0.5:
                t_man = t_man + rng.integers(0, 60, t_man.size) / 60.0
            times.append(t_man)
            enc.append(np.full(t_man.size, eid))
            streams.append(np.full(t_man.size, "charted", dtype=object))
        t = np.concatenate(times) if times else np.array([])
        e = np.concatenate(enc) if enc else np.array([])
        st = np.concatenate(streams) if streams else np.array([], dtype=object)
        value = rng.normal(mean, sd, t.size)
        manual = st == "charted"
        if integer:
            value = np.round(value)
            heap = manual & (rng.random(t.size) < (1 - m) * 0.9)
            value[heap] = np.round(value[heap] / 5) * 5
        else:
            value = np.round(value, 1)
        bad = rng.random(t.size) < (1 - m) * 0.03
        value[bad] = value[bad] * rng.choice([10, 0.01], bad.sum())
        delay = np.where(manual, rng.exponential(5 + (1 - m) * 150, t.size) / 60.0, rng.exponential(1, t.size) / 60)
        early = manual & (rng.random(t.size) < (1 - m) * 0.05)
        delay[early] = -rng.uniform(0.2, 1.0, early.sum())
        frames.append(pd.DataFrame({
            "encounter_id": e, "domain": "vital", "variable": concept.replace("_", " ").title(), "concept": concept,
            "value_num": value, "unit": None, "t_event_h": t, "t_entry_h": t + delay, "stream": st,
            "time_res_min": 1.0, "user_id": np.where(manual, rng.integers(1, 40, t.size).astype(str), None),
        }))
    lab_prob = 0.35 + 0.6 * m
    for concept, mean, sd, unit, alt_unit, factor, loinc in _LABS:
        rows = []
        for eid, l, grp in zip(ids, los, group):
            days = int(np.ceil(min(l, hours * 2) / 24))
            p = lab_prob - (0.25 * (1 - m) if grp == "B" else 0)
            for d in range(days):
                if rng.random() < p:
                    rows.append((eid, d * 24 + rng.uniform(0, 8)))
        if not rows:
            continue
        e, t = np.array(rows).T
        k = t.size
        value = np.abs(rng.normal(mean, sd, k))
        use_alt = rng.random(k) < (1 - m) * 0.35
        value = np.where(use_alt, value * factor, value)
        units = np.where(use_alt, alt_unit, unit).astype(object)
        units[rng.random(k) < (1 - m) * 0.3] = None
        wrong = rng.random(k) < (1 - m) * 0.05
        value[wrong] = value[wrong] * 88.42
        coded = rng.random(k) < m
        frames.append(pd.DataFrame({
            "encounter_id": e.astype(np.int64), "domain": "lab", "variable": concept, "concept": concept,
            "value_num": np.round(value, 2), "unit": units, "t_event_h": t,
            "t_entry_h": t + rng.exponential(20 + (1 - m) * 200, k) / 60.0, "stream": "interface",
            "time_res_min": 1.0, "code": np.where(coded, loinc, concept), "code_system": np.where(coded, "loinc", "local"),
        }))
    dx_rows = []
    for eid in ids:
        for _ in range(rng.integers(1, 5)):
            coded = rng.random() < 0.45 + 0.55 * m
            code = rng.choice(_ICD10)
            dx_rows.append((eid, code if coded else None, "icd10" if coded else None, code))
    dx = pd.DataFrame(dx_rows, columns=["encounter_id", "code", "code_system", "value_text"])
    dx["domain"] = "diagnosis"
    dx["variable"] = dx["value_text"]
    dx["t_event_h"] = np.nan
    frames.append(dx)
    med_rows = []
    for eid, l in zip(ids, los):
        for _ in range(rng.integers(2, 8)):
            drug, rx = _DRUGS[rng.integers(len(_DRUGS))]
            t = rng.uniform(0, min(l, hours))
            order_id = f"O{eid}-{rng.integers(1e6)}"
            std = rng.random() < m
            med_rows.append(dict(encounter_id=eid, domain="medication", variable=drug, value_text=drug,
                                 code=rx if std else drug, code_system="rxnorm" if std else "local", t_event_h=t,
                                 stream="order", time_res_min=1.0))
            for k in range(rng.integers(1, 4)):
                ta = t + k * rng.uniform(4, 12)
                med_rows.append(dict(
                    encounter_id=eid, domain="med_admin", variable=drug, value_text="Administered",
                    code=rx if std else drug, code_system="rxnorm" if std else "local", t_event_h=ta,
                    t_entry_h=ta + rng.exponential(5 + (1 - m) * 90) / 60.0, stream="charted", time_res_min=1.0,
                    verified=float(rng.random() < m), status="done" if rng.random() < 0.7 + 0.3 * m else None,
                    order_ref=order_id if rng.random() < 0.4 + 0.6 * m else NO_LINK,
                    user_id=str(rng.integers(1, 40))))
    frames.append(pd.DataFrame(med_rows))
    out = pd.concat(frames, ignore_index=True)
    dup = rng.random(len(out)) < (1 - m) * 0.02
    if dup.any():
        out = pd.concat([out, out[dup]], ignore_index=True)
    return out


class SyntheticSource(DataSource):
    """Data source backed by :func:`make_synthetic`."""

    name = "synthetic"
    title = "Synthetic multi-site data"

    def __init__(self, chunksize: int = 250_000, **kwargs) -> None:
        self.events, self._enc, self._sites = make_synthetic(**kwargs)
        self.chunksize = chunksize
        self.params = kwargs

    def encounters(self) -> pd.DataFrame:
        return self._enc

    def sites(self) -> pd.DataFrame:
        return self._sites

    def iter_events(self) -> Iterator[pd.DataFrame]:
        for start in range(0, len(self.events), self.chunksize):
            yield self.events.iloc[start:start + self.chunksize]

    def describe(self):
        return {"adapter": self.name, "title": self.title, "parameters": self.params,
                "n_events": int(len(self.events))}
