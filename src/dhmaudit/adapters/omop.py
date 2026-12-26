"""Adapter for the OMOP Common Data Model (versions 5.3 and 5.4).

Encounters are visits (``visit_occurrence``) and sites are care sites. The
OMOP CDM stores no entry or storage timestamps and no capture stream, so
documentation timeliness and automation indicators are reported as not
assessable; terminology standardisation (concept identifiers other than 0)
and completeness are fully measurable.

If the ``concept`` vocabulary table is present, standard concepts are
recognised by ``standard_concept = 'S'`` and LOINC codes are used to map
measurements onto core concepts; otherwise any concept identifier above 0 is
treated as mapped and measurements are matched by their source value.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .. import concepts as C
from ..io import clock_minutes, hours_between, to_datetime
from ..schema import harmonise_group
from .base import TableAdapter, as_id, make_events

#: Drug type concepts that denote administration records.
ADMINISTRATION_TYPES = {32818, 38000180, 38000179, 581373, 32525}
#: Measurement type concepts that denote laboratory results.
LAB_TYPES = {32856, 44818702, 32851, 32852, 32853, 32854}


class OMOPAdapter(TableAdapter):
    """OMOP CDM adapter (visits as encounters, care sites as sites)."""

    name = "omop"
    title = "OMOP Common Data Model"
    default_tables = ("measurement", "observation", "drug_exposure", "condition_occurrence", "procedure_occurrence")

    def __init__(self, root, site_id: Optional[str] = None, **kwargs) -> None:
        super().__init__(root, **kwargs)
        self.site_id = site_id
        self._standard: Optional[set] = None
        self._loinc_map: Optional[pd.Series] = None

    def build_encounters(self) -> pd.DataFrame:
        cols = ["visit_occurrence_id", "person_id", "visit_concept_id", "visit_start_date", "visit_start_datetime",
                "visit_end_date", "visit_end_datetime", "care_site_id", "discharged_to_concept_id",
                "discharge_to_concept_id"]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"visit_occurrence_id": "float", "person_id": "float", "care_site_id": "float",
                       "discharged_to_concept_id": "float", "discharge_to_concept_id": "float"})
        visits = self.read_small("visit_occurrence", cols, dtypes).dropna(subset=["visit_occurrence_id"])
        start = to_datetime(visits["visit_start_datetime"]) if "visit_start_datetime" in visits else None
        if start is None or start.isna().all():
            start = to_datetime(visits["visit_start_date"])
        else:
            start = start.fillna(to_datetime(visits["visit_start_date"]))
        end = to_datetime(visits["visit_end_datetime"]) if "visit_end_datetime" in visits else None
        if end is None or end.isna().all():
            end = to_datetime(visits.get("visit_end_date", pd.Series(pd.NaT, index=visits.index)))
        else:
            end = end.fillna(to_datetime(visits["visit_end_date"]))
        person = self.read_small(
            "person", ["person_id", "year_of_birth", "gender_concept_id", "gender_source_value", "race_source_value",
                       "race_concept_id"],
            {"person_id": "float", "year_of_birth": "float", "gender_concept_id": "str", "gender_source_value": "str",
             "race_source_value": "str", "race_concept_id": "str"},
            required=False,
        )
        enc = pd.DataFrame(
            {
                "encounter_id": visits["visit_occurrence_id"].astype(np.int64).to_numpy(),
                "patient_id": as_id(visits["person_id"]).to_numpy(),
                "site_id": as_id(visits["care_site_id"]).fillna("unknown").to_numpy()
                if "care_site_id" in visits else "unknown",
                "unit_id": as_id(visits["visit_concept_id"]).to_numpy() if "visit_concept_id" in visits else np.nan,
                "period": start.dt.year.astype("Int64").astype(str).where(start.notna(), np.nan).to_numpy(),
                "los_h": hours_between(end, start),
                "t0_clock_min": clock_minutes(start),
                "_start": start.to_numpy(),
                "_person": visits["person_id"].to_numpy(dtype=float),
            }
        )
        if self.site_id is not None:
            enc["site_id"] = self.site_id
        if person is not None and len(person):
            person = person.drop_duplicates("person_id").set_index("person_id")
            pid = enc["_person"].to_numpy()
            yob = person["year_of_birth"].reindex(pid).to_numpy(dtype=float)
            enc["age"] = pd.Series(enc["_start"]).dt.year.to_numpy(dtype=float) - yob
            sex_src = person.get("gender_concept_id")
            enc["sex"] = sex_src.reindex(pid).to_numpy() if sex_src is not None else np.nan
            race = person.get("race_source_value")
            if race is not None:
                enc["group"] = harmonise_group(race.reindex(pid)).to_numpy()
        death = self.read_small("death", ["person_id", "death_date", "death_datetime"],
                                {"person_id": "float", "death_date": "str", "death_datetime": "str"}, required=False)
        if death is not None and len(death):
            dd = to_datetime(death["death_datetime"]) if "death_datetime" in death else None
            if dd is None or dd.isna().all():
                dd = to_datetime(death["death_date"])
            death_by_person = pd.Series(dd.to_numpy(), index=death["person_id"].to_numpy())
            death_by_person = death_by_person[~death_by_person.index.duplicated()]
            d = pd.Series(death_by_person.reindex(enc["_person"].to_numpy()).to_numpy())
            rel = hours_between(d, pd.Series(enc["_start"]))
            enc["died"] = np.where(np.isfinite(rel) & (rel <= enc["los_h"].to_numpy() + 24), 1.0, 0.0)
        else:
            enc["died"] = np.nan
        self._start = pd.Series(enc["_start"].to_numpy(), index=enc["encounter_id"].to_numpy())
        return enc.drop(columns=["_start", "_person"])

    def sites(self) -> Optional[pd.DataFrame]:
        cs = self.read_small("care_site", ["care_site_id", "care_site_name", "place_of_service_concept_id"],
                             {"care_site_id": "float", "care_site_name": "str", "place_of_service_concept_id": "str"},
                             required=False)
        if cs is None or cs.empty or self.site_id is not None:
            return None
        return pd.DataFrame({"site_id": as_id(cs["care_site_id"]).to_numpy(), "name": cs["care_site_name"].to_numpy()})

    # ------------------------------------------------------------------
    def _vocab(self):
        if self._standard is None:
            concept = self.read_small(
                "concept", ["concept_id", "vocabulary_id", "concept_code", "standard_concept"],
                {"concept_id": "float", "vocabulary_id": "str", "concept_code": "str", "standard_concept": "str"},
                required=False,
            )
            if concept is not None and len(concept):
                std = concept[concept["standard_concept"].astype(str).str.upper() == "S"]["concept_id"]
                self._standard = set(std.dropna().astype(np.int64).tolist())
                loinc = concept[concept["vocabulary_id"].astype(str).str.upper() == "LOINC"]
                keys = loinc["concept_code"].map(C.LOINC_TO_CONCEPT)
                mapped = loinc[keys.notna()]
                self._loinc_map = pd.Series(keys[keys.notna()].to_numpy(),
                                            index=mapped["concept_id"].astype(np.int64).to_numpy())
            else:
                self._standard = set()
                self._loinc_map = pd.Series(dtype=object)
        return self._standard, self._loinc_map

    def _times(self, visit, dt_col, date_col):
        dt = to_datetime(dt_col) if dt_col is not None else None
        date = to_datetime(date_col) if date_col is not None else None
        if dt is None or dt.isna().all():
            when, res = date, np.full(len(visit), 1440.0)
        else:
            res = np.where(dt.notna(), 1.0, 1440.0)
            when = dt.fillna(date) if date is not None else dt
        t0 = pd.Series(self._start.reindex(visit.to_numpy()).to_numpy())
        return hours_between(when.reset_index(drop=True), t0), res

    def _concept_codes(self, concept_id: pd.Series):
        standard, _ = self._vocab()
        cid = pd.to_numeric(concept_id, errors="coerce")
        coded = cid.notna() & (cid > 0)
        if standard:
            is_std = coded & cid.fillna(-1).astype(np.int64).isin(standard)
        else:
            is_std = coded
        code = np.where(coded, cid.fillna(0).astype(np.int64).astype(str), np.nan).astype(object)
        system = np.where(is_std, "omop", np.where(coded, "local", None)).astype(object)
        return code, system

    def _core_concept(self, concept_id: pd.Series, source_value: Optional[pd.Series]) -> np.ndarray:
        _, loinc_map = self._vocab()
        cid = pd.to_numeric(concept_id, errors="coerce")
        out = pd.Series(np.nan, index=concept_id.index, dtype=object)
        if loinc_map is not None and len(loinc_map):
            out = pd.Series(loinc_map.reindex(cid.fillna(-1).astype(np.int64).to_numpy()).to_numpy(), index=concept_id.index)
        if source_value is not None:
            missing = out.isna()
            if missing.any():
                out[missing] = C.match_labels(source_value[missing]).to_numpy()
        return out.to_numpy()

    def _events(self, table, concept_col, dt_col, date_col, value_col, unit_col, source_col, domain, type_col=None,
                extra_cols=()):
        cols = ["visit_occurrence_id", concept_col, dt_col, date_col, value_col, unit_col, source_col, "provider_id",
                type_col] + list(extra_cols)
        cols = [c for c in cols if c]
        dtypes = {c: "str" for c in cols}
        dtypes.update({"visit_occurrence_id": "float", concept_col: "float"})
        if value_col:
            dtypes[value_col] = "float"
        for ch in self.stream(table, cols, dtypes):
            ch = ch[ch["visit_occurrence_id"].notna()]
            if ch.empty:
                continue
            visit = ch["visit_occurrence_id"].astype(np.int64)
            t, res = self._times(visit, ch.get(dt_col), ch.get(date_col))
            code, system = self._concept_codes(ch[concept_col])
            dom = domain(ch) if callable(domain) else domain
            yield make_events(
                len(ch), encounter_id=visit.to_numpy(), domain=dom,
                variable=ch[source_col].to_numpy() if source_col in ch else ch[concept_col].to_numpy(),
                concept=self._core_concept(ch[concept_col], ch.get(source_col)) if value_col else None,
                value_num=ch[value_col].to_numpy(dtype=float) if value_col in ch else None,
                unit=ch[unit_col].to_numpy() if unit_col in ch else None, code=code, code_system=system,
                t_event_h=t, time_res_min=res, user_id=ch.get("provider_id"),
                stream="unknown",
            )

    def events_measurement(self):
        def dom(ch):
            keys = self._core_concept(ch["measurement_concept_id"], ch.get("measurement_source_value"))
            vital = np.array([k in C.CORE_VITALS or k in ("dbp", "map", "gcs_total") for k in keys])
            return np.where(vital, "vital", "lab").astype(object)
        yield from self._events("measurement", "measurement_concept_id", "measurement_datetime", "measurement_date",
                                "value_as_number", "unit_source_value", "measurement_source_value", dom,
                                type_col="measurement_type_concept_id")

    def events_observation(self):
        yield from self._events("observation", "observation_concept_id", "observation_datetime", "observation_date",
                                "value_as_number", "unit_source_value", "observation_source_value", "assessment")

    def events_condition_occurrence(self):
        yield from self._events("condition_occurrence", "condition_concept_id", "condition_start_datetime",
                                "condition_start_date", None, None, "condition_source_value", "diagnosis")

    def events_procedure_occurrence(self):
        yield from self._events("procedure_occurrence", "procedure_concept_id", "procedure_datetime",
                                "procedure_date", None, None, "procedure_source_value", "procedure")

    def events_drug_exposure(self):
        def dom(ch):
            types = pd.to_numeric(ch.get("drug_type_concept_id"), errors="coerce")
            return np.where(types.isin(ADMINISTRATION_TYPES), "med_admin", "medication").astype(object)
        yield from self._events("drug_exposure", "drug_concept_id", "drug_exposure_start_datetime",
                                "drug_exposure_start_date", None, None, "drug_source_value", dom,
                                type_col="drug_type_concept_id")
