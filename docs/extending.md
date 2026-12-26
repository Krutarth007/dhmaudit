# Extending dhmaudit

## A new adapter

Subclass `TableAdapter` for file-based sources (or `DataSource` for anything else), build the encounter
table and yield canonical event chunks with `make_events`:

```python
import numpy as np
from dhmaudit import TableAdapter, make_events
from dhmaudit.concepts import match_labels


class MyEHRAdapter(TableAdapter):
    name = "my-ehr"
    title = "My EHR extract"
    default_tables = ("observations",)

    def build_encounters(self):
        enc = self.read_small("visits", ["visit_id", "ward", "los_hours", "outcome"])
        return enc.rename(columns={"visit_id": "encounter_id", "ward": "site_id", "los_hours": "los_h"}) \
                  .assign(died=(enc["outcome"] == "died").astype(float))

    def events_observations(self):
        for ch in self.stream("observations", ["visit_id", "name", "value", "unit", "hours", "entered_hours"]):
            yield make_events(
                len(ch), encounter_id=ch["visit_id"].to_numpy(), domain="vital",
                variable=ch["name"].to_numpy(), concept=match_labels(ch["name"]).to_numpy(),
                value_num=ch["value"].to_numpy(dtype=float), unit=ch["unit"].to_numpy(),
                t_event_h=ch["hours"].to_numpy(dtype=float), t_entry_h=ch["entered_hours"].to_numpy(dtype=float),
                stream="charted", time_res_min=1.0,
            )
```

Register it from your own package so `dhmaudit run my-ehr ...` works:

```toml
[project.entry-points."dhmaudit.adapters"]
my-ehr = "my_package.adapter:MyEHRAdapter"
```

Test it against a small synthetic copy of your layout (see `dhmaudit.samples` for examples) and check
the mapping with `dhmaudit check my-ehr --root ...`.

## New concepts and synonyms

Core concepts live in `dhmaudit.concepts.CONCEPTS` with LOINC codes, plausible ranges and synonyms in
several languages. Contributions of synonyms in more languages are especially welcome.

## Indicators

The catalogue is versioned. Proposals for new indicators should include a definition, the counters it
needs, the reason it may be not assessable, a stage, a direction, a floor and target with rationale, and a
defect that should move it (for validation). Changes to definitions or thresholds increase the catalogue
version.
