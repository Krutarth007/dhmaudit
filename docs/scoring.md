# Stages, scoring and profiles

## Scores

Each scored indicator has a floor and a target. The score is 0 at the floor, 1 at the target and linear
in between (clipped). Descriptive indicators (stage 0) are reported with values only. Floors and targets
are deliberately simple and published so that they can be challenged and changed:

```python
result.rescore({"TML02": {"floor": 0.4, "target": 0.02}}, stage_threshold=0.65)
```

## Dimensions

The dimension score is the mean score of the assessable scored indicators of that dimension.

## Stages

| Stage | Label | Examples of indicators |
|---|---|---|
| 1 | Data captured | reached by every group with data |
| 2 | Foundational capture | core data present, values conform, timestamps valid, duplicates rare |
| 3 | Standardised and interoperable | units recorded and consistent, standard codes, structured values |
| 4 | Optimised processes | timely documentation, continuous observation, device capture, barcode scanning |
| 5 | AI-ready and equitable | model-ready encounters, fine time resolution, small equity gaps |

Stages are cumulative: stage 4 requires stages 2 and 3. A stage counts as reached when at least
`stage_min_assessable` (default 50%) of its indicators are assessable and their mean score is at least
`stage_threshold` (default 0.6). If a stage cannot be assessed the result says so in `evidence_note` and
`limited_evidence`, rather than treating the stage as failed.

## Profiles and verdicts

A profile is a weighted mean of indicator scores for one intended use, with optional minimum scores:

| Verdict | Rule |
|---|---|
| ready | score at least `ready_threshold` (0.75) and every gate met |
| conditional | score at least `conditional_threshold` (0.5) and every gate met |
| not ready | otherwise, or any gate failed (listed in `failed_gates`) |
| insufficient evidence | less than `min_assessable_weight` (60%) of the weight assessable |

`assessable_weight` shows how much of the profile could be judged and `score_equal_weights` shows the
same profile without weights. `result.sensitivity(profile)` draws weights from a Dirichlet distribution
around the profile weights and reports the score range and the probability that each group keeps its
rank.

## Choosing thresholds for your setting

The default thresholds suit adult acute and critical care in health systems with mature electronic
records. For other settings, start from the `essential_foundations` profile, run the audit on a
reference period, review the distribution of indicator values across your units and agree local floors
and targets with clinical and informatics leads. Record them in a configuration file and keep it with
the results.
