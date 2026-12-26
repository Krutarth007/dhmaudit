# Validation

`dhmaudit` supports four complementary checks of whether the indicators measure what they claim.

## 1. Known truth (synthetic data)

`SyntheticSource` generates multi-site data in which each site has a latent maturity that drives device
integration, charting frequency and delay, rounding, laboratory coverage, unit and coding standards,
barcode scanning, implausible and duplicate values and group-specific documentation gaps.

```python
src = dhmaudit.SyntheticSource(n_sites=20, seed=1)
res = dhmaudit.audit(src)
res.measure("profile:general").merge(src.sites(), on="site_id")   # compare with latent_maturity
```

## 2. Responsiveness (defect injection)

Twenty realistic defects can be injected at chosen rates, sites and population groups. Each defect names
the indicators expected to respond and the direction.

| Defect | Expected response |
|---|---|
| drop_vitals, drop_labs | CNT03 down; CNT04 and CMP02 down |
| group_lab_gap | EQT02 up |
| delay_entry | TML02 and TML01 up |
| strip_units | CNF04 down |
| strip_codes, local_codes | STD01 down; STD02 down |
| heap_values | AUT02 up |
| unit_scaling | PLS02 up, PLS01 down |
| duplicate | PLS03 up |
| coarsen_time | AIR02 down |
| unverify, unlink_orders | AUT05 down; AUT06 down |
| device_to_manual | AUT01 down |
| shift_time, drop_timestamps | CNF02 down; CNF03 down |
| corrupt_values, free_text_values | CNF01 down; STD04 down |
| drop_outcome, drop_demographics | CMP04 down; CMP03 down |

```python
check = dhmaudit.responsiveness(source, defects=None)   # all defects that need no target group
check.summary[["defect_name", "indicator", "share_responding", "responds"]]
check.matrix                                             # mean change in every score (specificity)
```

Only groups whose baseline leaves room to move count as eligible (a defect that removes something
cannot lower an indicator that is already zero).

## 3. Known groups and convergence

```python
result.known_groups("teaching")                      # Mann-Whitney or Kruskal-Wallis with effect size
result.relate(external_table, "auroc")               # Spearman correlation with bootstrap CI
dhmaudit.maturity_outcome_association(result)        # maturity vs O/E mortality, length of stay, burden
```

## 4. Reliability and robustness

`result.variance` gives the intraclass correlation of every encounter-level indicator: high values mean
the indicator reflects the organisation rather than the patient. Bootstrap intervals show precision for
each group, and `result.sensitivity(profile)` shows how far rankings depend on the chosen weights.
