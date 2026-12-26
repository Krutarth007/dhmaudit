# Part 3 key findings

- Cohort: 103,502 eICU-CRD stays in 207 hospitals, 42,264 MIMIC-IV stays and 2,271 Zigong stays in the ICU at 24 h.
- A gradient boosting mortality model validated in hospitals it never saw reached an AUROC of 0.875 (0.870 to 0.879) (APACHE IVa 0.837, O/E 0.73, vs gradient boosting 0.874 in the same 86,596 stays); 95% prediction intervals for a new hospital: AUROC 0.832 to 0.903 (I² 46%), O/E 0.68 to 1.60 (I² 79%).
- The model failed in 25 of 108 hospitals; by type: calibration: model under-predicts (O/E > 1.25) 17, calibration: model over-predicts (O/E < 0.80) 8.
- Per 0.1 higher AI-readiness score, hospital AUROC changed by +0.009 (95% CI -0.005 to +0.022; logit slope 0.078 (-0.042 to 0.198); H13); the middle half of hospitals had scores of 0.90 to 0.95. AI-readiness and calibration error: Spearman 0.02 (-0.17 to 0.21) (H14). No audit score was associated with performance after false discovery rate correction (smallest q 0.27).
- As a screen before deployment, the AI-readiness score identified hospitals where the model failed with an AUROC of 0.48 (0.34 to 0.64) (H15). Exploratory: the model failed in 6 of 11 hospitals the audit called not ready and 19 of 97 called ready (odds ratio 4.9, Fisher p = 0.018).
- Hospitals the audit called ready had a between-hospital variance of logit AUROC at the 7.6% centile of random selections of the same size (H16).
- Evaluating with real-time instead of retrospective inputs cost 0.0010 (0.0005 to 0.0015) AUROC; the loss correlated with the timeliness score at -0.19 (-0.41 to 0.01) (H17); median share of laboratory values entered after 24 h per hospital 1.7%.
- 40 of 168 injected defect-database-severity combinations harmed the model; the audit detected 100% of them, conventional checks 95% and missingness checks 40% (H18).
- Within hospitals, AUROC among model-ready encounters minus other encounters was -0.016 (-0.036 to 0.004) (H19). Stays with 3 or more missing core inputs had an observed mortality of 5.7% vs 9.7% with none, an AUROC of 0.864 vs 0.876 and an O/E of 1.00 vs 1.03.
- A data gap confined to Black patients changed their mean predicted risk by -1.3% (MIMIC-IV), +2.5% (eICU-CRD) (H20); standardised net benefit, highest minus lowest third of AI-readiness: 0.052 (-0.006 to 0.111) (H21).
- Negative control: AI-readiness correlated with the share of female patients at -0.23 (-0.36 to -0.10) (H22); exploratory, adjusted for unit type and case mix: -0.10 (-0.25 to 0.05).
- Transported unchanged, the model reached an AUROC of 0.838 (0.833 to 0.844) in MIMIC-IV (O/E 1.15) and 0.599 (0.546 to 0.649) in Zigong (O/E 0.56).
- Exploratory, MIMIC-IV, external (in-hospital death), inputs rebuilt: GCS total from its components (100% of stays): AUROC 0.886 (0.881 to 0.891), change from inputs as recorded 0.047 (0.044 to 0.052); O/E 1.11.
- Exploratory, Zigong, external (in-hospital death), inputs rebuilt: GCS total from its components (34% of stays); MAP from systolic and diastolic pressure (84% of stays): AUROC 0.686 (0.630 to 0.736), change from inputs as recorded 0.087 (0.045 to 0.131); O/E 0.39.
- Exploratory, Zigong, external (death in hospital or within 24 h of discharge), inputs rebuilt: GCS total from its components (34% of stays); MAP from systolic and diastolic pressure (84% of stays): AUROC 0.684 (0.659 to 0.709), change from inputs as recorded 0.035 (0.020 to 0.053); O/E 1.99.
- 1 of 10 pre-specified clinical-relevance hypotheses was confirmed; with Part 2, 11 of 22 across the study.
