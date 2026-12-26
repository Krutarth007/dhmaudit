# Federated benchmarking

1. Each organisation runs the audit locally and writes an aggregate summary:

   ```text
   dhmaudit run omop --root ./cdm --out audit --federated --node hospital_a --min-cell 10
   ```

   or in Python: `dhmaudit.save_federated(result.to_federated(min_cell=10, node="hospital_a"), "a.json")`.

2. The summary contains, per group with at least `min_cell` encounters: the group keys and size, site
   attributes, and per indicator the value, confidence interval and the count, mean and sum of squared
   deviations of the encounter-level values. Indicators based on fewer than `min_cell` encounters are
   suppressed. Encounter identifiers and encounter-level values are never included. Review the file
   before sharing; it is plain JSON.

3. The coordinating centre combines the summaries:

   ```python
   net = dhmaudit.combine_federated(["a.json", "b.json", "c.json"])
   net.stages, net.profiles, net.variance        # rescored with one shared catalogue
   dhmaudit.network_position(net, "profile:general")
   net.save("network")                            # benchmark.html for the whole network
   ```

Scores, stages and verdicts are recomputed centrally so every organisation is judged with the same
thresholds. Between-site variance is estimated exactly from the shared sufficient statistics (it equals
the estimate on pooled records). Use the same package version, or at least the same catalogue version, at
every organisation; the combined result warns when versions differ.
