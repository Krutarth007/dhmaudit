import json

import numpy as np
import pytest

import dhmaudit
from dhmaudit.federated import combine_federated, load_federated, save_federated


def test_save_load_roundtrip(synthetic_result, tmp_path):
    _, res = synthetic_result
    out = res.save(tmp_path / "res", cards=True)
    assert (out / "benchmark.html").exists() and len(list((out / "cards").glob("*.html"))) == len(res.groups)
    loaded = dhmaudit.AuditResult.load(out)
    a = res.profiles.set_index(["site_id", "profile"])["score"].sort_index()
    b = loaded.profiles.set_index(["site_id", "profile"])["score"].sort_index()
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)
    assert (res.stages["stage"].to_numpy() == loaded.stages["stage"].to_numpy()).all()
    meta = json.loads((out / "audit.json").read_text())
    assert meta["summary"]["catalogue_version"] == dhmaudit.CATALOGUE_VERSION


def test_card_formats(synthetic_result):
    _, res = synthetic_result
    site = res.groups["site_id"].iloc[0]
    html = res.card(site_id=site)
    assert html.startswith("<!DOCTYPE html>") and "Fitness for purpose" in html
    md = res.card(fmt="md", site_id=site)
    assert md.startswith("# Digital maturity card")
    with pytest.raises(ValueError):
        res.card()
    with pytest.raises(KeyError):
        res.card(site_id="does-not-exist")


def test_measures_and_analyses(synthetic_result):
    _, res = synthetic_result
    assert set(res.measure("stage").columns) == {"site_id", "stage"}
    assert len(res.measure("dimension:timeliness")) == len(res.groups)
    assert len(res.measure("CMP01:score")) == len(res.groups)
    kg = res.known_groups("teaching")
    assert kg["test"] in ("mann-whitney", None)
    sens = res.sensitivity("general", n_draws=50)
    assert {"score_p2_5", "score_p97_5", "p_same_rank"} <= set(sens.columns)
    ext = res.groups[["site_id"]].assign(auroc=np.linspace(0.7, 0.9, len(res.groups)))
    rel = res.relate(ext, "auroc", bootstrap=50)
    assert -1 <= rel["estimate"] <= 1
    diff = res.compare_periods("CMP02", "2023", "2024", bootstrap=50)
    assert diff["n_first"] > 0 and diff["n_second"] > 0
    panel = res.quintuple_panel()
    assert {"oe_ratio", "maturity_score", "group_completeness_gap"} <= set(panel.columns)


def test_custom_profile_and_gates():
    source = dhmaudit.SyntheticSource(n_sites=3, seed=5, encounters_per_site=(40, 50))
    prof = {"sepsis_registry": {"title": "Sepsis registry", "weights": {"CMP02": 2, "CMP05": 1, "TML06": 1},
                                "gates": {"CMP05": 0.95}, "ready_threshold": 0.8}}
    res = dhmaudit.MaturityAudit(profiles=prof, bootstrap=0).run(source)
    sub = res.profiles[res.profiles["profile"] == "sepsis_registry"]
    assert len(sub) == 3 and set(sub["verdict"]) <= {"ready", "conditional", "not ready", "insufficient evidence"}
    with pytest.raises(ValueError):
        dhmaudit.Profile("bad", "bad", "", {"TML01": 1})  # descriptive indicators cannot be weighted


def test_config_file(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"audit": {"window_hours": 12, "bootstrap": 0},
                               "indicators": {"TML02": {"floor": 0.3}},
                               "profiles": {"mine": {"weights": {"CMP01": 1}}}}))
    audit = dhmaudit.MaturityAudit(config_file=cfg)
    assert audit.config.window_hours == 12
    assert dict((i.id, i.floor) for i in audit.catalogue)["TML02"] == 0.3
    assert "mine" in audit.profiles
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"wrong": {}}))
    with pytest.raises(ValueError):
        dhmaudit.MaturityAudit(config_file=bad)


def test_federated_suppression_and_combination(tmp_path):
    a = dhmaudit.audit(dhmaudit.SyntheticSource(n_sites=4, seed=1, encounters_per_site=(5, 60)), bootstrap=10)
    small = a.groups.loc[a.groups["n_encounters"] < 20, "site_id"].tolist()
    fa = a.to_federated(min_cell=20, node="alpha")
    shared = {g["keys"]["site_id"] for g in fa["groups"]}
    assert not (set(small) & shared)
    assert "encounter_id" not in json.dumps(fa)
    p = save_federated(fa, tmp_path / "a.json")
    assert load_federated(p)["node"] == "alpha"
    b = dhmaudit.audit(dhmaudit.SyntheticSource(n_sites=3, seed=2), bootstrap=10)
    comb = combine_federated([p, b.to_federated(node="beta")])
    assert comb.group_cols == ["node", "site_id"]
    assert set(comb.groups["node"]) == {"alpha", "beta"}
    assert comb.variance["icc"].notna().any()
    pos = dhmaudit.network_position(comb)
    assert pos["rank"].min() == 1
    html = comb.benchmark_report()
    assert "Digital maturity benchmark" in html


def test_perturbation_responsiveness():
    source = dhmaudit.SyntheticSource(n_sites=3, seed=4, encounters_per_site=(80, 100))
    defects = ["strip_units", "local_codes", "delay_entry", "duplicate", "drop_outcome", "unverify",
               "coarsen_time", dhmaudit.Defect("device_to_manual", rate=0.6)]
    res = dhmaudit.responsiveness(source, defects=defects, bootstrap=0)
    assert res.summary["responds"].all(), res.summary
    assert set(res.matrix.index) == {dhmaudit.Defect(d).label if isinstance(d, str) else d.label for d in defects}


def test_perturbed_source_targets_sites():
    source = dhmaudit.SyntheticSource(n_sites=3, seed=6, encounters_per_site=(60, 80))
    base = dhmaudit.audit(source, bootstrap=0)
    pert = dhmaudit.PerturbedSource(source, [dhmaudit.Defect("strip_units", rate=1.0, sites=["S01"])])
    res = dhmaudit.audit(pert, bootstrap=0)
    v0 = base.indicators.query("indicator == 'CNF04'").set_index("site_id")["value"]
    v1 = res.indicators.query("indicator == 'CNF04'").set_index("site_id")["value"]
    assert v1["S01"] == pytest.approx(0.0)
    assert v1["S02"] == pytest.approx(v0["S02"]) and v1["S03"] == pytest.approx(v0["S03"])
    with pytest.raises(ValueError):
        dhmaudit.Defect("not_a_defect")
