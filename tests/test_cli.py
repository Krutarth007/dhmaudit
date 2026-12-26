import json


from dhmaudit.cli import main


def test_cli_end_to_end(samples, tmp_path, capsys):
    out = tmp_path / "eicu_run"
    assert main(["run", "eicu", "--root", str(samples["eicu"]), "--out", str(out), "--bootstrap", "0",
                 "--min-encounters", "1", "--cards", "--federated", "--node", "test"]) == 0
    assert (out / "indicators.csv").exists() and (out / "federated_summary.json").exists()
    site = json.loads((out / "federated_summary.json").read_text())["groups"][0]["keys"]["site_id"]
    assert main(["card", str(out), "--group", f"site_id={site}", "--format", "md"]) == 0
    assert "Digital maturity card" in capsys.readouterr().out
    rc = main(["gate", str(out), "--profile", "essential_foundations", "--min-verdict", "conditional"])
    assert rc in (0, 1)
    assert main(["gate", str(out), "--profile", "nope"]) == 2
    assert main(["federate", str(out / "federated_summary.json"), str(out / "federated_summary.json"),
                 "--out", str(tmp_path / "net")]) == 0


def test_cli_information_commands(capsys):
    assert main(["indicators", "--format", "markdown"]) == 0
    assert "| CMP01 |" in capsys.readouterr().out
    assert main(["profiles"]) == 0
    assert main(["adapters"]) == 0
    assert "mimic-iv" in capsys.readouterr().out


def test_cli_check_export_demo(samples, tmp_path, capsys):
    assert main(["check", "zigong", "--root", str(samples["zigong"]), "--chunks", "3"]) == 0
    assert "dtnursingchart" in capsys.readouterr().out
    assert main(["export", "zigong", "--root", str(samples["zigong"]), "--out", str(tmp_path / "canon"),
                 "--format", "csv"]) == 0
    assert main(["run", "canonical", "--root", str(tmp_path / "canon"), "--out", str(tmp_path / "c"),
                 "--bootstrap", "0"]) == 0
    assert main(["demo", "--out", str(tmp_path / "demo"), "--sites", "4", "--bootstrap", "0"]) == 0
    assert main(["sample", "eicu", "--out", str(tmp_path / "sample")]) == 0
    assert (tmp_path / "sample").exists()


def test_cli_perturb(samples, tmp_path):
    assert main(["perturb", "mimic-iv", "--root", str(samples["mimic-iv"]), "--out", str(tmp_path / "p"),
                 "--defects", "strip_units,duplicate", "--bootstrap", "0", "--tables", "chartevents,labevents"]) == 0
    assert (tmp_path / "p" / "responsiveness_summary.csv").exists()
