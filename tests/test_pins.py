import json
from pathlib import Path

import pytest

from agent_autopsy import pins
from agent_autopsy.cli import main

FIX = Path(__file__).parent / "fixtures"


def fake_pins(monkeypatch, data, text="a"):
    (data / "src").mkdir(parents=True, exist_ok=True)
    (data / "src" / "x.json").write_text(text)
    want = pins.content_hash(data / "src", ["*.json"])
    monkeypatch.setattr(
        pins, "SOURCES", {"src": {"rev": "abc", "files": ["*.json"], "sha256": want}}
    )
    monkeypatch.setattr(pins, "DATASET_SOURCES", dict.fromkeys(pins.DATASET_SOURCES, ["src"]))


def test_check_passes_on_pinned_data_and_fails_loudly_on_any_change(tmp_path, monkeypatch):
    fake_pins(monkeypatch, tmp_path)
    assert pins.check(tmp_path, ["mast"])["src"]["rev"] == "abc"
    (tmp_path / "src" / "x.json").write_text("b")
    with pytest.raises(pins.DataMismatch, match="src"):
        pins.check(tmp_path, ["mast"])


def test_eval_records_the_data_version_and_refuses_changed_data(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    (data / "mast").mkdir(parents=True)
    (data / "mast" / "MAD_full_dataset.json").write_text(
        (FIX / "mast" / "MAD_full_dataset.json").read_text()
    )
    fake_pins(monkeypatch, data)
    args = ["--data-dir", str(data), "eval", "--dataset", "mast", "--method", "last_agent"]
    main([*args, "--out", str(out)])
    assert json.loads((out / "mast-last_agent" / "metrics.json").read_text())["data"].startswith(
        "unpinned"
    )
    main(["--data-dir", str(data), "check-data"])
    main([*args, "--out", str(out)])
    data_v = json.loads((out / "mast-last_agent" / "metrics.json").read_text())["data"]
    assert data_v["src"]["rev"] == "abc"
    (data / "src" / "x.json").write_text("changed")
    with pytest.raises(SystemExit, match="not the pinned version"):
        main([*args, "--out", str(out)])
