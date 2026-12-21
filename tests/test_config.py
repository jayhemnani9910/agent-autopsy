import os

import pytest

from agent_autopsy.config import load_config, load_dotenv


def test_load_config(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text('[budget]\ncap_usd = 50\n[models."gemini:g"]\nfree = true\nrpm = 5\nrpd = 100\n')
    cfg = load_config(p)
    assert cfg.budget_cap_usd == 50.0
    assert cfg.model("gemini:g").rpd == 100
    assert cfg.model("ollama:anything").free
    with pytest.raises(KeyError):
        cfg.model("anthropic:unlisted")


def test_unknown_key_is_rejected(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text("[budget]\ncap_usd = 1\n[models.x]\nrpmm = 5\n")
    with pytest.raises(ValueError, match="rpmm"):
        load_config(p)


def test_repo_models_toml_loads():
    assert load_config("models.toml").budget_cap_usd == 50.0


def test_dotenv_does_not_override(tmp_path, monkeypatch):
    monkeypatch.setenv("A_SET", "real")
    monkeypatch.delenv("B_NEW", raising=False)
    p = tmp_path / ".env"
    p.write_text('# comment\nA_SET=fromfile\nB_NEW="quoted"\n')
    load_dotenv(p)
    assert os.environ["A_SET"] == "real" and os.environ["B_NEW"] == "quoted"
    monkeypatch.delenv("B_NEW")
