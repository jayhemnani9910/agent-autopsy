"""Per-model settings and the spend cap, read from models.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    free: bool = False  # free tier: logged at $0, tokens still counted
    price_in: float | None = None  # USD per 1M input tokens
    price_out: float | None = None  # USD per 1M output tokens
    rpm: int | None = None  # requests per minute
    rpd: int | None = None  # requests per day
    rpd_reset_tz: str | None = None  # day starts at midnight here; unset = rolling 24h
    tpm: int | None = None  # input tokens per minute
    num_ctx: int | None = None  # ollama context window
    think: bool | None = None  # ollama, anthropic: let thinking models think
    thinking_budget: int | None = None  # gemini: thinking tokens, added to the output limit
    thinking_level: str | None = None  # gemini 3: "minimal", "low", "high"
    thinking_headroom: int | None = None  # gemini: extra output tokens for thinking
    max_retries: int = 5


@dataclass(frozen=True)
class Config:
    budget_cap_usd: float
    models: dict[str, ModelConfig]
    spend_ledger: Path | None = None  # paid calls from every run, so the cap is global

    def model(self, spec: str) -> ModelConfig:
        if spec in self.models:
            return self.models[spec]
        provider = spec.split(":", 1)[0]
        if provider in ("fake", "ollama"):
            return ModelConfig(free=True)
        raise KeyError(f"{spec!r} is not in models.toml; add its price or free-tier limits")


def load_config(path: Path) -> Config:
    data = tomllib.loads(Path(path).read_text())
    known = {f.name for f in fields(ModelConfig)}
    models = {}
    for spec, raw in data.get("models", {}).items():
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{spec}: unknown keys {sorted(unknown)}")
        models[spec] = ModelConfig(**raw)
    spend = data["budget"].get("spend_ledger")
    return Config(
        budget_cap_usd=float(data["budget"]["cap_usd"]),
        models=models,
        spend_ledger=Path(path).parent / spend if spend else None,
    )


def load_dotenv(path: Path = Path(".env")) -> None:
    """Set KEY=VALUE lines from a .env file, without overriding the real environment."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
