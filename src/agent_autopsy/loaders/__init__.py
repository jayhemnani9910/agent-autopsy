"""Dataset registry: name -> traces, read from a local data directory."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agent_autopsy.loaders.agentrx import load_agentrx
from agent_autopsy.loaders.mast import load_mast
from agent_autopsy.loaders.mpbench import load_mpbench
from agent_autopsy.loaders.trail import load_trail
from agent_autopsy.loaders.whowhen import load_whowhen
from agent_autopsy.schema import Trace

DATASETS: dict[str, Callable[[Path], list[Trace]]] = {
    "whowhen-hc": lambda d: load_whowhen(d / "who_and_when", "hc"),
    "whowhen-ag": lambda d: load_whowhen(d / "who_and_when", "ag"),
    "agentrx-magentic": lambda d: load_agentrx(d / "agentrx", "magentic"),
    "agentrx-tau": lambda d: load_agentrx(d / "agentrx", "tau"),
    "trail-gaia": lambda d: load_trail(d / "trail", "gaia"),
    "trail-swe": lambda d: load_trail(d / "trail", "swe"),
    "mast": lambda d: load_mast(d / "mast"),
    "mpbench-auto": lambda d: load_mpbench(d / "mpbench", d / "who_and_when", "automatic"),
    "mpbench-manual": lambda d: load_mpbench(d / "mpbench", d / "who_and_when", "manual"),
}


def load(name: str, data_dir: Path) -> list[Trace]:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
    return DATASETS[name](Path(data_dir))
