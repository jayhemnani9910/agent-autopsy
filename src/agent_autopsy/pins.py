"""Pinned dataset versions: where scripts/download_data.sh fetches each source from, and the
sha256 of the files the loaders read, so results can name the exact data they came from.

Stdlib only: the download script runs this file directly to list what to fetch.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

# source dir under data/ -> how to fetch it, at which revision, and what the loaders read
SOURCES: dict[str, dict] = {
    "who_and_when": {
        "fetch": "hf",
        "repo": "https://huggingface.co/datasets/Kevin355/Who_and_When",
        "rev": "59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c",
        "files": ["Who&When/*/*.json"],
        "sha256": "762c764dac2fa5263c456ffebb49796f5caef32c772af3834c0f1ac43614ee43",
    },
    "agentrx": {
        "fetch": "git",
        "repo": "https://github.com/microsoft/AgentRx.git",
        "rev": "7a18c79708e7671be15124460f4f7296107c2a55",
        "files": [
            "data/ground_truth/*.json",
            "data/magentic_dataset*/*.json",
            "data/tau_retail/*.json",
        ],
        "sha256": "2d1876b5aa63906ac25f6f2865db38a49d1e10a977e71073afb068c1f0e97c60",
    },
    "trail": {
        "fetch": "git",
        "repo": "https://github.com/patronus-ai/trail-benchmark.git",
        "rev": "0ffbed9db859b4a66250dc783fa4dccf86869595",
        "files": ["benchmarking/data/*/*.json", "benchmarking/processed_annotations_*/*.json"],
        "sha256": "a4513488f4c3373e09db2a1a836d380f03795fd30a7e79b3dd701289bfda8cc0",
    },
    "mast": {
        "fetch": "url",
        "repo": "https://huggingface.co/datasets/mcemri/MAST-Data/resolve/"
        "95118ac951421753cf1deb87ddea3b01e693c41b/MAD_full_dataset.json",
        "rev": "95118ac951421753cf1deb87ddea3b01e693c41b",
        "files": ["MAD_full_dataset.json"],
        "sha256": "a1c6c1236dabb9ef60fd41ff560c14ba62175440e26660743d6a8a346b7b4865",
    },
    "mpbench": {
        "fetch": "git",
        "repo": "https://github.com/adobe-research/multi-agent-eval-bench.git",
        "rev": "b8042d410850672ea5bee4b1031c6cde9028e099",
        # console logs of the MAST runs, fetched from MAST_LOGS at MAST_LOGS_REV
        "files": ["MP-Bench/*/*/*.json", "logs/**/*.txt"],
        "sha256": "a162b43a1357cc64381b7b77fcbcbeb848fbe692fed319d5b621e09cf119f245",
    },
}
MAST_LOGS = "https://raw.githubusercontent.com/multi-agent-systems-failure-taxonomy/MAST"
MAST_LOGS_REV = "a70542e541b2104ef8fcd785778179e173fb8d70"

# dataset name -> the source dirs its loader reads
DATASET_SOURCES = {
    "whowhen-hc": ["who_and_when"],
    "whowhen-ag": ["who_and_when"],
    "agentrx-magentic": ["agentrx"],
    "agentrx-tau": ["agentrx"],
    "trail-gaia": ["trail"],
    "trail-swe": ["trail"],
    "mast": ["mast"],
    "mpbench-auto": ["mpbench", "who_and_when"],
    "mpbench-manual": ["mpbench", "who_and_when"],
}

MARKER = ".pinned"  # written by `autopsy check-data` once a data dir matches every pin


class DataMismatch(RuntimeError):
    """The data on disk is not the pinned version."""


def content_hash(root: Path, globs: list[str]) -> str:
    """sha256 over every matching file's path and sha256, in path order."""
    files = sorted({p for g in globs for p in Path(root).glob(g) if p.is_file()})
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(root).as_posix()}\t".encode())
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


def versions(data_dir: Path, datasets: list[str]) -> dict[str, dict]:
    """For each source the datasets read: the pinned revision and the sha256 found on disk."""
    names = sorted({s for d in datasets for s in DATASET_SOURCES[d]})
    return {
        s: {"rev": SOURCES[s]["rev"], "sha256": content_hash(data_dir / s, SOURCES[s]["files"])}
        for s in names
    }


def check(data_dir: Path, datasets: list[str]) -> dict[str, dict]:
    """The versions of a pinned data dir; raises DataMismatch if any source differs."""
    found = versions(data_dir, datasets)
    bad = [s for s, v in found.items() if v["sha256"] != SOURCES[s]["sha256"]]
    if bad:
        raise DataMismatch(
            f"data in {data_dir} is not the pinned version for: {', '.join(bad)}. "
            "Re-download with scripts/download_data.sh, or update agent_autopsy/pins.py."
        )
    return found


if __name__ == "__main__":  # for scripts/download_data.sh: one "dir fetch url rev" per line
    for name, s in SOURCES.items():
        print(name, s["fetch"], s["repo"], s["rev"])
    print("mast_logs", "raw", MAST_LOGS, MAST_LOGS_REV)
