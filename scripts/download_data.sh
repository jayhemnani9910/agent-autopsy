#!/usr/bin/env bash
# Download every dataset into ./data (or $1). Existing folders are left alone.
set -euo pipefail

DATA="${1:-data}"
mkdir -p "$DATA"

clone() {  # clone <repo-url> <dir>
  if [ -d "$DATA/$2" ]; then echo "skip $2 (exists)"; return; fi
  git clone --depth 1 "$1" "$DATA/$2"
}

clone https://github.com/mingyin1/Agents_Failure_Attribution.git who_and_when
clone https://github.com/microsoft/AgentRx.git agentrx
clone https://github.com/patronus-ai/trail-benchmark.git trail

if [ -f "$DATA/mast/MAD_full_dataset.json" ]; then
  echo "skip mast (exists)"
else
  mkdir -p "$DATA/mast"
  curl -fsSL --retry 3 -o "$DATA/mast/MAD_full_dataset.json" \
    https://huggingface.co/datasets/mcemri/MAST-Data/resolve/main/MAD_full_dataset.json
fi

echo "done: $DATA"
