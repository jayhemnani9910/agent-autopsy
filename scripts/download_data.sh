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

# MP-Bench (Adobe Research License): per-annotator step labels. Who&When-based entries reuse
# who_and_when above; the rest point at MAST console logs, fetched here one run at a time.
clone https://github.com/adobe-research/multi-agent-eval-bench.git mpbench
python3 -I - "$DATA/mpbench" <<'PY' | while read -r url out; do
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
runs = {json.loads(p.read_text())["log_source"] for p in root.glob("MP-Bench/*/manual/*.json")}
for src in sorted(r for r in runs if r.endswith("/console_log.txt")):
    rel = src.split("/tree/main/", 1)[1]
    base = "https://raw.githubusercontent.com/multi-agent-systems-failure-taxonomy/MAST/main/"
    for name in ("console_log.txt", "prompt.txt", "expected_answer.txt"):
        path = rel.rsplit("/", 1)[0] + "/" + name
        print(base + path, root / "logs" / path)
PY
  [ -f "$out" ] && continue
  mkdir -p "$(dirname "$out")"
  curl -fsSL --retry 3 -o "$out" "$url" || echo "missing: $url"
done

echo "done: $DATA"
