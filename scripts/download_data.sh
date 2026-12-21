#!/usr/bin/env bash
# Download every dataset into ./data (or $1) at the revisions pinned in
# src/agent_autopsy/pins.py, then check the files against the pinned sha256.
# Existing folders are left alone; the check still covers them.
set -euo pipefail

DATA="${1:-data}"
PINS="$(dirname "$0")/../src/agent_autopsy/pins.py"
mkdir -p "$DATA"

fetch_git() {  # fetch_git <url> <dir> <commit>: that commit only, no history
  if [ -d "$DATA/$2" ]; then echo "skip $2 (exists)"; return; fi
  git init -q "$DATA/$2"
  git -C "$DATA/$2" remote add origin "$1"
  git -C "$DATA/$2" fetch -q --depth 1 origin "$3"
  git -C "$DATA/$2" -c advice.detachedHead=false checkout -q FETCH_HEAD
}

while read -r dir kind url rev; do
  case "$kind" in
    git) fetch_git "$url" "$dir" "$rev" ;;
    hf)  # Hugging Face dataset repo; the loaders read its JSON files, not the parquet copies
      if [ -d "$DATA/$dir" ]; then echo "skip $dir (exists)"; continue; fi
      GIT_LFS_SKIP_SMUDGE=1 git clone -q "$url" "$DATA/$dir"
      git -C "$DATA/$dir" -c advice.detachedHead=false checkout -q "$rev" ;;
    url)
      out="$DATA/$dir/$(basename "$url")"
      if [ -f "$out" ]; then echo "skip $dir (exists)"; continue; fi
      mkdir -p "$DATA/$dir"
      curl -fsSL --retry 3 -o "$out" "$url" ;;
    raw) MAST_LOGS="$url/$rev" ;;
  esac
done < <(python3 -I "$PINS")

# MP-Bench manual runs that are not Who&When point at MAST console logs: fetch each one.
python3 -I - "$DATA/mpbench" "$MAST_LOGS" <<'PY' | while read -r url out; do
import json, sys
from pathlib import Path
root, base = Path(sys.argv[1]), sys.argv[2]
runs = {json.loads(p.read_text())["log_source"] for p in root.glob("MP-Bench/*/manual/*.json")}
for src in sorted(r for r in runs if r.endswith("/console_log.txt")):
    rel = src.split("/tree/main/", 1)[1]
    for name in ("console_log.txt", "prompt.txt", "expected_answer.txt"):
        path = rel.rsplit("/", 1)[0] + "/" + name
        print(f"{base}/{path}", root / "logs" / path)
PY
  [ -f "$out" ] && continue
  mkdir -p "$(dirname "$out")"
  curl -fsSL --retry 3 -o "$out" "$url" || echo "missing: $url"
done

uv run autopsy --data-dir "$DATA" check-data  # fails loudly if anything differs from the pins
echo "done: $DATA"
