#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv sync --locked
.venv/bin/hf download zhouxueyang/LIBERO-Pro --repo-type dataset \
    --revision c86fc3b8293185a6f373677018ff3e37f8391602 --local-dir .data/LIBERO-Pro
cd .data/LIBERO-Pro
tr -d '\r' < SHA256SUMS.txt | sha256sum --quiet -c -
