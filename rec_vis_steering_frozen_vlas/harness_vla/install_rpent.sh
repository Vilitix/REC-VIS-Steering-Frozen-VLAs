#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
uv sync --locked
work=rec_vis_steering_frozen_vlas/harness_vla/.rpent
mkdir -p "$work"
if [[ ${1:-} != --mujoco-only ]]; then
    # RPent's SAM3 wheel declares a NumPy 1.x constraint. Keep it outside the
    # project's dependency resolver and use the shared torch and image packages.
    uv pip install --target $work/sam3-python --no-deps \
      "sam3 @ git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8"
    digest=9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
    if [[ ! -f $work/sam3.pt ]]; then
        curl -fsSL --retry 2 https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt \
            -o $work/sam3.pt.partial
        echo "$digest  $work/sam3.pt.partial" | sha256sum -c -
        mv $work/sam3.pt.partial $work/sam3.pt
    else
        echo "$digest  $work/sam3.pt" | sha256sum -c -
    fi
fi
.venv/bin/python - <<'PY'
from robots.libero.memory import sync_version, GPT5
from rpent.utils.config import get_memory_dir
print(sync_version(version=GPT5, revision="main", cache_dir=get_memory_dir("libero") / ".versions"))
PY
