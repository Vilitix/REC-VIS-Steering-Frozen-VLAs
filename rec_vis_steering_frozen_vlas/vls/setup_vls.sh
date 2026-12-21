#!/usr/bin/env bash
# Install the environment for the VLS code in this folder.
#
#   bash rec_vis_steering_frozen_vlas/vls/setup_vls.sh
#
# VLS needs a modified fork of lerobot, which cannot live in the main uv environment, so it gets its
# own virtualenv (vls/.venv). The VLS code itself is already in this folder; only the two big forks it
# depends on are cloned here (git-ignored). Requirements: git, uv, an NVIDIA driver. Safe to re-run.
set -euo pipefail

VLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"

# Revisions pinned by VLS's own requirements.txt.
LEROBOT_REV=fbf0fb1e6a39a9223b61fcd09aead75c95363194
LIBERO_REV=6adba85c03663a7dac0df22ae54dbcf069f55623

command -v uv >/dev/null || { echo "uv not found. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

clone_at() { # url dir rev
    if [ ! -d "$2/.git" ]; then git clone --quiet "$1" "$2"; fi
    git -C "$2" checkout --quiet "$3"
}

echo "== 1/5 Clone the two forks VLS depends on (lerobot ~120 MB, LIBERO-PRO ~1.4 GB)"
# VLS declares them as submodules without recording commits, hence the manual clone.
mkdir -p "$VLS/third_party"
clone_at https://github.com/Treeeplanter/lerobot.git    "$VLS/third_party/lerobot"     "$LEROBOT_REV"
clone_at https://github.com/Treeeplanter/LIBERO-PRO.git "$VLS/third_party/libero_pro" "$LIBERO_REV"

echo "== 2/5 Create the virtual environment (Python 3.12)"
[ -e "$VLS/.venv" ] || uv venv --python 3.12 "$VLS/.venv"
PY="$VLS/.venv/bin/python"

echo "== 3/5 Install torch 2.7.1 (cu118, still supports Pascal GPUs) and the pinned requirements"
uv pip install --python "$PY" torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu118
uv pip install --python "$PY" --no-deps -r "$VLS/vls_requirements.txt"
uv pip install --python "$PY" --no-deps -e "$VLS/third_party/lerobot" -e "$VLS/third_party/libero_pro"
uv pip install --python "$PY" --no-deps torchcodec==0.5

echo "== 4/5 LIBERO config (kept here so it does not touch ~/.libero)"
mkdir -p "$VLS/.libero_config"
R="$VLS/third_party/libero_pro/libero/libero"
cat > "$VLS/.libero_config/config.yaml" <<EOF
assets: $R/./assets
bddl_files: $R/./bddl_files
benchmark_root: $R
datasets: $R/../datasets
init_states: $R/./init_files
EOF

echo "== 5/5 Smoke test"
LIBERO_CONFIG_PATH="$VLS/.libero_config" MUJOCO_GL=egl "$PY" - <<'EOF' 2>&1 | grep -v -i warn | tail -5
import torch
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
print("PI05Policy import ok")
EOF

echo
echo "Done. Next: source $VLS/activate_vls.sh   then   python3 $VLS/../evaluate_vls.py"
echo "Also needed once: accept https://huggingface.co/google/paligemma-3b-pt-224 and run 'hf auth login'."
