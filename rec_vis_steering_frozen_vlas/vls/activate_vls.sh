# Source this file (do not execute it) to work in the VLS environment:
#   source rec_vis_steering_frozen_vlas/vls/activate_vls.sh
VLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VLS_DIR
export PATH="$HOME/.local/bin:$PATH"
export LIBERO_CONFIG_PATH="$VLS_DIR/.libero_config"   # keeps VLS's LIBERO paths apart from ~/.libero
export MUJOCO_GL=egl                                   # headless rendering
source "$VLS_DIR/.venv/bin/activate"
