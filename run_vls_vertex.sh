#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PATH="$PWD/.data/google-cloud-sdk/bin:$PATH"
pkg=rec_vis_steering_frozen_vlas
run=("$pkg/vls/.venv/bin/python" -u "$pkg/run_vls_vertex.py")
if [[ $# -gt 0 ]]; then
    [[ $# == 1 && $1 == --check ]] || exit 2
    exec "${run[@]}" --check
fi
if tmux has-session -t '=vls400' 2>/dev/null; then
    echo "Already running. Use tmux attach -t vls400"
    exit 0
fi
if ! "${run[@]}" --auth; then
    if [[ -n ${GOOGLE_APPLICATION_CREDENTIALS:-} ]]; then
        echo "Check GOOGLE_APPLICATION_CREDENTIALS." >&2
        exit 1
    fi
    gcloud auth application-default login --no-launch-browser --disable-quota-project
    "${run[@]}" --auth
fi
out=.data/vls_runs/vertex400
mkdir -p "$out"
tmux new-session -d -s vls400 -c "$PWD" "exec ${run[*]} >>$out/run.log 2>&1"
echo "Started in tmux vls400. Follow with tail -f $out/run.log"
