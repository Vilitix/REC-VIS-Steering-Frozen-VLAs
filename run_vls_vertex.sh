#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PATH="$PWD/.data/google-cloud-sdk/bin:$PATH"
pkg=rec_vis_steering_frozen_vlas
run=("$pkg/vls/.venv/bin/python" -u "$pkg/run_vls_vertex.py")
session=vls400
out=.data/vls_runs/vertex400
if [[ ${1:-} == --best10 ]]; then
    shift
    session=vls400-best10
    out=.data/vls_runs/vertex400-dinov3-best10
    run+=(--best10)
elif [[ ${1:-} == --fkd ]]; then
    shift
    session=vls400-fkd
    out=.data/vls_runs/vertex400-dinov3-fkd
    run+=(--fkd)
elif [[ ${1:-} == --dinov3 ]]; then
    shift
    session=vls400-v3
    out=.data/vls_runs/vertex400-dinov3
    run+=(--dinov3)
fi
if [[ $# -gt 0 ]]; then
    [[ $# == 1 && $1 == --check ]] || exit 2
    exec "${run[@]}" --check
fi
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Already running. Use tmux attach -t $session"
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
mkdir -p "$out"
tmux new-session -d -s "$session" -c "$PWD" "exec ${run[*]} >>$out/run.log 2>&1"
echo "Started in tmux $session. Follow with tail -f $out/run.log"
