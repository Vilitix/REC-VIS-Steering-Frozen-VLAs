#!/usr/bin/env bash
# From the project root: bash rec_vis_steering_frozen_vlas/harness_vla/vertex100.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export PATH="$PWD/.data/google-cloud-sdk/bin:$PATH"
mode=guided
cohort=vertex100
suffix=""
action=run
for arg in "$@"; do
    case "$arg" in
        --report50) cohort=vertex50-toolcall ;;
        --medium) suffix=-medium ;;
        --plain) mode=plain ;;
        status|pause|stop|-h|--help) action=$arg ;;
    esac
done
cohort="$cohort$suffix"
session="$cohort-$mode"
out="$PWD/rec_vis_steering_frozen_vlas/harness_vla/.rpent/batches/$cohort/$mode"
cmd=("$PWD/.venv/bin/python" -u -m rec_vis_steering_frozen_vlas.harness_vla.vertex100)
if [[ $action != run ]]; then
    if [[ $action == status ]]; then
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Running in tmux $session"
        else
            echo "No active tmux session for $mode"
        fi
        if [[ -f $out/run.log ]]; then tail -n 3 "$out/run.log"; fi
    fi
    exec "${cmd[@]}" "$@"
fi
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Already running in tmux $session"
    exit 0
fi
mkdir -p "$out"
# Do not block deliberate suspend. Inhibit automatic idle sleep when supported.
if command -v systemd-inhibit >/dev/null && systemd-inhibit --what=idle --mode=block true 2>/dev/null; then
    cmd=(systemd-inhibit --what=idle --mode=block --why="Vertex LIBERO evaluation" "${cmd[@]}")
fi
tmux new-session -d -s "$session" -c "$PWD" bash -c 'log=$1; shift; exec "$@" >>"$log" 2>&1' _ "$out/run.log" "${cmd[@]}" "$@"
echo "Launched tmux $session. Follow with tail -f $out/run.log"
