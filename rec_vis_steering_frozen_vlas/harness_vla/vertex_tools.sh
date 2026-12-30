#!/usr/bin/env bash
# Matched experiment with required tool calls. No argument starts or resumes.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export PATH="$PWD/.data/google-cloud-sdk/bin:$PATH"
session=vertex50-required-guided
out="$PWD/rec_vis_steering_frozen_vlas/harness_vla/.rpent/batches/vertex50-required/guided"
cmd=("$PWD/.venv/bin/python" -u -m rec_vis_steering_frozen_vlas.harness_vla.vertex_tools)
for arg in "$@"; do
    case "$arg" in
        status|pause|stop|-h|--help) exec "${cmd[@]}" "$@" ;;
    esac
done
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Already running in tmux $session"
    exit 0
fi
mkdir -p "$out"
if command -v systemd-inhibit >/dev/null && systemd-inhibit --what=idle --mode=block true 2>/dev/null; then
    cmd=(systemd-inhibit --what=idle --mode=block --why="Vertex tool evaluation" "${cmd[@]}")
fi
tmux new-session -d -s "$session" -c "$PWD" bash -c 'log=$1; shift; exec "$@" >>"$log" 2>&1' _ "$out/run.log" "${cmd[@]}" "$@"
echo "Launched tmux $session. Follow with tail -f $out/run.log"
