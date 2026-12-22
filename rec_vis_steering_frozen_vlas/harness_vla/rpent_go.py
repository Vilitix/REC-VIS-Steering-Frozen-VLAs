"""Configure an isolated Codex planner for OpenCode Go."""
import os
import subprocess
import sys
import uuid
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent / ".rpent"
MODEL = "deepseek-v4.1-flash"


def planner_env():
    key = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False).get("OPENCODE_API_KEY")
    if not key:
        raise SystemExit("Set OPENCODE_API_KEY in rec_vis_steering_frozen_vlas/.env")
    home = WORK / "codex"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(
        '[model_providers.rpent_proxy.env_http_headers]\n'
        '"x-opencode-session" = "REC_VIS_GO_SESSION"\n'
        '[shell_environment_policy]\n'
        'exclude = ["*KEY*", "*TOKEN*", "*SECRET*"]\n'
    )
    return dict(os.environ, CODEX_HOME=str(home), CODEX_API_KEY=key,
                CODEX_BASE_URL="https://opencode.ai/zen/go/v1", CODEX_MODEL=MODEL,
                REC_VIS_GO_SESSION=str(uuid.uuid4()))


if __name__ == "__main__":
    env = planner_env()
    args = [str(Path(sys.executable).with_name("rpent-check-llm")), "--planner", "codex", "--model", MODEL]
    raise SystemExit(subprocess.call(args, cwd=WORK, env=env))
