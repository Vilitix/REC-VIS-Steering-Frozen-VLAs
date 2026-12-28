"""Harness VLA on Vertex AI using a loopback Responses to Vertex Chat adapter.

No option runs five pilot trials. --batch runs or resumes 100 episodes,
--batch --dry-run previews them and --offline checks the adapter.
"""
import argparse
import json
import os
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from rec_vis_steering_frozen_vlas.harness_vla import run_rpent as run
from rec_vis_steering_frozen_vlas.harness_vla.results import write_csv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rec_vis_steering_frozen_vlas.run_vls_vertex import URL, MODEL, credentials

OUT = run.WORK / "runs" / "vertex-pilot" / run.RUN_TAG
EPISODES = [("libero_object_swap", 2, 0), ("libero_goal_task", 0, 0),
            ("libero_object_task", 1, 0), ("libero_goal_swap", 1, 0),
            ("libero_object_swap", 2, 1)]
# The two conditions where VLS improved most over PI05, 5 tasks x 10 seeds each.
# "vertex-object100" is the first run, made before the adapter asked for missing tool calls.
BATCH = dict(BATCH_NAME="vertex-object100-toolcall", BASE_SUITES=("object",), PERTURBATIONS=("task", "swap"),
             TASKS=(0, 1, 2, 3, 4), EPISODES_PER_TASK=10)
BATCH_SEGMENTATION = "sam3-int8"  # learned masks, no privileged simulator state
FLASH_1017 = "deepseek-ai/deepseek-v4.1-flash-1017-maas"
MATCHED = [EPISODES[2], EPISODES[3], EPISODES[4]]
MATCHED_OUT = run.WORK / "runs" / "vertex-1017-matched" / run.RUN_TAG
TOOLS_OUT = run.WORK / "runs" / "vertex-1017-required" / run.RUN_TAG


def usd(usage, model):
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    rate = {MODEL: 0.03, FLASH_1017: 0.006}[model]
    return (0.30 * (usage["prompt_tokens"] - cached) + rate * cached
            + 1.20 * usage["completion_tokens"]) / 1e6


def costs(folder, model):
    """Include paid attempts even when they did not produce a valid score."""
    for path in sorted(folder.glob("*/*/usage.jsonl")):
        result = path.parent / "planner/result.json"
        trial = json.loads(result.read_text()) if result.exists() else {}
        calls = [json.loads(line) for line in path.read_text().splitlines()]
        usage = [call["usage"] for call in calls]
        yield dict(episode=path.parent.parent.name, valid=trial.get("valid", False),
                   success=trial.get("environment_success"), elapsed=trial.get("elapsed_s"),
                   provider=round(sum(call["seconds"] for call in calls), 2), calls=len(calls),
                   input=sum(u["prompt_tokens"] for u in usage),
                   cached=sum((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) for u in usage),
                   output=sum(u["completion_tokens"] for u in usage),
                   usd=round(sum(usd(u, model) for u in usage), 9))


def save_costs(folder, model):
    rows = list(costs(folder, model))
    if rows:
        write_csv(folder / "cost.csv", list(rows[0]), rows)
    return sum(row["usd"] for row in rows)


def blocks(content):
    if isinstance(content, str):
        return content
    result = []
    for part in content:
        if part["type"] == "input_image":
            result.append(dict(type="image_url", image_url=dict(url=part["image_url"])))
        elif part["type"] in ("text", "input_text", "output_text"):
            result.append(dict(type="text", text=part["text"]))
        else:
            raise ValueError(part["type"])
    return result


def tool_name(item):
    prefix = item.get("namespace")
    return f"{prefix}__{item['name']}" if prefix else item["name"]


def chat(data):
    messages = []
    if data.get("instructions"):
        messages.append(dict(role="system", content=data["instructions"]))
    for item in data["input"]:
        kind = item.get("type", "message")
        if kind == "message":
            role = item["role"]
            messages.append(dict(role="system" if role == "developer" else role,
                                 content=blocks(item["content"])))
        elif kind == "function_call":
            fn = dict(name=tool_name(item), arguments=item["arguments"])
            call = dict(type="function", id=item["call_id"], function=fn)
            if messages and messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append(dict(role="assistant", tool_calls=[call], content=None))
        elif kind == "function_call_output":
            content = blocks(item["output"])
            images = []
            if isinstance(content, list):
                images = [p for p in content if p["type"] == "image_url"]
                content = "\n".join(p["text"] for p in content if p["type"] == "text")
            messages.append(dict(role="tool", tool_call_id=item["call_id"], content=content or "See image"))
            if images:
                messages.append(dict(role="user", content=images))
        elif kind != "reasoning":
            raise ValueError(kind)
    # Vertex accepts at most 32 images. Evict old frames in blocks to keep
    # the prompt prefix stable between evictions, retaining all textual results.
    images = [part for m in messages if isinstance(m.get("content"), list)
              for part in m["content"] if part["type"] == "image_url"]
    if len(images) > 32:
        count = ((len(images) - 33) // 16 + 1) * 16
        for part in images[:count]:
            part.clear()
            part.update(type="text", text="[older camera frame omitted]")
    tools, names = [], {}
    for group in data.get("tools", []):
        nested = group["type"] == "namespace"
        for t in (group["tools"] if nested else [group]):
            if t["type"] != "function":
                continue
            identity = dict(name=t["name"])
            if nested:
                identity["namespace"] = group["name"]
            name = tool_name(identity)
            names[name] = identity
            fn = {k: t[k] for k in ("description", "parameters") if k in t}
            tools.append(dict(type="function", function=dict(name=name, **fn)))
    payload = dict(model=MODEL, messages=messages, max_completion_tokens=8192)
    if tools:
        payload["tools"] = tools
    return payload, names


def events(reply, names):
    uid = uuid.uuid4().hex
    response = dict(id="resp_" + uid, object="response", status="in_progress", output=[])
    yield "response.created", dict(response=response)
    msg = reply["choices"][0]["message"]
    output = []
    if msg.get("content"):
        part = dict(type="output_text", text=msg["content"], annotations=[])
        output.append(dict(type="message", role="assistant", id="msg_" + uid,
                           content=[part], status="completed"))
    for call in msg.get("tool_calls") or []:
        output.append(dict(type="function_call", id="fc_" + uuid.uuid4().hex,
                           call_id=call["id"], status="completed", arguments=call["function"]["arguments"], **names[call["function"]["name"]]))
    if not output:
        raise ValueError("Empty planner reply")
    for i, item in enumerate(output):
        start = dict(item, status="in_progress")
        if item["type"] == "message":
            start["content"] = []
        else:
            start["arguments"] = ""
        yield "response.output_item.added", dict(output_index=i, item=start)
        if item["type"] == "message":
            yield "response.output_text.delta", dict(output_index=i, item_id=item["id"],
                                                      content_index=0, delta=msg["content"])
        yield "response.output_item.done", dict(output_index=i, item=item)
    u = reply["usage"]
    usage = dict(input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"],
                 input_tokens_details=dict(cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens",0)),
                 output_tokens_details=dict(reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                 total_tokens=u["total_tokens"])
    yield "response.completed", dict(response=dict(response, status="completed", output=output, usage=usage))


MAX_REMINDERS = 3
REMINDER = ("You did not call a tool, so nothing was executed. "
            "Call the tool for your next step now, or call finish if the episode is over.")


def require_tool_call(payload, ask, log=lambda entry: None):
    """Codex ends the episode on a reply without a tool call, even one that only announces
    the next action. Ask again before passing such a reply on. ask returns None on HTTP errors."""
    reply = ask(payload)
    said = []
    for attempt in range(1, MAX_REMINDERS + 1):
        if reply is None or not payload.get("tools"):
            return reply
        choice = reply["choices"][0]
        if choice["message"].get("tool_calls"):
            break
        text = choice["message"].get("content")
        log(dict(attempt=attempt, finish_reason=choice.get("finish_reason"), content=text))
        messages = list(payload["messages"])
        if text:
            said.append(text)
            messages.append(dict(role="assistant", content=text))
        payload = dict(payload, messages=messages + [dict(role="user", content=REMINDER)])
        reply = ask(payload)
    if reply is not None and said:
        # Keep the announcements in the history that Codex stores.
        message = reply["choices"][0]["message"]
        message["content"] = "\n".join(said + [message.get("content") or ""]).strip()
    return reply


class Handler(BaseHTTPRequestHandler):
    def record(self, name, entry):
        with (self.server.folder / name).open("a") as f:
            print(json.dumps(entry), file=f)

    def ask(self, payload):
        """Call Vertex once. On an HTTP error, forward the status to Codex and return None."""
        with self.server.lock:
            if self.server.spent >= self.server.stop_at:
                self.send_error(402, "Pilot spending threshold reached")
                return None
            # Keep a conservative reservation if a request fails without usage.
            self.server.spent += 0.34
        t = time.monotonic()
        res = httpx.post(URL + "/chat/completions", json=payload, timeout=160,
                         headers={"Authorization": "Bearer " + self.server.token()})
        if res.status_code != 200:
            print("Vertex error", res.status_code, res.text[:250], flush=True)
            self.send_error(res.status_code)
            return None
        reply = res.json()
        charge = usd(reply["usage"], self.server.model)
        with self.server.lock:
            self.record("usage.jsonl", dict(seconds=time.monotonic()-t, usage=reply["usage"],
                                            model=self.server.model, usd=charge,
                                            tool_choice=payload.get("tool_choice", "auto"),
                                            finish_reason=reply["choices"][0].get("finish_reason")))
            self.server.spent += charge - 0.34
            print(f"Vertex estimated total ${self.server.spent:.4f}", flush=True)
        return reply

    def do_POST(self):
        if self.path != "/v1/responses" or self.headers.get("Authorization") != "Bearer " + self.server.key:
            return self.send_error(403)
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.headers.get("Content-Encoding") == "zstd":
            import zstandard
            raw = zstandard.ZstdDecompressor().decompress(raw, max_output_size=200_000_000)
        data = json.loads(raw)
        payload, names = chat(data)
        if self.server.offline: print([(x["type"],x.get("name")) for x in data.get("tools",[])])
        payload["model"] = self.server.model
        # The batch opts in explicitly. Historical pilots use the provider default.
        if effort := getattr(self.server, "reasoning_effort", None):
            payload["reasoning_effort"] = effort
        if self.server.require_tools and payload.get("tools"):
            payload["tool_choice"] = "required"
        if self.server.offline:
            reply = dict(choices=[dict(message=dict(content="OK"))],
                         usage=dict(prompt_tokens=5, completion_tokens=1, total_tokens=6))
        else:
            with self.server.lock:
                if self.server.spent >= self.server.stop_at:
                    return self.send_error(402, "Pilot spending threshold reached")
                # Keep a conservative reservation if a request fails without usage.
                self.server.spent += 0.34
            t = time.monotonic()
            res = httpx.post(URL + "/chat/completions", json=payload, timeout=160,
                             headers={"Authorization": "Bearer " + self.server.token()})
            if res.status_code != 200:
                print("Vertex error", res.status_code, res.text[:250], flush=True)
                return self.send_error(res.status_code)
            reply = res.json()
            charge = usd(reply["usage"], self.server.model)
            with self.server.lock:
                with (self.server.folder / "usage.jsonl").open("a") as f:
                    print(json.dumps(dict(seconds=time.monotonic()-t, usage=reply["usage"],
                                          model=self.server.model, usd=charge,
                                          reasoning_effort=effort,
                                          reasoning_observed=bool(reply["choices"][0]["message"].get("reasoning_content")),
                                          tool_choice=payload.get("tool_choice", "auto"),
                                          finish_reason=reply["choices"][0].get("finish_reason"))), file=f)
                self.server.spent += charge - 0.34
                print(f"Vertex estimated total ${self.server.spent:.4f}", flush=True)
        stream = list(events(reply, names))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i, (kind, body) in enumerate(stream):
            event = json.dumps(dict(type=kind, sequence_number=i, **body))
            self.wfile.write(f"event: {kind}\ndata: {event}\n\n".encode())


def configure_batch():
    """Apply BATCH and go seed by seed, so a partial run still covers every task equally."""
    for name, value in BATCH.items():
        setattr(run, name, value)
    by_task = run.schedule
    run.schedule = lambda: sorted(by_task(), key=lambda episode: episode[2])
    return run.WORK / "batches" / run.BATCH_NAME / BATCH_SEGMENTATION / run.RUN_TAG


def run_batch(folder):
    """Relaunch after a crash. Stop after three attempts without a new result."""
    def finished():
        path = folder / "episodes.csv"
        return len(path.read_text().splitlines()) if path.exists() else 0

    failures = 0
    while True:
        before = finished()
        try:
            return run.batch(BATCH_SEGMENTATION)
        except (Exception, SystemExit) as exc:
            print(f"Batch interrupted: {type(exc).__name__}: {exc}", flush=True)
            failures = 1 if finished() > before else failures + 1
            if failures >= 3:
                raise SystemExit("Stopped after three attempts without progress. Relaunch to resume.")
            time.sleep(30)


def main(offline=False, matched=False, require_tools=False, batch=False):
    folder, episodes = OUT, EPISODES
    if matched:
        folder, episodes = MATCHED_OUT, MATCHED
    elif require_tools:
        folder, episodes = TOOLS_OUT, [("libero_goal_swap", 1, 0)]
    folder.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.model = FLASH_1017 if matched or require_tools else MODEL
    server.require_tools = require_tools
    server.lock = threading.Lock()
    server.stop_at = 0.45 if matched or require_tools else float("inf")
    server.spent = 0 if offline else save_costs(folder, server.model)
    if not offline and (matched or require_tools):
        other = MATCHED_OUT if require_tools else TOOLS_OUT
        server.spent += sum(row["usd"] for row in costs(other, server.model))
    server.key = secrets.token_urlsafe(32)
    server.offline = offline
    if not offline:
        server.token = credentials()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home = folder / "codex"
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text('[shell_environment_policy]\nexclude = ["*KEY*", "*TOKEN*", "*SECRET*"]\n')
    env = dict(os.environ, CODEX_API_KEY=server.key, CODEX_HOME=str(home),
               CODEX_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1", CODEX_MODEL=run.MODEL)
    run.planner_env = lambda: env
    if offline:
        import subprocess
        return subprocess.call([str(Path(sys.executable).with_name("rpent-check-llm")),
                                "--planner", "codex", "--model", run.MODEL], env=env, cwd=run.WORK)
    if batch:
        server.folder = configure_batch()
        server.folder.mkdir(parents=True, exist_ok=True)
        return run_batch(server.folder)
    completed = {}
    for episode in episodes:
        root = folder / "_".join(map(str, episode))
        row = next((r for p in root.glob("*/planner/result.json") if (r := run.read_result(p, episode))), None)
        if not row:
            if server.spent >= server.stop_at:
                raise SystemExit("Pilot spending threshold reached")
            server.folder = root / run.timestamp()
            with run.simulator_service("sam3-int8", episode, server.folder) as (_, url):
                run.plan(url, episode, server.folder)
            save_costs(folder, server.model)
            row = run.read_result(server.folder / "planner/result.json", episode)
            if not row:
                raise RuntimeError(f"Invalid trial {episode}")
        completed[episode] = row
        run.save_scores(folder, completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="With --batch, print the schedule only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Check the adapter without Vertex")
    mode.add_argument("--batch", action="store_true", help="Run or resume the 100 Object episodes")
    mode.add_argument("--matched", action="store_true", help="Repeat three prior trials on Flash-1017")
    mode.add_argument("--require-tools", action="store_true", help="Repeat goal swap 1 seed 0 with required tool calls")
    options = vars(parser.parse_args())
    if options.pop("dry_run"):
        if not options["batch"]:
            parser.error("--dry-run needs --batch")
        configure_batch()
        sys.exit(run.batch(BATCH_SEGMENTATION, dry_run=True))
    sys.exit(main(**options))
