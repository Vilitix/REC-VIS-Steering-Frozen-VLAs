"""Reconcile Vertex retries with the replies received by Codex, without API calls."""
import json
from pathlib import Path


def received_retries(attempt):
    """Codex sees only the last reply in each reminder chain.

    An in-flight request can finish after RPent closes the planner. Match the
    prefix of final replies to both token totals in the recorded transcript.
    Leave ambiguous or incomplete records unclassified.
    """
    try:
        transcript, = (attempt / "planner").glob("transcript_*.json")
        stats = json.loads(transcript.read_text())["stats"]
        if not stats["usage_observed"]:
            return None
        expected = (stats["total_input_tokens"], stats["total_output_tokens"])
        turns = []
        for line in (attempt / "usage.jsonl").read_text().splitlines():
            reply = json.loads(line)
            if reply["retry"] == 0:
                turns.append([])
            if not turns or reply["retry"] != len(turns[-1]):
                return None
            turns[-1].append(reply)
        inputs = outputs = 0
        for count, turn in enumerate(turns, 1):
            usage = turn[-1]["usage"]
            inputs += usage["prompt_tokens"]
            outputs += usage["completion_tokens"]
            if (inputs, outputs) == expected:
                return dict(received_retries=sum(len(t) - 1 for t in turns[:count]),
                            recovered_turns=sum(len(t) > 1 and t[-1]["tool_called"] for t in turns[:count]),
                            undelivered_retries=sum(len(t) - 1 for t in turns[count:]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def report(completed):
    rows = [received_retries(Path(row["result"]).parents[1]) for row in completed.values()]
    matched = [r for r in rows if r is not None]
    return dict(matched=len(matched), unmatched=len(rows) - len(matched),
                episodes_with_retries=sum(r["received_retries"] > 0 for r in matched),
                received_retries=sum(r["received_retries"] for r in matched),
                recovered_turns=sum(r["recovered_turns"] for r in matched),
                undelivered_retries=sum(r["undelivered_retries"] for r in matched))
