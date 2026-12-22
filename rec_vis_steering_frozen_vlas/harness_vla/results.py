"""Rebuild resumable batch scores from RPent's atomic result artifacts."""
import csv
import json
from collections import defaultdict


def read_result(path, episode):
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    suite, task, seed = episode
    if data["task"] != dict(suite=suite, task=task, seed=seed):
        raise ValueError(f"Unexpected episode in {path}")
    if data["valid"] is not True or not isinstance(data["environment_success"], bool):
        return None
    return dict(suite=suite, task=task, seed=seed, success=int(data["environment_success"]),
                reason=data["termination_reason"], elapsed_s=data["elapsed_s"], result=str(path))


def write_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_scores(folder, completed):
    rows = [completed[key] for key in sorted(completed)]
    write_csv(folder / "episodes.csv", ["suite", "task", "seed", "success", "reason",
                                       "elapsed_s", "result"], rows)
    groups = defaultdict(list)
    for row in rows:
        suite = row["suite"]
        for key in [("task", f"{suite}/{row['task']}"), ("suite", suite),
                    ("perturbation", suite.rsplit("_", 1)[1]), ("overall", "all")]:
            groups[key].append(row["success"])
    summary = []
    for (level, name), scores in sorted(groups.items()):
        summary.append(dict(level=level, name=name, successes=sum(scores), episodes=len(scores),
                            success_rate=round(sum(scores) / len(scores), 6)))
    write_csv(folder / "summary.csv", ["level", "name", "successes", "episodes", "success_rate"], summary)
    return summary
