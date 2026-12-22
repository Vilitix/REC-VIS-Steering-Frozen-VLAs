"""Incremental, local outputs for the standalone PI05 evaluation."""
import csv
import json
import os
from collections import defaultdict
from datetime import datetime


class EvaluationResults:
    def __init__(self, root, config):
        self.folder = root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        self.folder.mkdir(parents=True)
        (self.folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        self.episodes = []
        self.tasks = defaultdict(list)
        self.suites = defaultdict(list)
        self.expected = config["episodes_per_task"]
        self.task_counts = {suite: len(names) for suite, names in config["tasks"].items()}

    def report(self, message):
        with (self.folder / "evaluation.log").open("a") as log:
            print(message, file=log)
        print(message, flush=True)

    def _write(self, name, columns, rows):
        # A stopped process leaves the previous complete CSV readable.
        temp = self.folder / (name + ".tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(self.folder / name)

    def record(self, suite, task, initial_state, seed, success, steps):
        score = int(success)
        self.episodes.append((suite, task, initial_state, seed, score, steps))
        self._write("episodes.csv", ("suite", "task", "initial_state", "seed", "success", "steps"),
                    self.episodes)
        self.tasks[suite, task].append(score)
        self.suites[suite].append(score)
        metrics = ("successes", "episodes", "expected_episodes", "success_rate")
        self._write("tasks.csv", ("suite", "task", *metrics), (
            (s, t, sum(values), len(values), self.expected, sum(values) / len(values))
            for (s, t), values in self.tasks.items()
        ))
        self._write("suites.csv", ("suite", *metrics), (
            (s, sum(values), len(values), self.expected * self.task_counts[s], sum(values) / len(values))
            for s, values in self.suites.items()
        ))
