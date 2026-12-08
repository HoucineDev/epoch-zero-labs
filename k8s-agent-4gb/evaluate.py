"""Runs every question several times against one model and writes the results as JSON."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import asdict

from agent import ask

# Each question has an answer that can be checked against the cluster state in scenario.yaml.
# `need` lists patterns that must all appear in the answer; `forbid` lists patterns that must not.
QUESTIONS = [
    {"id": "count-ready", "q": "How many pods in the shop namespace are ready (READY 1/1)?",
     "need": [r"\b(3|three)\b"]},
    {"id": "image-pull", "q": "One deployment in the shop namespace cannot pull its image. Which deployment, and which image?",
     "need": [r"checkout", r"9\.99"]},
    {"id": "crash-log", "q": "The worker deployment in the shop namespace keeps restarting. What error does it log?",
     "need": [r"database|db\.shop"]},
    {"id": "pending", "q": "Why is the reports pod in the shop namespace not running?",
     "need": [r"cpu", r"insufficient|64|request"], "forbid": [r"image"]},
    {"id": "node-version", "q": "What is the name of the cluster's node and which Kubernetes version does it run?",
     "need": [r"ez-agent-control-plane", r"1\.31"]},
    {"id": "unhealthy-list", "q": "List every deployment in the shop namespace that does not have all its replicas available.",
     "need": [r"checkout", r"worker", r"reports"],
     # naming the healthy deployment as unhealthy is wrong; saying it is fine is not
     "forbid": [r"\bweb\b(?![^.\n]*(fully available|3/3|is available|healthy))"]},
]


def correct(answer: str, question: dict) -> bool:
    text = answer.lower()
    return all(re.search(p, text) for p in question["need"]) and not any(
        re.search(p, text) for p in question.get("forbid", [])
    )


def vram_used_mib(base_url: str) -> int | None:
    """GPU memory in use on this machine, or None when the model runs somewhere else."""
    if "127.0.0.1" not in base_url and "localhost" not in base_url:
        return None
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout
    return int(out.strip().splitlines()[0])


def rescore(paths: list[str]) -> None:
    """Applies the current checks to answers already recorded, without running any model."""
    by_id = {q["id"]: q for q in QUESTIONS}
    for path in paths:
        with open(path) as handle:
            rows = json.load(handle)
        for row in rows:
            row["correct"] = row["stopped"] == "answered" and correct(row["answer"], by_id[row["question"]])
        with open(path, "w") as handle:
            json.dump(rows, handle, indent=1)
        print(f"{path}: {sum(r['correct'] for r in rows)}/{len(rows)}")


def main() -> None:
    if sys.argv[1] == "--rescore":
        return rescore(sys.argv[2:])
    label, base_url, kubeconfig, runs, out_path = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    only = set(sys.argv[6].split(",")) if len(sys.argv) > 6 else None  # optional: question ids to run
    results = []
    for question in QUESTIONS:
        if only and question["id"] not in only:
            continue
        for run in range(runs):
            trace = ask(question["q"], base_url, kubeconfig)
            row = {"model": label, "question": question["id"], "run": run,
                   "correct": trace.stopped == "answered" and correct(trace.answer, question),
                   "vram_mib": vram_used_mib(base_url), **asdict(trace)}
            results.append(row)
            print(f"{label} {question['id']:<15} run {run} {'OK  ' if row['correct'] else 'FAIL'} "
                  f"steps={trace.steps} calls={trace.tool_calls} {trace.wall_seconds:5.1f}s {trace.stopped}", flush=True)
            with open(out_path, "w") as handle:
                json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
