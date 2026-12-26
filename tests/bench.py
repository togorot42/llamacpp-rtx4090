#!/usr/bin/env python3
"""Speed: 3 questions × 3 seeds, 512 tokens per answer, then a prompt of 10,000 tokens.

Usage: bench.py <output.jsonl> [<model of settings.json> ...]      every model if none is named
       QUESTIONS=questions.json bench.py <output.jsonl> ...        other questions, a single seed

Without ngram-mod, which reuses the previous answers and would inflate the figures. Processor governor on "performance".
"""

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from server import MODELS, Server, write

# The published speeds were measured with the same questions in French; the speed with a draft depends on the text.
QUESTIONS = [
    "Write a Python function that merges two sorted lists into a single sorted list, with pytest unit tests.",
    "Explain simply, in English, the difference between TCP and UDP, with three concrete examples of use for each.",
    "A train leaves Paris at 2:10 pm at 280 km/h, another one leaves Lyon (465 km away) at 2:40 pm at 300 km/h in the opposite direction. At what time do they meet? Show the whole calculation.",
]
LONG = "".join(
    f"Section {i}. The rtx4090 server hosts language models served by llama-swap; each request loads the requested model, "
    "keeps it in memory for thirty minutes, then frees it if nobody is using it. " for i in range(1, 239)) + "\n\nSummarize this text in two sentences."


def run_model(name, questions, seeds):
    with Server(name, ngram=False) as s:
        s.question("say OK", 64, 1)  # warm-up
        t = [s.question(q, 512, g * 10 + i)["timings"] for g in range(seeds) for i, q in enumerate(questions)]
        long = s.question(LONG, 256, 7)["timings"]
        memory = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        speeds = [x["predicted_per_second"] for x in t]
        return {
            "name": name, "tg": round(statistics.mean(speeds), 2), "tgs": [round(x, 1) for x in speeds], "generated": sum(x["predicted_n"] for x in t),
            "proposed": sum(x.get("draft_n") or 0 for x in t), "kept": sum(x.get("draft_n_accepted") or 0 for x in t),
            "duration_ms": round(sum(x["predicted_ms"] for x in t)),
            "long_pp": round(long["prompt_per_second"]), "long_tg": round(long["predicted_per_second"], 1), "long_n": long["prompt_n"],
            "vram": int(memory.stdout), "date": time.strftime("%F %T"), "options": s.options}


def main():
    if len(sys.argv) < 2 or set(sys.argv[2:]) - set(MODELS):
        sys.exit(__doc__ + "\nModels: " + ", ".join(MODELS))
    others = os.environ.get("QUESTIONS")
    questions = json.loads(Path(others).read_text(encoding="utf-8")) if others else QUESTIONS
    for name in sys.argv[2:] or MODELS:
        r = run_model(name, questions, 1 if others else 3)
        write(sys.argv[1], r)
        print(f"{name:<26}{r['tg']:7.1f} tok/s   prompt {r['long_pp']:>6} tok/s   {r['vram']} MiB", flush=True)


if __name__ == "__main__":
    main()
