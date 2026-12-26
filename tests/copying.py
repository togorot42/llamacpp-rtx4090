#!/usr/bin/env python3
"""Speed when the answer copies the prompt, with and without ngram-mod, and on a new text.

Usage: copying.py <output.jsonl> [<model of settings.json> ...]

The model has to rename a function of bench.py and return the complete file: the result is compared with the expected file.
The server is restarted for each test, with a single answer per question.
"""

import re
import sys
import time
from pathlib import Path

from server import MODELS, SETTINGS, Server, write

FILE = (Path(__file__).resolve().parent / "bench.py").read_text(encoding="utf-8").strip()
COPY = "Rename the function `run_model` to `measure` everywhere in this file, change nothing else, and return the complete file in one code block.\n\n```python\n" + FILE + "\n```"
NEW = "Write a Python class for a thread-safe LRU cache with a time limit per entry, with pytest tests."


def run_model(name, ngram):
    with Server(name, ngram) as s:
        copy = s.question(COPY, 4000, 1, enable_thinking=False)
        block = re.search(r"```(?:python)?\n(.*?)\n```", copy["content"], re.DOTALL)
        new = s.question(NEW, 2000, 1, enable_thinking=False)
    return {"name": name, "ngram_mod": ngram, "copy": round(copy["timings"]["predicted_per_second"], 1), "copy_n": copy["timings"]["predicted_n"],
            "exact": bool(block) and block[1].strip() == FILE.replace("run_model", "measure"),
            "new": round(new["timings"]["predicted_per_second"], 1), "new_n": new["timings"]["predicted_n"], "date": time.strftime("%F %T")}


def main():
    with_ngram = [n for n in MODELS if "ngram-mod" in SETTINGS["models"][n]["args"]]
    if len(sys.argv) < 2 or set(sys.argv[2:]) - set(with_ngram):
        sys.exit(__doc__ + "\nModels: " + ", ".join(with_ngram))
    for name in sys.argv[2:] or with_ngram:
        for ngram in (False, True):
            r = run_model(name, ngram)
            write(sys.argv[1], r)
            print(f"{name:<26}{'with' if ngram else 'without'} ngram-mod: copy {r['copy']:7.1f} tok/s ({'exact' if r['exact'] else 'different'}), new text {r['new']:6.1f}", flush=True)


if __name__ == "__main__":
    main()
