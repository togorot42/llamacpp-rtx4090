#!/usr/bin/env python3
"""emit.py <port> <output> [times]: answers of a server that is already running, tokens kept for judge; times: at most per question."""

import json
import sys
import urllib.request
from pathlib import Path

SOURCE = Path(__file__).read_text(encoding="utf-8")
FILE = f"\n\n```python\n{SOURCE}```"
QUESTIONS = [
    ("copy", 6, "Rename the function `post` to `send` everywhere in this file, change nothing else, and return the complete file." + FILE),
    ("edit", 4, "Add a docstring to every function of this file and return the complete file." + FILE),
    ("code", 4, "Write a Python class for a thread-safe LRU cache with a time limit per entry, with pytest tests."),
    ("json", 2, "Return a JSON array of 40 fictional employees with id, name, department and salary, then the same array with every salary raised by 5 %."),
    ("table", 2, "Give a Markdown table of the 50 US states with capital and year of admission, then the same table sorted by year."),
    ("text", 4, "Tell the history of the railways in France, from 1827 to the present day, in ten paragraphs."),
]


def post(path, data):
    url = f"http://127.0.0.1:{sys.argv[1]}{path}"
    request = urllib.request.Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as answer:
        return json.load(answer)


def main():
    n_tokens, duration = 0, 0.0
    max_times = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        for name, times, question in QUESTIONS:
            messages = [{"role": "user", "content": question}]
            text = post("/apply-template", {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
            tokens = post("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
            for seed in range(1, min(times, max_times) + 1):
                sampling = {"seed": seed, "temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0, "repeat_penalty": 1}
                r = post("/completion", {"prompt": tokens, "n_predict": 2500, "return_tokens": True, **sampling})
                print(f"{name}{seed}", len(tokens), *tokens, *r["tokens"], file=output)
                n_tokens += len(r["tokens"])
                duration += r["timings"]["predicted_ms"] / 1000
    print(f"{n_tokens} tokens, {n_tokens / duration:.0f} tok/s")


if __name__ == "__main__":
    main()
