"""Runs a model of settings.json and asks it questions. Shared by bench.py and copying.py."""

import json
import os
import shlex
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

SETTINGS = json.loads((Path(__file__).resolve().parent.parent / "settings.json").read_text(encoding="utf-8"))
MODELS = list(SETTINGS["models"])
PORT = 18123


class Server:
    def __init__(self, name, ngram):
        model = SETTINGS["models"][name]
        self.options = f"{SETTINGS['common']} {model['args']}"
        if not ngram:
            self.options = self.options.replace(",ngram-mod", "")
        self.env = {**os.environ, **model.get("env", {})}

    def __enter__(self):
        command = [SETTINGS["program"], "--host", "127.0.0.1", "--port", str(PORT), *shlex.split(self.options)]
        self.log = tempfile.TemporaryFile("w+", errors="replace")
        self.program = subprocess.Popen([os.path.expanduser(a) for a in command], env=self.env, stdout=self.log, stderr=self.log)
        for _ in range(1200):
            if self.program.poll() is not None:
                self.log.seek(0)
                raise RuntimeError("the server stopped:\n" + "".join(self.log.readlines()[-5:]))
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).close()
                return self
            except OSError:
                time.sleep(0.5)
        self.program.kill()
        raise RuntimeError("the server did not answer within ten minutes")

    def __exit__(self, *_):
        self.program.terminate()
        self.program.wait(60)
        self.log.close()

    def post(self, path, data):
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(data).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as answer:
            return json.load(answer)

    def question(self, text, n, seed, **template):
        prompt = self.post("/apply-template", {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": template})["prompt"]
        sampling = {"seed": seed, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
        return self.post("/completion", {"prompt": prompt, "n_predict": n, "cache_prompt": False, **sampling})


def write(output, line):
    with open(output, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
