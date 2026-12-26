#!/usr/bin/env python3
"""Downloads a model of settings.json and its draft into ~/models, at the measured revision.

download.py                    list of the models and space needed
download.py "Qwen3.8 27B"      downloads and verifies the SHA-256 checksums

Resumes an interrupted download. For Qwen4 and Mistral, also makes the MTP head with llama-quantize: build first.
"""

import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))["models"]
SOURCES = json.loads((HERE / "files.json").read_text(encoding="utf-8"))
FILES = {f["file"]: f for f in SOURCES["files"]}
DERIVED = {f["file"]: f for f in SOURCES["derived"]}
FOLDER = Path.home() / "models"
QUANTIZE = Path.home() / "llama.cpp-optim/build/bin/llama-quantize"


def needs(name):
    """(files to download, files to make) for a model."""
    wanted = re.findall(r"~/models/(\S+\.gguf)", MODELS[name]["args"])
    wanted += [v.replace("-00001-of-", "-00002-of-") for v in wanted if "-00001-of-00002" in v]
    derived = [v for v in wanted if v.startswith("derived/")]
    return [v for v in wanted if v in FILES] + [DERIVED[v]["source"] for v in derived if v in DERIVED], derived


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    if checksum(path) != expected:
        sys.exit(f"{path}: different checksum, delete the file and start again")
    print(f"{path.relative_to(FOLDER)}: verified", flush=True)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        print(__doc__)
        for name in MODELS:
            print(f"{name:<28}{sum(FILES[f]['size'] for f in needs(name)[0]) / 1e9:6.1f} GB")
        sys.exit(len(sys.argv) > 1)
    files, derived = needs(sys.argv[1])
    for name in files:
        f, target = FILES[name], FOLDER / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != f["size"]:
            print(f"{name} ({f['size'] / 1e9:.1f} GB)", flush=True)
            link = f"https://huggingface.co/{f['repo']}/resolve/{f['revision']}/{f['hf_file']}"
            subprocess.run(["curl", "-fL", "-C", "-", "--retry", "5", "-o", str(target), link], check=True)
        verify(target, f["sha256"])
    for name in derived:
        target = FOLDER / name
        if name not in DERIVED:
            print(f"{name}: to be converted by hand, see the README" if not target.exists() else f"{name}: present")
            continue
        d = DERIVED[name]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([QUANTIZE, *shlex.split(d["options"]), FOLDER / d["source"], target, d["type"]], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        verify(target, d["sha256"])


if __name__ == "__main__":
    main()
