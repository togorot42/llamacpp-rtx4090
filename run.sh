#!/bin/bash
# run.sh: list of the models tuned for the 4090
# run.sh "<name>" [port] [more llama-server options]: runs the model with its settings
here=$(dirname "$(readlink -f "$0")")
exec python3 - "$here/settings.json" "$@" <<'PY'
import json, os, shlex, sys
S = json.load(open(sys.argv[1], encoding="utf-8"))
names = list(S["models"])
if len(sys.argv) < 3:
    print("\n".join(names))
    sys.exit()
if sys.argv[2] not in names:
    sys.exit(f"unknown model: {sys.argv[2]}\n" + "\n".join(names))
m = S["models"][sys.argv[2]]
args = [os.path.expanduser(a) for a in shlex.split(" ".join((S["common"], m["args"])))]
port = sys.argv[3] if len(sys.argv) > 3 else "8080"
prog = os.path.expanduser(S["program"])
os.environ.update(m.get("env", {}))
os.execv(prog, [prog, "--host", "127.0.0.1", "--port", port, *args, *sys.argv[4:]])
PY
