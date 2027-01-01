"""Bounded local subprocess for user-initiated work, separate from the training queue."""

import json
import subprocess
import sys
import threading

from .errors import Problem


def execute(home, scratch, module, prefix, data, update, canceled, fallback):
    args = [sys.executable, "-I", "-B", "-u", "-X", "utf8", "-m", module, str(home), str(scratch)]
    message = {}
    with subprocess.Popen(args, cwd=home, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                          start_new_session=sys.platform != "win32", close_fds=True) as child:
        def watch():
            while child.poll() is None:
                if canceled():
                    child.kill()
                    return
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            child.stdin.write(json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8"))
            child.stdin.close()
            for raw in child.stdout:
                line = raw.decode("utf8", errors="replace")
                if line.startswith(prefix):
                    event = json.loads(line[len(prefix):])
                    if event["phase"] in ("result", "failed"):
                        message = event
                    else:
                        update(**event)
            child.wait()
        finally:
            if child.poll() is None:
                child.kill()
            watcher.join(timeout=2)
    if child.returncode or message.get("phase") != "result":
        raise Problem(message.get("error") or fallback)
    return message
