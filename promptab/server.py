"""HTTP API over a set of experiments, standard library only.

GET  /experiments/<name>/assign    {"variant", "version", "template"} for one request
POST /experiments/<name>/score     {"variant", "score"}: how that request went, 0 to 1
GET  /experiments/<name>           variants, scores, drops, winner

With a state file, every experiment is saved after each check (every 50 scores), so a restart
carries on where it stopped. An experiment whose prompts were edited starts again: its old
scores belong to other text.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from .experiment import Experiment, Prompt


def load(config):
    """{name: (Experiment, {variant: Prompt})} from a YAML file (see examples/experiments.yaml)."""
    out = {}
    for name, cfg in yaml.safe_load(Path(config).read_text())["experiments"].items():
        prompts = {v: Prompt(v, t) for v, t in cfg.pop("variants").items()}
        out[name] = (Experiment(name, list(prompts), **cfg), prompts)
    return out


def versions(prompts):
    return {name: p.version for name, p in prompts.items()}


def save(experiments, path):
    state = {name: {"versions": versions(prompts), "experiment": ex.snapshot()} for name, (ex, prompts) in experiments.items()}
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(path)                                # all or nothing, so a crash can't leave half a file


def resume(experiments, path):
    """Puts back the saved experiments; returns the names of those that carry on."""
    saved = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    same = [name for name, (_, prompts) in experiments.items() if name in saved and saved[name]["versions"] == versions(prompts)]
    for name in same:
        experiments[name][0].restore(saved[name]["experiment"])
    return same


def make_server(experiments, host="127.0.0.1", port=8000, state_path=None):
    lock = threading.Lock()
    if state_path:
        resume(experiments, state_path)

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def route(self, method):
            parts = self.path.split("?")[0].strip("/").split("/")
            if len(parts) not in (2, 3) or parts[0] != "experiments" or parts[1] not in experiments:
                return self.send(404, {"error": "no such experiment"})
            (ex, prompts), action = experiments[parts[1]], parts[2] if len(parts) == 3 else ""
            try:
                with lock:
                    if (method, action) == ("GET", ""):
                        return self.send(200, ex.status())
                    if (method, action) == ("GET", "assign"):
                        p = prompts[ex.assign()]
                        return self.send(200, {"variant": p.name, "version": p.version, "template": p.template})
                    if (method, action) == ("POST", "score"):
                        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                        was = ex.state
                        ex.record(body["variant"], float(body["score"]))
                        if state_path and (ex.seen % ex.check_every == 0 or ex.state != was):
                            save(experiments, state_path)
                        return self.send(200, ex.status())
            except (KeyError, ValueError, TypeError) as e:
                return self.send(400, {"error": f"{type(e).__name__}: {e}"})
            self.send(404, {"error": "not found"})

        def do_GET(self):
            self.route("GET")

        def do_POST(self):
            self.route("POST")

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)
