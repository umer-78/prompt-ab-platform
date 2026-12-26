"""The bench, the commands, restarts and the data loader on made-up answers, with nothing downloaded."""
import io
import json
import threading
import urllib.parse
import urllib.request

import numpy as np
import pytest

from promptab import __main__ as cli
from promptab import data, demo, replay
from promptab.experiment import Experiment, Prompt
from promptab.server import load, make_server, resume, save

EXAMPLE = demo.ROOT / "examples" / "experiments.yaml"


@pytest.fixture()
def recorded(monkeypatch, tmp_path):
    """One made-up model on three tasks. Its default prompt is right 60% of the time, `input_output` 90%."""
    rng = np.random.default_rng(3)
    prompt = {k: k for k in data.SPEC_KEYS}
    table = {f"toy/{task}": {"task": task, "model": "toy", "prompts": {"default": prompt, "input_output": prompt},
                             "scores": {v: {f"q{i}": float(rng.random() < p) for i in range(400)} for v, p in (("default", 0.6), ("input_output", 0.9))}}
             for task in data.TASKS}
    monkeypatch.setattr(data, "load", lambda: table)
    monkeypatch.setattr(replay, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(replay, "HORIZON", 4000)
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    return tmp_path


def test_the_bench_finds_the_better_prompt_and_the_page_gets_its_scores(recorded, capsys):
    assert cli.main(["bench", "--runs", "3"]) == 0
    assert "| uniform | 100.0% | 100.0% |" in capsys.readouterr().out
    summary = json.loads((replay.RESULTS / "summary.json").read_text())
    by = {row["strategy"]: row for row in summary["strategies"]}
    assert by["thompson"]["shortfall_per_1000"] < by["keep the default"]["shortfall_per_1000"] / 5 and by["keep the default"]["within_1_point"] == 0
    assert [a["runs"] for a in summary["identical"]] == [9, 9] and all(0.2 < g < 0.4 for s in summary["spread"].values() for g in s["gains"])
    assert cli.main(["demo"]) == 0
    page = json.loads((recorded / "docs" / "data.json").read_text())
    assert len(page["experiments"]) == 3 and all(sum(n for _, n in v["hist"]) == 400 for e in page["experiments"] for v in e["variants"])


def test_one_experiment_with_its_log(recorded, capsys):
    assert cli.main(["replay", f"toy/{next(iter(data.TASKS))}"]) == 0
    out = capsys.readouterr().out
    assert "dropped default" in out and "Chose input_output (0.0 points below the best)" in out


def play(ex, n, seed=1):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        v = ex.assign()
        ex.record(v, float(rng.random() < {"default": 0.5, "expert": 0.5, "input_output": 0.9}[v]))


def test_a_restart_carries_on_and_an_edited_prompt_starts_again(tmp_path):
    path = tmp_path / "state.json"
    first = load(EXAMPLE)
    ex = first["review-sentiment"][0]
    play(ex, 200)
    save(first, path)
    again = load(EXAMPLE)
    assert resume(again, path) == ["review-sentiment"]
    copy = again["review-sentiment"][0]
    assert copy.status() == ex.status() and copy.seen == 200
    ex.queue = []                                      # a restart also redraws the unused half of a batch
    assert [ex.assign() for _ in range(50)] == [copy.assign() for _ in range(50)]

    edited = load(EXAMPLE)
    prompts = edited["review-sentiment"][1]
    prompts["expert"] = Prompt("expert", prompts["expert"].template + " Think first.")
    assert resume(edited, path) == [] and edited["review-sentiment"][0].seen == 0
    assert resume(load(EXAMPLE), tmp_path / "none.json") == []


def test_the_server_saves_after_every_check_and_when_it_is_over(tmp_path, monkeypatch):
    path, opener = tmp_path / "state.json", urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def serve():
        server = make_server(load(EXAMPLE), port=0, state_path=str(path))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_address[1]}/experiments/review-sentiment"

    server, base = serve()
    score = lambda v, s: json.loads(opener.open(urllib.request.Request(base + "/score", json.dumps({"variant": v, "score": s}).encode())).read())
    for _ in range(49):
        score("default", 1)
    assert not path.exists()
    score("default", 1)
    assert path.exists()
    server.shutdown()
    server, base = serve()
    assert json.loads(opener.open(base).read())["scored"] == 50
    server.shutdown()


def test_the_serve_command_uses_the_state_file(monkeypatch, tmp_path, capsys):
    made = []

    class Server:
        server_address = ("127.0.0.1", 1234)

        def serve_forever(self):
            made.append("served")

    monkeypatch.setattr(cli, "make_server", lambda experiments, *a: made.append(a) or Server())
    assert cli.main(["serve", str(EXAMPLE), "--state", "s.json"]) == 0
    assert made == [("127.0.0.1", 8000, "s.json"), "served"] and "http://127.0.0.1:1234" in capsys.readouterr().out


def test_an_experiment_nobody_wins_ends_with_the_best_so_far():
    ex = Experiment("tie", ["a", "b"], max_requests=200)
    ex.record_many(np.array([0, 1] * 100), np.array([1.0, 1.0] * 99 + [1.0, 0.0]))
    assert (ex.state, ex.winner) == ("ended", "a")
    ex.record("b", 1)
    assert ex.seen == 200 and ex.status()["winner"] == "a"


def test_the_loader_reads_helm_files_and_skips_a_repeated_prompt(monkeypatch, tmp_path):
    monkeypatch.setenv("PROMPTAB_DATA", str(tmp_path))
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    model, variants = next(iter(data.MODELS)), list(data.VARIANTS)
    names = [f"imdb:model={model}{',' + v if v else ''},groups=ablation_prompts" for v in variants[:3]] + [f"imdb:model=other_model,{variants[1]},groups=ablation_prompts", "imdb:model=x"]
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        if len(asked) == 1:
            raise OSError("reset")                     # the first try fails, the second works
        if url.startswith(data.LISTING):
            page = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("pageToken")
            body = {"prefixes": [f"x/{n}/" for n in (names[2:] if page else names[:2])], **({} if page else {"nextPageToken": "2"})}
        elif url.endswith("run_spec.json"):
            which = next(i for i, n in reversed(list(enumerate(names[:3]))) if urllib.parse.quote(n, safe="") in url)
            body = {"adapter_spec": {"input_prefix": "Passage: " if which == 0 else "Input: "}}       # the third repeats the second
        else:
            body = [{"instance_id": "q1", "stats": {"quasi_exact_match": 1.0}}, {"instance_id": "q1", "train_trial_index": 1, "stats": {"quasi_exact_match": 0.0}}]
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    table = data.load()
    (name, e), = table.items()
    assert name.endswith("/imdb") and len(e["prompts"]) == 2 == len(e["scores"]) and e["scores"][data.VARIANTS[variants[0]]] == {"q1": 1.0}
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda url, timeout: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(OSError, match="down"):
        data.get_json("https://x.test", tmp_path / "new.json")
