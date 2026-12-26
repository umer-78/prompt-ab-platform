"""The live page runs a JavaScript port of the experiment (docs/experiment-core.js). These tests feed the
same prompts and the same scores to both and expect the same versions, drops and winners."""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from promptab.experiment import Experiment, Prompt, evidence

PORT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "experiment-core.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")


def port(script, payload):
    code = f"import * as port from {json.dumps(PORT.as_uri())};\nimport fs from 'node:fs';\nconst input = JSON.parse(fs.readFileSync(0, 'utf8'));\nconsole.log(JSON.stringify((() => {{ {script} }})()));"
    out = subprocess.run([NODE, "--input-type=module", "-e", code], input=json.dumps(payload), capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout)


def test_versions_and_rendering_match():
    texts = ["", "Review: $text\nSentiment:", "Input: ${text}\nOutput:", "It costs $$5: $text", "é ü 中文 🙂 $text"]
    js = port("return input.map((t) => [port.version(t), port.render(t, { text: 'Great film' })]);", texts)
    assert js == [[Prompt("p", t).version, Prompt("p", t).render(text="Great film")] for t in texts]
    assert port("try { port.render('$text $other', { text: 'x' }); return 'sent'; } catch (e) { return e.message; }", None) == "nothing was given for $other"


def test_the_evidence_matches():
    rng = np.random.default_rng(5)
    n = rng.integers(5, 9000, size=(300, 2))
    s = rng.binomial(n, rng.uniform(0.02, 0.98, size=(300, 2)))
    counts = np.stack([n, s, s], -1).astype(int).tolist()
    js = port("return input.map(([a, b]) => { const e = port.evidence(a, b, 0.01); return [e.llr, e.d]; });", counts)
    for c, (llr, d) in zip(counts, js, strict=True):
        want, diff = evidence(np.array(c), tolerance=0.01)
        assert (-np.inf if llr is None else llr) == pytest.approx(want[0, 1], rel=1e-6, abs=2e-6)
        assert d == pytest.approx(diff[0, 1], abs=1e-12)


@pytest.mark.parametrize("means", [[0.12, 0.12, 0.11, 0.76, 0.0], [0.7, 0.72, 0.69, 0.75], [0.5, 0.5, 0.5], [0.9, 0.6]])
def test_the_same_scores_drop_the_same_prompts_at_the_same_moment(means):
    rng = np.random.default_rng(11)
    names, batches = [f"v{i}" for i in range(len(means))], []
    ex = Experiment("x", names, max_requests=6000)
    while ex.state == "running":
        arms = ex.draw(ex.check_every)
        scores = (rng.random(len(arms)) < np.array(means)[arms]).astype(float)
        batches.append([arms.tolist(), scores.tolist()])
        ex.record_many(arms, scores)
    js = port("const x = new port.Experiment(input.names, { max_requests: 6000 }); for (const [a, s] of input.batches) x.record(a, s); return { state: x.state, winner: x.winner, seen: x.seen, log: x.log, alive: x.alive };", {"names": names, "batches": batches})
    assert js == {"state": ex.state, "winner": ex.winner, "seen": ex.seen, "log": ex.log, "alive": ex.alive.tolist()}


def test_thompson_sampling_shares_traffic_the_same_way():
    ex = Experiment("x", ["a", "b", "c"], allocation="thompson")
    ex.counts = np.array([[40, 20, 20], [60, 36, 36], [30, 9, 9]], float)
    want = np.bincount(ex.draw(40_000), minlength=3) / 40_000
    got = port("const x = new port.Experiment(['a', 'b', 'c'], { allocation: 'thompson', seed: 4 }); x.counts = input; const n = [0, 0, 0]; for (const a of x.draw(40000)) n[a]++; return n.map((v) => v / 40000);", ex.counts.tolist())
    assert np.abs(np.array(got) - want).max() < 0.015
