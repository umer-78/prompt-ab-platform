# prompt-ab-platform

[![CI](https://github.com/umer-78/prompt-ab-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/umer-78/prompt-ab-platform/actions/workflows/ci.yml)

[![Prompt A/B Platform: the live demo](.github/preview.jpg)](https://umer-78.github.io/prompt-ab-platform/)

**Live demo:** https://umer-78.github.io/prompt-ab-platform/. Race five wordings of the same request on live traffic, or try to beat the algorithm.

The words around a question can matter more than the model. Swapping `Passage: … Answer:` for `Input: … Output:` took one model from 12% right to 76% on the same questions. Nobody can guess that in advance, so this tests prompts on real requests and stops using the bad ones while the test is still running.

- **It shares out the requests** between your prompts, either evenly or by "Thompson sampling", which sends more people to the prompt that is doing better so far.
- **It drops a losing prompt** as soon as the evidence is strong enough. You may check at any moment without raising the chance of a false alarm (an "always-valid" test).
- **It remembers.** Each prompt is named by a hash of its text, and a restart carries on where it stopped.
- **Your app talks to it over HTTP:** ask which prompt to use, then report how the answer went.

It was measured on real recorded answers from [HELM Classic](https://crfm.stanford.edu/helm/classic/), Stanford's public benchmark, which asked ten open models the same questions in up to six wordings.

## The live page

[The page](https://umer-78.github.io/prompt-ab-platform/) replays any of the 30 experiments in your browser. Watch traffic move to the better prompts and the bad ones get dropped, switch between an even split and Thompson sampling, or play a round against the algorithm: five hidden prompts, 600 requests, find the best one.

| The race | On a phone |
|---|---|
| ![Share of traffic per prompt over time, with each prompt's words and score](docs/screens/race.jpg) | <img src="docs/screens/phone.jpg" width="250" alt="Requests falling into five prompts, on a phone"> |

[`docs/experiment-core.js`](docs/experiment-core.js) is a port of `promptab/experiment.py`. [`tests/test_browser_experiment.py`](tests/test_browser_experiment.py) checks it against the Python: the same prompt versions, the same evidence, the same drops at the same request when fed the same scores, and Thompson sampling that sends the same shares to each prompt.

The page is plain HTML and ES modules with no build step. Animation is [Motion](https://motion.dev) and the scene is [three.js](https://threejs.org), both served from [`docs/vendor`](docs/vendor).

## Results

The five wordings, as the page and the commands name them:

| In the commands | On the page | What the model sees around the question |
|---|---|---|
| `default` | Passage / Answer | `Passage: …` then `Answer:` (`Sentiment:` for film reviews, no `Passage:` for open questions) |
| `expert` | Expert intro | the same, after "I am an expert AI assistant who is here to help you with the following." |
| `i_o` | I / O | `I: …` then `O:` |
| `input_output` | Input / Output | `Input: …` then `Output:` |
| `html` | Tags | `<input>…</input>` then `<output>` |

`python -m promptab bench`: 30 experiments (10 models × 3 tasks), each replayed 20 times over 20,000 requests. Once an experiment ends, the prompt it chose serves the rest of the requests.

**How much the prompt matters.** The table compares the best format with HELM's default format, for the same model on the same questions.

| Task | Experiments | Best beats default by 2+ points | Median gain | Largest gain |
|---|---|---|---|---|
| imdb (sentiment) | 10 | 2 | 0.1 | 15.9 |
| civil_comments (toxicity) | 10 | 6 | 2.5 | 63.8 |
| natural_qa (F1) | 10 | 2 | 0.1 | 2.6 |

- The largest gain is GPT-J 6B on civil_comments. It goes from 12.4% with HELM's `Passage:` and `Answer:` labels to 76.2% with `Input:` and `Output:`.
- The `<input>/<output>` tag format scores near zero for most models because answers come back as `Positive</output>`, which the exact-match scorer rejects. A format change that breaks answer parsing is exactly what an experiment should catch quickly.

**Running the experiment.** "Shortfall" is the score lost compared with serving the best prompt all along, per 1,000 requests. For a 0/1 score, that is wrong answers.

| Strategy | Chose a prompt within 1 point of the best | Decided before the horizon | Median requests to decide | Shortfall per 1,000 requests |
|---|---|---|---|---|
| keep the default (no experiment) | 56.7% | — | — | 51.6 |
| uniform A/B/n | 99.0% | 30.3% | 1,800 | 12.0 |
| Thompson sampling | 99.8% | 0.0% | — | 3.5 |

- Thompson sampling loses about a third as much as a uniform split because it moves traffic to the better prompts early.
- The cost is that it never gathers enough data on the weaker prompts to drop them, so it doesn't finish with a single proven winner.
- Uniform allocation does finish. It isolated a winner in 30% of runs; in most of the rest, the top formats were tied within what 20,000 requests can separate.
- Use uniform allocation when you need the answer, and Thompson when the traffic matters more than the answer.

**Identical variants (A/A).** Every variant was replaced by the default's recorded answers, with tolerance 0, so any drop is a false alarm.

| Allocation | Runs with a false drop | 95% interval |
|---|---|---|
| uniform | 8/600 (1.3%) | 0.7%–2.6% |
| Thompson | 1/600 (0.2%) | 0.0%–0.9% |

Both stay under the 5% bound. Full tables are in `results/bench.md` and `results/summary.json`.

**Limits.**

- One server runs an experiment. With `--state` it saves after every check (50 scores), so a crash loses at most 49 scores. Two servers would count separately. An experiment whose prompts you edit starts again, because its old scores belong to other text.
- These are 2022-era models, and the formats are small wording changes.
- The questions are benchmark items drawn uniformly, and each score is known exactly. Live feedback is noisier and arrives later, which slows every strategy.

## How it works

- **Prompts.** A variant is a `$placeholder` template. Its version is the first 10 hex digits of its SHA-256, so results name exactly the text that ran.
- **Allocation.** Each request gets one of the variants still in the running.
  - `uniform` gives equal shares.
  - `thompson` draws from each variant's Beta posterior and serves the highest draw.
  - Assignments are drawn in batches of `check_every` (50) from the state at the last check.
- **Dropping.** A variant is dropped once the test finds it worse than another variant by more than `tolerance` (1 point).
  - The test is a one-sided mixture likelihood ratio (Johari et al., *Peeking at A/B Tests*, 2017), checked every 50 scores for as long as the experiment runs.
  - Bonferroni across the ordered pairs keeps the chance of ever dropping a variant on a difference that isn't there under α = 5%.
- **Ending.** The experiment is decided when one variant is left. At `max_requests` it ends with the best of the survivors. Either way, that prompt serves from then on.

## Use

```bash
pip install -e '.[dev]'
pytest -q --cov=promptab   # 20 tests: the statistics, restarts, the server, the bench and the page's port
python -m promptab serve examples/experiments.yaml --state state.json
```

```bash
curl localhost:8000/experiments/review-sentiment/assign
# {"variant": "expert", "version": "134905eb0a", "template": "I am an expert AI assistant ... Passage: $text\nSentiment:"}
curl -X POST localhost:8000/experiments/review-sentiment/score -d '{"variant": "expert", "score": 1}'
curl localhost:8000/experiments/review-sentiment      # scores per variant, drops, winner
```

Replay one experiment from the recorded answers:

```bash
python -m promptab replay gpt-j-6b/civil_comments
#   request    250: dropped html: -64.2 points vs input_output
#   request    300: dropped default: -59.5 points vs input_output
#   request    350: dropped expert: -53.9 points vs input_output
#   request    350: dropped i_o: -54.5 points vs input_output
#   request    350: decided: input_output
```

Rebuild the live demo's data (each prompt's score distribution per experiment) with `python -m promptab demo`. The page has its own test in a real browser: `npm install --no-save puppeteer-core@24 axe-core@4 && node tests/page.mjs`.

HELM's public results are downloaded on first use into `~/.cache/promptab` (about 10 MB); nothing is committed.

## Layout

- `promptab/experiment.py`: prompts, allocation, the always-valid test and dropping.
- `promptab/server.py`: the HTTP API, the YAML config and the state file (standard library only).
- `promptab/replay.py`: replays against HELM's recorded answers, and the bench.
- `promptab/data.py`: the recorded answers for each wording.

## Licence

MIT licence (see [LICENSE](LICENSE)). The recorded answers (HELM Classic's prompt experiments) keeps its own licence and is downloaded when you run it.
