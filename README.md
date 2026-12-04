# CiteGate

A code-side citation gate for grounded LLM generation from web evidence, and a
measurement of how much it helps.

LLM evaluation coursework by Swapnil Kashinath Kodliwadmath, Dayananda Sagar University (2026–27).

## Results at a glance

The checked-in aggregate results cover 600 outputs across 50 sites, three generators and four conditions.

| Condition | Flagged outputs | Outputs with unsupported numbers |
|---|---:|---:|
| C0: closed-book | 94.7% | 63.3% |
| C1: evidence | 2.0% | 2.7% |
| C2: evidence + citations | 2.7% | 5.3% |
| C3: evidence + citations + gate | 2.7% | 1.3% |

Evidence provided the largest observed groundedness improvement. The gate reduced unsupported-number outputs compared with C2, but did not improve the overall flagged-output rate. These findings are specific to this experiment. See [aggregate results](results/summary.json) and [paper sources](paper/).

## The question

[site-opener](https://github.com/SwapnilKodli/site-opener) reads a company's
website and writes three lines to its founder. The model must cite a website
snippet for every claim, and code checks the draft before anyone sees it. This
project asks what each of those layers buys:

| Condition | What the model gets | Who checks |
|---|---|---|
| C0 closed-book | only the site address | nobody |
| C1 evidence | the site snippets | nobody |
| C2 + citations | snippets, must cite snippet ids per line | nobody |
| C3 + code gate | C2, then the validator; failed drafts go back with named errors (max 3 calls) | code |

C3's first call is the C2 call, so C2 vs C3 is a paired comparison.

## What is measured

* **Groundedness.** Two LLM judges (plus a third, out-of-family judge on a subset)
  split each opener into atomic factual claims and label each one supported / unsupported / contradicted
  by the snippets. "Unsupported" means "not on the pages the system read", not
  "false in the world".
* **Unsupported numbers.** A deterministic check: every number in the text must
  appear in the evidence.
* **Cost.** Model calls, tokens and seconds per opener.
* **Error injection.** Known-false first lines are planted in openers that passed
  everything, to see which errors the code gate catches and which only a judge catches.

## Layout

```
citegate/site_opener.py   fetcher, parser, prompt, validator (vendored from site-opener, unchanged)
citegate/pipeline.py      the four conditions
citegate/judge.py         claim-level judge and the number check
citegate/llm.py           Groq + Gemini client: disk cache, pacing, retries
experiments/sites.txt     candidate sites
experiments/collect.py    fetch sites once, freeze evidence to data/evidence/
experiments/run_generate.py, run_judge.py, run_perturb.py
experiments/analyze.py    results -> results/summary.json and paper/tables/*.tex
experiments/build_figures.py
paper/                    IEEE-format paper (LaTeX)
report/                   front pages filled from the college template
tests/                    offline tests for the gate and helpers
```

## Run

Python 3.10+; the pipeline uses the standard library only.

```bash
cp .env.example .env                     # GROQ_API_KEY and GEMINI_API_KEY (both have free tiers)
python -m unittest discover tests
python experiments/collect.py            # skipped if data/evidence/ is already there
python experiments/run_generate.py
python experiments/run_judge.py
python experiments/run_perturb.py
python experiments/analyze.py
uv run --with matplotlib python experiments/build_figures.py
```

Every model call is cached in `results/llm_cache/`, so a run that hits a rate
limit can be restarted and only the missing calls are made.

## Publication boundaries

The private archive includes captured website evidence, caches, logs and academic materials. Before publishing, curate permitted fixtures, remove unnecessary personal identifiers and check redistribution and academic publication rights. Review the entire Git history, including other branches and tags.

## Honest limits

* 50 sites, three generator models, one sample per cell. Differences between
  models are indicative; confidence intervals resample sites.
* The judges are LLMs, and there is no human-annotated subset. The two judges that
  score everything are both Gemini "lite" models (one is also a generator), because
  those are the models whose free tier allows a run this size. The out-of-family
  judge (Qwen) is capped at 200k tokens a day, so it covers a subset; re-running
  `run_judge.py` on later days extends it, since finished calls are cached.
* `robots.txt` is honoured, which removes many sites from the candidate list.
  The remaining sites are mostly English-language software companies.
* Measured latency includes free-tier queueing and is not a property of the models.
