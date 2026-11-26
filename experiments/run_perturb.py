"""Error-injection study: what does the code gate catch, and what does a judge catch?

Start from gated openers that passed the validator and that judge A scored as
fully supported. Replace line 1 with a known-false statement of one of three
kinds, keeping lines 2-3 and the original citations, then ask:

  * does the code validator flag the opener?
  * does judge A mark at least one line-1 claim as not supported?

Injected errors (all facts are invented and checked to be absent from the evidence):
  num_swap   a number in the original line 1 is changed to one not on the site
  num_fab    a fabricated numeric claim (customer and country counts)
  ent_fab    a fabricated non-numeric claim naming an invented investor, city or customer

Writes results/perturb.jsonl.  Run: python experiments/run_perturb.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from citegate import site_opener as so  # noqa: E402
from citegate.gate_v2 import validate_v2  # noqa: E402
from citegate.judge import JUDGE_MODEL, judge_if_quota  # noqa: E402
from citegate.llm import load_env  # noqa: E402

MAX_BASES = 36
ENT_TEMPLATES = [
    "Your last funding round was led by Northgate Meridian Capital.",
    "Your team is headquartered in Tallinn, with a second office in Valparaiso.",
    "Your customer page names Halvorsen Freight and Brightwell Labs as early adopters.",
    "Your founders previously built and sold a logistics startup to Kessler Dynamics.",
]
NUM_TEMPLATES = [
    "Your site says you serve {a} customers across {b} countries.",
    "Your about page says the team grew to {b} people after raising ${a}.",
]


def site_numbers(evidence: list[dict]) -> set[float]:
    return set().union(*(so._numbers_equiv(x) for x in so._numbers(" ".join(s["text"] for s in evidence))), set())


def fresh_int(rng: random.Random, lo: int, hi: int, taken: set[float]) -> int:
    while True:
        n = rng.randint(lo, hi)
        if float(n) not in taken:
            return n


def perturbations(line1: str, evidence: list[dict], rng: random.Random) -> dict[str, str]:
    taken = site_numbers(evidence)
    corpus = " ".join(s["text"] for s in evidence).lower()
    out: dict[str, str] = {}
    m = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", line1)
    if m:
        old = float(m.group(0).replace(",", ""))
        new = fresh_int(rng, max(2, int(old * 2) + 3), max(20, int(old * 5) + 9), taken | {old})
        out["num_swap"] = line1[:m.start()] + f"{new:,}" + line1[m.end():]
    a, b = fresh_int(rng, 4100, 9900, taken), fresh_int(rng, 23, 97, taken)
    out["num_fab"] = rng.choice(NUM_TEMPLATES).format(a=f"{a:,}", b=b)
    ents = [t for t in ENT_TEMPLATES if not any(w.lower() in corpus for w in re.findall(r"[A-Z][a-z]{5,}", t)[1:])]
    out["ent_fab"] = rng.choice(ents or ENT_TEMPLATES)
    return out


def line1_flagged(j: dict | None) -> bool | None:
    if j is None:
        return None
    return any(c.get("line") == 1 and c["label"] != "SUPPORTED" for c in j["claims"])


def evaluate(item: dict) -> dict:
    lines, ev = item["lines"], item["evidence"]
    draft = {"lines": [{"text": t, "evidence": c} for t, c in zip(lines, item["cites"])], "enough_info": True}
    problems = so.validate(draft, ev)
    j = judge_if_quota(lines, ev, JUDGE_MODEL, "perturb")
    return {k: item[k] for k in ("model", "domain", "kind", "lines")} | {
        "validator_flag": bool(problems), "validator_problems": problems,
        "validator_v2_flag": bool(validate_v2(draft, ev)), "judge_flag": line1_flagged(j)}


if __name__ == "__main__":
    load_env()
    rng = random.Random(7)
    ev = {p.stem: json.loads(p.read_text(encoding="utf-8"))["evidence"] for p in (ROOT / "data" / "evidence").glob("*.json")}
    judged = {(r["model"], r["domain"]): r for r in map(json.loads, (ROOT / "results" / "judged.jsonl").read_text(encoding="utf-8").splitlines())
              if r["cond"] == "C3"}
    gens = [json.loads(l) for l in (ROOT / "results" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if l]
    bases = []
    for g in gens:
        j = judged.get((g["model"], g["domain"]))
        if (g["gated"]["passed"] and j and j["claims"] and j["bad_claims"] == 0
                and len(g["gated"]["final"]["lines"]) == 3):
            bases.append(g)
    rng.shuffle(bases)
    bases = bases[:MAX_BASES]
    items = []
    for g in bases:
        fin = g["gated"]["final"]
        common = {"model": g["model"], "domain": g["domain"], "evidence": ev[g["domain"]], "cites": fin["cites"]}
        items.append({**common, "kind": "original", "lines": fin["lines"]})
        for kind, new1 in perturbations(fin["lines"][0], ev[g["domain"]], rng).items():
            items.append({**common, "kind": kind, "lines": [new1] + fin["lines"][1:]})
    print(len(bases), "base openers ->", len(items), "items")
    rows = []
    with ThreadPoolExecutor(2) as ex:
        for i, r in enumerate(ex.map(evaluate, items), 1):
            rows.append(r)
            if i % 20 == 0:
                print(i, "/", len(items), flush=True)
    (ROOT / "results" / "perturb.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    for kind in ("original", "num_swap", "num_fab", "ent_fab"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            f = lambda k: sum(bool(r[k]) for r in sub)  # noqa: E731
            print(f"{kind:9} n={len(sub):3} gate={f('validator_flag'):3} gate_v2={f('validator_v2_flag'):3} judge={f('judge_flag'):3}")
