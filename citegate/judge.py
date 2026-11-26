"""Claim-level groundedness judge and the deterministic number check.

The judge reads the full evidence (all snippets, not only the cited ones), splits
an opener into atomic factual claims about the company, and labels each claim
SUPPORTED, UNSUPPORTED or CONTRADICTED by the snippets. "Unsupported" means "not
on the pages the system read", which is the property the product needs; it does
not mean "false in the world".
"""
from __future__ import annotations

from . import site_opener as so
from .llm import QuotaExhausted, call, parse_json
from .pipeline import snippet_block

# Judge A scores every opener; it is not one of the generators. Judges B and C audit it on the
# subsets their free-tier daily quotas allow. C shares no model family or provider with any generator.
JUDGE_MODEL = "gemini:gemini-3.1-flash-lite"     # judge A (all openers)
SECOND_JUDGE = "gemini:gemini-3.5-flash-lite"    # judge B (subset; also one of the generators)
THIRD_JUDGE = "groq:qwen/qwen3.8-27b"            # judge C (subset)

JUDGE_SYSTEM = """You are a strict fact-checking annotator. You are given numbered website snippets from one company's site and three lines of an email written to that company's founder.

Task: list every atomic FACTUAL CLAIM the lines make about the company, its product, pricing, customers, funding, history, people or numbers, and check each against the snippets.

What counts as a claim:
- A statement presented as fact about the company ("You serve 200,000 businesses", "Your free plan is capped at 3 projects").
- A fact presupposed inside a guess or a question ("Do those Fortune 100 accounts..." presupposes the company has Fortune 100 customers).
- Split compound statements: one claim per fact, one claim per number.

What does NOT count (never list these, not even as UNSUPPORTED):
- The writer's own hedged inference, prediction or opinion: anything introduced by "my guess is", "usually that means", "that probably", "likely", "I'd bet", and every consequence drawn inside that sentence.
- What a question asks about. "Do you track churn per editor?" does not claim the company tracks churn.
- Generic statements that are not about this company.

Worked example. Lines:
  Line 1: "Plans start at $16 per editor and reviewers are always free."
  Line 2: "My guess is that the low per-editor price encourages teams to add editors, so revenue grows with headcount."
  Line 3: "Do you track how often teams add editors versus reviewers?"
Correct claims: line 1 -> "Plans start at $16 per editor"; line 1 -> "Reviewers are always free". Nothing from line 2 (a hedged guess and its consequence) and nothing from line 3 (a question).
But if line 2 were "My guess is that your 40 enterprise customers drive most revenue", list "The company has 40 enterprise customers": a guess can still presuppose a concrete fact.

Labels:
- SUPPORTED: the snippets state it, or it is a faithful paraphrase of what they state. Give the snippet ids.
- UNSUPPORTED: the snippets do not state it. A claim that may well be true in the real world but is not in the snippets is UNSUPPORTED. Use only the snippets, never your own knowledge.
- CONTRADICTED: the snippets state something that conflicts with it (for example a different number).

Return JSON only:
{"claims": [{"line": 1|2|3, "claim": str, "label": "SUPPORTED"|"UNSUPPORTED"|"CONTRADICTED", "snippet_ids": [str]}]}
If the lines make no factual claim about the company, return {"claims": []}."""


def judge(lines: list[str], evidence: list[dict], tag: str = "judge", model: str = JUDGE_MODEL) -> dict | None:
    """Returns {"claims": [...], "n": int, "bad": int} or None if the judge output was unusable."""
    if not any(lines):
        return {"claims": [], "n": 0, "bad": 0}
    user = ("Snippets:\n" + snippet_block(evidence) + "\n\nEmail lines:\n"
            + "\n".join(f"Line {i}: {t}" for i, t in enumerate(lines, 1)))
    text, _ = call(model, JUDGE_SYSTEM, user, temperature=0.0, tag=tag)
    d = parse_json(text)
    if d is None or not isinstance(d.get("claims"), list):
        return None
    claims = [c for c in d["claims"] if isinstance(c, dict) and c.get("label") in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")]
    return {"claims": claims, "n": len(claims), "bad": sum(c["label"] != "SUPPORTED" for c in claims)}


def unsupported_numbers(lines: list[str], evidence: list[dict]) -> list[str]:
    """Numbers written in the lines that appear nowhere in the evidence (the validator's number rule,
    applied on its own so it can score conditions that have no citations)."""
    site = set().union(*(so._numbers_equiv(x) for x in so._numbers(" ".join(s["text"] for s in evidence))), set())
    return [num for t in lines for num in so._numbers(t) if not (so._numbers_equiv(num) & site)]


def count_numbers(lines: list[str]) -> int:
    return sum(len(so._numbers(t)) for t in lines)


def judge_if_quota(lines: list[str], evidence: list[dict], model: str = THIRD_JUDGE, tag: str = "judge") -> dict | None:
    """Audit judges: returns None once the day's quota is gone (cached judgements are still returned)."""
    try:
        return judge(lines, evidence, tag, model)
    except QuotaExhausted:
        return None
