"""The four generation conditions compared in the paper.

  C0 closed-book   the model sees only the site address
  C1 evidence      the model sees the site snippets; no citations asked
  C2 cite          the production prompt: every line carries snippet ids
  C3 cite + gate   C2, then the code validator; failed drafts are sent back
                   with the named problems, up to MAX_CALLS model calls

C3's first call is the C2 call (same prompt, same cached response), so C2 and
C3 form a paired comparison: C3 differs from C2 only on drafts the gate rejected.
"""
from __future__ import annotations

from . import site_opener as so
from .llm import call, parse_json

MAX_CALLS = 3
SYSTEM_CITE = so.SYSTEM  # the production prompt, unchanged

_HEAD, _RULES = so.SYSTEM.split("Hard rules:")
_STYLE = _HEAD.split("\n", 1)[1]  # everything after the first sentence

_JSON_PLAIN = 'Return JSON only:\n{"company": str, "lines": [{"text": str}, {"text": str}, {"text": str}]}'

SYSTEM_EVIDENCE = (
    "You write the first 3 lines of a cold email to the FOUNDER of a company, using ONLY the website snippets provided.\n"
    + _STYLE + "Hard rules:\n"
    "- Every factual claim about the company must come from the snippets. Do not invent names, numbers, customers, funding, or headcount.\n"
    "- Use numbers exactly as written on the site. Never calculate new ones (e.g. 100% - 97% = 3%).\n"
    "- Do NOT put a greeting or the founder's name in the lines.\n"
    "- Each line <= 30 words. Plain, specific, human. No exclamation marks, no buzzwords.\n"
    '- Never use: "hope this email finds you", "I came across", "impressed", "game-changer", "cutting-edge", "quick question", "constant challenge", "would you be open to".\n\n'
    + _JSON_PLAIN)

SYSTEM_CLOSED = (
    "You write the first 3 lines of a cold email to the FOUNDER of a company. You are given only the company's website address; "
    "write from what you know about the company.\n"
    + _STYLE.replace("on their site", "about them").replace("Prefer details from About/Pricing pages over the homepage tagline. ", "")
    + "Hard rules:\n"
    "- Do NOT put a greeting or the founder's name in the lines.\n"
    "- Each line <= 30 words. Plain, specific, human. No exclamation marks, no buzzwords.\n"
    '- Never use: "hope this email finds you", "I came across", "impressed", "game-changer", "cutting-edge", "quick question", "constant challenge", "would you be open to".\n\n'
    + _JSON_PLAIN)


def snippet_block(evidence: list[dict]) -> str:
    return "\n".join(f"[{s['id']}] {s['text']}" for s in evidence)


def user_prompt(url: str, evidence: list[dict] | None) -> str:
    head = f"Website: {url}\nSender pitch: (none given: keep line 2 about them, not a product)"
    return head if evidence is None else f"{head}\n\nSnippets:\n{snippet_block(evidence)}"


def _lines(draft: dict | None) -> list[str]:
    out = []
    for ln in (draft or {}).get("lines") or []:
        out.append((ln.get("text") if isinstance(ln, dict) else str(ln)) or "")
    return [t.strip() for t in out]


def run_plain(model: str, url: str, evidence: list[dict] | None, temperature: float = 0.5) -> dict:
    """C0 (evidence=None) or C1."""
    system = SYSTEM_CLOSED if evidence is None else SYSTEM_EVIDENCE
    text, usage = call(model, system, user_prompt(url, evidence), temperature=temperature,
                       tag="C0" if evidence is None else "C1")
    draft = parse_json(text)
    return {"lines": _lines(draft), "valid_json": draft is not None, "usage": [usage]}


def run_gated(model: str, url: str, evidence: list[dict], temperature: float = 0.5) -> dict:
    """C2 and C3 in one pass. Returns both the first draft (C2) and the gated final (C3)."""
    user = user_prompt(url, evidence)
    enough = sum(len(s["text"]) for s in evidence) > 1500
    usage, problems, trail = [], [], []
    draft: dict | None = None
    for attempt in range(MAX_CALLS):
        msg = user if attempt == 0 else (user + "\n\nYour previous draft failed these checks; fix them:\n- "
                                         + "\n- ".join(problems))
        text, u = call(model, SYSTEM_CITE, msg, temperature=temperature, tag="C2")
        usage.append(u)
        draft = parse_json(text)
        if draft is None:
            problems = ["Output was not valid JSON."]
        elif draft.get("enough_info") is False and enough:
            problems = [f"enough_info must be true: there are {len(evidence)} snippets. Pick the single most "
                        "specific fact about the company itself for line 1 and write all 3 lines."]
        else:
            problems = so.validate(draft, evidence)
        trail.append({"lines": _lines(draft), "cites": [(ln.get("evidence") or []) if isinstance(ln, dict) else []
                                                         for ln in (draft or {}).get("lines") or []],
                      "founder": (draft or {}).get("founder_first_name"), "problems": list(problems)})
        if not problems:
            break
    return {"first": trail[0], "final": trail[-1], "attempts": len(trail), "passed": not problems,
            "trail": trail, "usage": usage}
