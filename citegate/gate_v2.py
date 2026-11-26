"""Gate v2: the production validator with the three defects this study found repaired.

The experiments ran the production gate unchanged. Reading its rejections showed
three ways it misfired:

  1. A number glued to its unit ("5GB", "~3.5KB") was not read as that number, so a
     draft quoting it faithfully ("5 GB") was rejected.
  2. A founder name with diacritics ("Pēteris") was compared against text that had
     been stripped to ASCII, so it was never found.
  3. A snippet id written into the prose ("... in 2009 (S21).") was caught only by
     accident, as the unknown number 21.

v2 normalises text before the unchanged rules run (1, 2) and adds an explicit rule
for (3). It is used only to replay stored first drafts; no result in the main
tables depends on it.
"""
from __future__ import annotations

import copy
import re
import unicodedata

from . import site_opener as so

_MARKER = re.compile(r"\(?\bS\d{1,2}\b\)?")


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[   ]", " ", text)
    return re.sub(r"(\d)([A-Za-z])", r"\1 \2", text)  # "5GB" -> "5 GB"; "40k" still parses as 40k


def validate_v2(draft: dict, evidence: list[dict]) -> list[str]:
    d = copy.deepcopy(draft)
    problems = []
    for n, ln in enumerate(d.get("lines") or [], 1):
        if isinstance(ln, dict):
            text = ln.get("text") or ""
            if _MARKER.search(text):
                problems.append(f"Line {n} writes a snippet id in the text; put ids only in the evidence field.")
            ln["text"] = _fold(_MARKER.sub("", text))
    if d.get("founder_first_name"):
        d["founder_first_name"] = _fold(d["founder_first_name"])
    ev = [{**s, "text": _fold(s["text"])} for s in evidence]
    return problems + so.validate(d, ev)
