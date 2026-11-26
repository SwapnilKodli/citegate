"""Fetch each site once and freeze its evidence snippets to data/evidence/<domain>.json.

All later experiments read these files, so every model sees identical evidence
and the study can be re-run without touching the sites again. A site is skipped
if robots.txt disallows the page, the fetch fails, or it yields too little text.

Run: python experiments/collect.py
"""
from __future__ import annotations

import datetime
import json
import sys
import urllib.parse
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from citegate import site_opener as so  # noqa: E402

so.MAX_SNIPPETS = 30
so.MAX_EVIDENCE_CHARS = 5000  # ~1.3k tokens, so a call fits the 8k tokens/minute free tier
MIN_CHARS = 1500
OUT = ROOT / "data" / "evidence"


def allowed(url: str) -> bool:
    p = urllib.parse.urlparse(url)
    rp = urllib.robotparser.RobotFileParser(f"{p.scheme}://{p.netloc}/robots.txt")
    try:
        rp.read()
    except Exception:
        return True  # no readable robots.txt
    return rp.can_fetch(so.UA, url)


_fetch = so.fetch


def polite_fetch(url: str):
    if not allowed(url):
        raise ValueError(f"robots.txt disallows {url}")
    return _fetch(url)


so.fetch = polite_fetch


def collect(domain: str) -> str:
    path = OUT / f"{domain}.json"
    if path.exists():
        return f"cached   {domain}"
    try:
        url = so.normalize_url(domain)
        evidence, visited = so.research(url)
    except Exception as e:  # noqa: BLE001
        return f"SKIP     {domain}: {str(e)[:90]}"
    chars = sum(len(s["text"]) for s in evidence)
    if chars < MIN_CHARS:
        return f"SKIP     {domain}: only {chars} chars of text"
    path.write_text(json.dumps({"domain": domain, "url": url, "pages_read": visited, "chars": chars,
                                "fetched": datetime.date.today().isoformat(), "evidence": evidence},
                               indent=1, ensure_ascii=False), encoding="utf-8")
    return f"ok       {domain}: {len(evidence)} snippets, {chars} chars, {len(visited)} pages"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    domains = [d.strip() for d in (ROOT / "experiments" / "sites.txt").read_text().splitlines()
               if d.strip() and not d.startswith("#")]
    with ThreadPoolExecutor(8) as ex:
        for line in ex.map(collect, domains):
            print(line, flush=True)
    print(len(list(OUT.glob("*.json"))), "sites with evidence")
