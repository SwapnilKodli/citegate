"""Generate openers for every (model, site) under all four conditions.

Writes results/generations.jsonl, one record per (model, site). Model calls are
cached on disk, so re-running only issues the calls that are still missing.

Run: python experiments/run_generate.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from citegate import pipeline  # noqa: E402
from citegate.llm import QuotaExhausted, load_env  # noqa: E402

GENERATORS = ["groq:openai/gpt-oss-20b", "groq:openai/gpt-oss-120b", "gemini:gemini-3.5-flash-lite"]
TEMPERATURE = 0.5  # the production setting


def load_sites(limit: int | None = None) -> list[dict]:
    sites = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "data" / "evidence").glob("*.json"))]
    return sites[:limit] if limit else sites


def work(model: str, sites: list[dict], out: list, lock: threading.Lock) -> None:
    for i, site in enumerate(sites, 1):
        try:
            rec = {"model": model, "domain": site["domain"],
                   "C0": pipeline.run_plain(model, site["url"], None, TEMPERATURE),
                   "C1": pipeline.run_plain(model, site["url"], site["evidence"], TEMPERATURE),
                   "gated": pipeline.run_gated(model, site["url"], site["evidence"], TEMPERATURE)}
        except QuotaExhausted as e:
            print(f"[{model}] daily quota exhausted after {i - 1} sites: {e}", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[{model}] {site['domain']} failed: {e}", flush=True)
            continue
        with lock:
            out.append(rec)
        g = rec["gated"]
        print(f"[{model.split('/')[-1]:>22}] {i:>2}/{len(sites)} {site['domain']:<22} attempts={g['attempts']} "
              f"passed={g['passed']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    load_env()
    sites = load_sites(args.limit)
    out, lock = [], threading.Lock()
    threads = [threading.Thread(target=work, args=(m, sites, out, lock)) for m in GENERATORS]
    [t.start() for t in threads]
    [t.join() for t in threads]
    out.sort(key=lambda r: (GENERATORS.index(r["model"]), r["domain"]))
    path = ROOT / "results" / ("generations.jsonl" if not args.limit else f"generations_limit{args.limit}.jsonl")
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} records to {path}")
