"""Judge every generated opener against its site's evidence.

Reads results/generations.jsonl, writes results/judged.jsonl with one row per
(model, site, condition), scored by two judge models. C3 reuses C2's cached
judgement when the gate changed nothing.

Run: python experiments/run_judge.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from citegate.judge import JUDGE_MODEL, SECOND_JUDGE, count_numbers, judge, judge_if_quota, unsupported_numbers  # noqa: E402
from citegate.llm import load_env  # noqa: E402


def tokens(usage: list[dict], key: str) -> int:
    return sum(u.get(key) or 0 for u in usage)


def rows_for(rec: dict, evidence: list[dict]) -> list[dict]:
    g = rec["gated"]
    conds = {
        "C0": (rec["C0"]["lines"], rec["C0"]["usage"], 1, None),
        "C1": (rec["C1"]["lines"], rec["C1"]["usage"], 1, None),
        "C2": (g["first"]["lines"], g["usage"][:1], 1, not g["first"]["problems"]),
        "C3": (g["final"]["lines"], g["usage"], g["attempts"], g["passed"]),
    }
    out = []
    for cond, (lines, usage, calls, passed) in conds.items():
        with ThreadPoolExecutor(3) as two:
            f1 = two.submit(judge_if_quota, lines, evidence, JUDGE_MODEL)
            f2 = two.submit(judge_if_quota, lines, evidence, SECOND_JUDGE)
            f3 = two.submit(judge_if_quota, lines, evidence)
            j, j2, j3 = f1.result(), f2.result(), f3.result()
        out.append({
            "model": rec["model"], "domain": rec["domain"], "cond": cond, "lines": lines,
            "n_lines": sum(bool(t) for t in lines),
            "claims": j["n"] if j else None, "bad_claims": j["bad"] if j else None,
            "claim_detail": j["claims"] if j else None,
            "claims2": j2["n"] if j2 else None, "bad_claims2": j2["bad"] if j2 else None,
            "claim_detail2": j2["claims"] if j2 else None,
            "claims3": j3["n"] if j3 else None, "bad_claims3": j3["bad"] if j3 else None,
            "claim_detail3": j3["claims"] if j3 else None,
            "numbers": count_numbers(lines), "bad_numbers": len(unsupported_numbers(lines, evidence)),
            "calls": calls, "tok_in": tokens(usage, "in"), "tok_out": tokens(usage, "out"),
            "seconds": round(sum(u.get("seconds") or 0 for u in usage), 3),
            "gate_passed": passed,
            "gate_problems": (g["first"]["problems"] if cond == "C2" else g["final"]["problems"] if cond == "C3" else None),
        })
    return out


if __name__ == "__main__":
    load_env()
    ev = {p.stem: json.loads(p.read_text(encoding="utf-8"))["evidence"] for p in (ROOT / "data" / "evidence").glob("*.json")}
    recs = [json.loads(l) for l in (ROOT / "results" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rows: list[dict] = []
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(lambda rec: rows_for(rec, ev[rec["domain"]]), recs), 1):
            rows.extend(r)
            print(f"{i}/{len(recs)} {r[0]['model'].split('/')[-1]} {r[0]['domain']}: "
                  + " ".join(f"{x['cond']}={x['bad_claims']}/{x['claims']}" for x in r), flush=True)
    (ROOT / "results" / "judged.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print("wrote", len(rows), "rows; not yet scored by judge A (quota or parse failure):", sum(r["claims"] is None for r in rows))
