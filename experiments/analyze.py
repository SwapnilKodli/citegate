"""Turn results/judged.jsonl and results/perturb.jsonl into the paper's numbers.

Writes results/summary.json, the LaTeX table bodies in paper/tables/ and the macros
in paper/tables/macros.tex. Nothing in the paper is typed by hand from these files.

Judge A scored every opener and carries the headline numbers. Judges B and C scored
subsets (free-tier daily quotas) and are compared with A on those subsets.

Run: python experiments/analyze.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from citegate import site_opener as so  # noqa: E402
from citegate.gate_v2 import validate_v2  # noqa: E402

RES, TAB = ROOT / "results", ROOT / "paper" / "tables"
CONDS = ["C0", "C1", "C2", "C3"]
COND_NAME = {"C0": "C0 closed-book", "C1": "C1 evidence", "C2": "C2 + citations", "C3": "C3 + code gate"}
MODEL_NAME = {"groq:openai/gpt-oss-20b": "gpt-oss-20b", "groq:openai/gpt-oss-120b": "gpt-oss-120b",
              "gemini:gemini-3.5-flash-lite": "gemini-3.5-flash-lite"}
TAGS = {"C0": "Zero", "C1": "One", "C2": "Two", "C3": "Three"}
B = 5000


def load(name: str) -> list[dict]:
    p = RES / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l] if p.exists() else []


def pct(a: float, b: float) -> float:
    return 100.0 * a / b if b else 0.0


def flagged(r: dict, j: str = "") -> bool:
    """Does the opener contain at least one claim the judge did not find in the evidence?"""
    return (r["bad_claims" + j] or 0) > 0


def line1_bad(r: dict, j: str = "") -> bool:
    return any(c.get("line") == 1 and c["label"] != "SUPPORTED" for c in (r["claim_detail" + j] or []))


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def boot_ci(by_site: dict[str, list[float]], rng: random.Random) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling sites (a site carries all its models' values)."""
    sites = list(by_site)
    means = []
    for _ in range(B):
        vals = [v for s in rng.choices(sites, k=len(sites)) for v in by_site[s]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * B)], means[int(0.975 * B)]


def classify(problem: str) -> str:
    for pat, name in [(r"isn't written on the site", "number not on site"), (r"words; max", "line too long"),
                      (r"cliché", "banned phrase"), (r"unknown snippet", "unknown citation"),
                      (r"must cite", "line 1 uncited"), (r"exclamation", "exclamation mark"),
                      (r"greeting", "greeting in line"), (r"Founder name", "founder not on site"),
                      (r"enough_info", "abstained"), (r"JSON", "invalid JSON"), (r"Expected exactly", "wrong line count"),
                      (r"empty", "empty line")]:
        if re.search(pat, problem):
            return name
    return "other"


def main() -> None:
    allrows = load("judged.jsonl")
    rows = [r for r in allrows if r["claims"] is not None]
    rng = random.Random(11)
    models = [m for m in MODEL_NAME if any(r["model"] == m for r in rows)]
    sites = sorted({r["domain"] for r in rows})
    S: dict = {"n_sites": len(sites), "n_models": len(models), "n_rows": len(rows),
               "rows_dropped_judge_failure": len(allrows) - len(rows)}

    def stats(sub: list[dict]) -> dict:
        n = len(sub)
        return {
            "n": n,
            "claims_per_output": sum(r["claims"] for r in sub) / n,
            "claim_rate": pct(sum(r["bad_claims"] for r in sub), sum(r["claims"] for r in sub)),
            "out_flag": pct(sum(flagged(r) for r in sub), n),
            "line1_flag": pct(sum(line1_bad(r) for r in sub), n),
            "numbers_per_output": sum(r["numbers"] for r in sub) / n,
            "out_bad_number": pct(sum(r["bad_numbers"] > 0 for r in sub), n),
            "empty": sum(r["n_lines"] == 0 for r in sub),
            "calls": sum(r["calls"] for r in sub) / n,
            "tok_in": sum(r["tok_in"] for r in sub) / n, "tok_out": sum(r["tok_out"] for r in sub) / n,
        }

    S["by_cond"], S["by_model_cond"], S["ci"] = {}, {}, {}
    for c in CONDS:
        sub = [r for r in rows if r["cond"] == c]
        S["by_cond"][c] = stats(sub)
        for key, fn in (("flag", flagged), ("num", lambda r: r["bad_numbers"] > 0)):
            by_site = defaultdict(list)
            for r in sub:
                by_site[r["domain"]].append(100.0 * fn(r))
            S["ci"][f"{c}_{key}"] = boot_ci(by_site, rng)
        for m in models:
            S["by_model_cond"][f"{MODEL_NAME[m]}|{c}"] = stats([r for r in sub if r["model"] == m])

    # ---- paired differences (judge A, opener level), CI over sites
    idx = {(r["model"], r["domain"], r["cond"]): r for r in rows}
    S["paired"] = {}
    for a, b in [("C0", "C1"), ("C1", "C2"), ("C2", "C3"), ("C1", "C3")]:
        by_site = defaultdict(list)
        worse = better = 0
        for m in models:
            for s in sites:
                ra, rb = idx.get((m, s, a)), idx.get((m, s, b))
                if ra and rb:
                    d = flagged(ra) - flagged(rb)
                    by_site[s].append(100.0 * d)
                    better += d > 0
                    worse += d < 0
        vals = [v for vs in by_site.values() for v in vs]
        lo, hi = boot_ci(by_site, rng)
        S["paired"][f"{a}-{b}"] = {"diff": sum(vals) / len(vals), "lo": lo, "hi": hi, "n": len(vals),
                                   "fixed": better, "broken": worse}

    # ---- audit judges B and C on the subsets they scored
    S["audit"] = {}
    for name, j in (("B", "2"), ("C", "3")):
        sub = [r for r in rows if r.get("claims" + j) is not None]
        if not sub:
            continue
        a, b = [flagged(r) for r in sub], [flagged(r, j) for r in sub]
        S["audit"][name] = {
            "n": len(sub), "kappa": kappa(a, b), "agree_pct": pct(sum(x == y for x, y in zip(a, b)), len(sub)),
            "only_A": sum(x and not y for x, y in zip(a, b)), "only_other": sum(y and not x for x, y in zip(a, b)),
            "line1_kappa": kappa([line1_bad(r) for r in sub], [line1_bad(r, j) for r in sub]),
            "line1_agree_pct": pct(sum(line1_bad(r) == line1_bad(r, j) for r in sub), len(sub)),
            "line1_by_cond": {c: {"A": pct(sum(line1_bad(r) for r in sub if r["cond"] == c), sum(r["cond"] == c for r in sub)),
                                  "other": pct(sum(line1_bad(r, j) for r in sub if r["cond"] == c), sum(r["cond"] == c for r in sub))}
                              for c in CONDS},
            "other_flags_by_line": dict(Counter(c.get("line") for r in sub if r["cond"] != "C0" for c in (r["claim_detail" + j] or [])
                                                if c["label"] != "SUPPORTED")),
            "models": sorted({MODEL_NAME[r["model"]] for r in sub}),
            "by_cond": {c: {"n": sum(r["cond"] == c for r in sub),
                            "A": pct(sum(x for r, x in zip(sub, a) if r["cond"] == c), sum(r["cond"] == c for r in sub)),
                            "other": pct(sum(y for r, y in zip(sub, b) if r["cond"] == c), sum(r["cond"] == c for r in sub))}
                        for c in CONDS}}

    # ---- the gate
    c2 = [r for r in rows if r["cond"] == "C2"]
    c3 = {(r["model"], r["domain"]): r for r in rows if r["cond"] == "C3"}
    rejected = [r for r in c2 if not r["gate_passed"]]
    abstained = [r for r in rejected if any(classify(p) == "abstained" for p in r["gate_problems"])]
    rule_rej = [r for r in rejected if r not in abstained]
    cats = Counter(c for r in rejected for c in {classify(p) for p in r["gate_problems"]})
    after = [c3[(r["model"], r["domain"])] for r in rejected if (r["model"], r["domain"]) in c3]
    passed = [r for r in c2 if r["gate_passed"]]
    S["gate"] = {
        "n_first_drafts": len(c2), "n_rejected": len(rejected), "n_abstained": len(abstained), "n_rule_rejected": len(rule_rej),
        "first_pass_pct": pct(len(passed), len(c2)),
        "final_pass_pct": pct(sum(bool(r["gate_passed"]) for r in c3.values()), len(c3)),
        "final_failing": sum(not r["gate_passed"] for r in c3.values()),
        "mean_calls_C3": sum(r["calls"] for r in c3.values()) / len(c3),
        "reject_reasons": dict(cats.most_common()),
        "rejected_per_model": {MODEL_NAME[m]: sum(r["model"] == m for r in rejected) for m in models},
        "rule_rejected_flagged_before": sum(flagged(r) for r in rule_rej),
        "rule_rejected_flagged_after": sum(flagged(c3[(r["model"], r["domain"])]) for r in rule_rej),
        "passed_n": len(passed), "passed_flagged": sum(flagged(r) for r in passed),
        "passed_flagged_pct": pct(sum(flagged(r) for r in passed), len(passed)),
        "extra_tok_in_pct": pct(S["by_cond"]["C3"]["tok_in"] - S["by_cond"]["C2"]["tok_in"], S["by_cond"]["C2"]["tok_in"]),
        "extra_tok_out_pct": pct(S["by_cond"]["C3"]["tok_out"] - S["by_cond"]["C2"]["tok_out"], S["by_cond"]["C2"]["tok_out"]),
    }
    jflag = [flagged(r) for r in c2]
    gflag = [not r["gate_passed"] and r not in abstained for r in c2]
    S["gate"]["detector"] = {"judge_flagged": sum(jflag), "gate_rejected": sum(gflag),
                             "both": sum(x and y for x, y in zip(jflag, gflag))}

    # ---- replay of stored first drafts through the repaired gate (no model calls)
    ev = {p.stem: json.loads(p.read_text(encoding="utf-8"))["evidence"] for p in (ROOT / "data" / "evidence").glob("*.json")}
    v1 = v2 = 0
    for g in load("generations.jsonl"):
        t = g["gated"]["first"]
        if len(t["lines"]) == 0:
            continue  # abstentions never reach the validator
        d = {"lines": [{"text": x, "evidence": c} for x, c in zip(t["lines"], t["cites"])], "founder_first_name": t.get("founder")}
        v1 += bool(so.validate(d, ev[g["domain"]]))
        v2 += bool(validate_v2(d, ev[g["domain"]]))
    S["gate_replay"] = {"v1_rejections": v1, "v2_rejections": v2}

    # ---- error injection
    S["perturb"] = {}
    pert = load("perturb.jsonl")
    for kind in ("original", "num_swap", "num_fab", "ent_fab"):
        sub = [r for r in pert if r["kind"] == kind]
        jud = [r for r in sub if r["judge_flag"] is not None]
        if sub:
            n = len(sub)
            S["perturb"][kind] = {"n": n, "gate": pct(sum(r["validator_flag"] for r in sub), n),
                                  "gate_v2": pct(sum(r["validator_v2_flag"] for r in sub), n),
                                  "n_judged": len(jud), "judge": pct(sum(r["judge_flag"] for r in jud), len(jud)),
                                  "either": pct(sum(r["validator_flag"] or r["judge_flag"] for r in jud), len(jud))}

    (RES / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- LaTeX
    TAB.mkdir(parents=True, exist_ok=True)
    f1 = lambda x: f"{x:.1f}"  # noqa: E731
    bc = S["by_cond"]

    lines = []
    for c in CONDS:
        s = bc[c]
        lo, hi = S["ci"][f"{c}_flag"]
        nlo, nhi = S["ci"][f"{c}_num"]
        lines.append(f"{COND_NAME[c]} & {f1(s['out_flag'])} [{f1(lo)}, {f1(hi)}] & {f1(s['claim_rate'])} & {f1(s['line1_flag'])} & "
                     f"{f1(s['out_bad_number'])} [{f1(nlo)}, {f1(nhi)}] \\\\")
    (TAB / "main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for m in models:
        st = [S["by_model_cond"][f"{MODEL_NAME[m]}|{c}"] for c in CONDS]
        lines.append(f"\\texttt{{{MODEL_NAME[m]}}} & " + " & ".join(f1(x["out_flag"]) for x in st) + " & "
                     + " & ".join(f1(x["out_bad_number"]) for x in st) + " \\\\")
    (TAB / "per_model.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [f"{COND_NAME[c]} & {bc[c]['calls']:.2f} & {bc[c]['tok_in']:.0f} & {bc[c]['tok_out']:.0f} & "
             f"{f1(bc[c]['numbers_per_output'])} & {f1(bc[c]['claims_per_output'])} \\\\" for c in CONDS]
    (TAB / "cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for name, label in (("B", "B: \\texttt{gemini-3.5-flash-lite}"), ("C", "C: \\texttt{qwen3.8-27b}")):
        if name in S["audit"]:
            a = S["audit"][name]
            lines.append(f"{label}, any line & {a['n']} & {a['kappa']:.2f} & "
                         + " & ".join(f"{f1(a['by_cond'][c]['A'])}/{f1(a['by_cond'][c]['other'])}" for c in CONDS) + " \\\\")
            lines.append(f"\quad line 1 only & {a['n']} & {a['line1_kappa']:.2f} & "
                         + " & ".join(f"{f1(a['line1_by_cond'][c]['A'])}/{f1(a['line1_by_cond'][c]['other'])}" for c in CONDS) + " \\\\")
    (TAB / "audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    names = {"original": "none (control)", "num_swap": "number swapped", "num_fab": "fabricated number",
             "ent_fab": "fabricated entity"}
    lines = [f"{names[k]} & {v['n']} & {f1(v['gate'])} & " + (f"{f1(v['judge'])} & {f1(v['either'])}" if v["n_judged"] else "-- & --")
             + " \\\\" for k, v in S["perturb"].items()]
    (TAB / "perturb.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def macro(name: str, val) -> str:
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    g, pr = S["gate"], S["paired"]
    M = [macro("nSites", S["n_sites"]), macro("nModels", S["n_models"]), macro("nOutputs", S["n_rows"]),
         macro("nPerCond", bc["C0"]["n"]),
         macro("firstPassPct", f1(g["first_pass_pct"])), macro("finalPassPct", f1(g["final_pass_pct"])),
         macro("nRejected", g["n_rejected"]), macro("nAbstained", g["n_abstained"]), macro("nRuleRejected", g["n_rule_rejected"]),
         macro("nFirstDrafts", g["n_first_drafts"]), macro("finalFailing", g["final_failing"]),
         macro("meanCalls", f"{g['mean_calls_C3']:.2f}"),
         macro("extraTokIn", f1(g["extra_tok_in_pct"])), macro("extraTokOut", f1(g["extra_tok_out_pct"])),
         macro("passedN", g["passed_n"]), macro("passedFlagged", g["passed_flagged"]), macro("passedFlaggedPct", f1(g["passed_flagged_pct"])),
         macro("ruleRejBefore", g["rule_rejected_flagged_before"]), macro("ruleRejAfter", g["rule_rejected_flagged_after"]),
         macro("detJudge", g["detector"]["judge_flagged"]), macro("detBoth", g["detector"]["both"]),
         macro("replayVone", S["gate_replay"]["v1_rejections"]), macro("replayVtwo", S["gate_replay"]["v2_rejections"])]
    for c in CONDS:
        M += [macro(f"flag{TAGS[c]}", f1(bc[c]["out_flag"])), macro(f"claim{TAGS[c]}", f1(bc[c]["claim_rate"])),
              macro(f"badNum{TAGS[c]}", f1(bc[c]["out_bad_number"]))]
    for k, tag in [("C0-C1", "ZeroOne"), ("C1-C2", "OneTwo"), ("C2-C3", "TwoThree"), ("C1-C3", "OneThree")]:
        p = pr[k]
        M += [macro(f"diff{tag}", f1(p["diff"])), macro(f"diff{tag}Lo", f1(p["lo"])), macro(f"diff{tag}Hi", f1(p["hi"])),
              macro(f"fixed{tag}", p["fixed"]), macro(f"broken{tag}", p["broken"])]
    for name in ("B", "C"):
        if name in S["audit"]:
            a = S["audit"][name]
            M += [macro(f"audit{name}N", a["n"]), macro(f"audit{name}Kappa", f"{a['kappa']:.2f}"), macro(f"audit{name}Agree", f1(a["agree_pct"])),
                  macro(f"audit{name}LineKappa", f"{a['line1_kappa']:.2f}"), macro(f"audit{name}LineAgree", f1(a["line1_agree_pct"]))]
    for k, tag in [("original", "Orig"), ("num_swap", "Swap"), ("num_fab", "NumFab"), ("ent_fab", "EntFab")]:
        if k in S["perturb"]:
            v = S["perturb"][k]
            M += [macro(f"p{tag}N", v["n"]), macro(f"p{tag}Gate", f1(v["gate"])), macro(f"p{tag}GateTwo", f1(v["gate_v2"])),
                  macro(f"p{tag}Judge", f1(v["judge"]))]
    M.append(macro("pJudgedN", min((v["n_judged"] for v in S["perturb"].values()), default=0)))
    M.append(macro("nGenerated", len(allrows)))
    (TAB / "macros.tex").write_text("\n".join(M) + "\n", encoding="utf-8")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
