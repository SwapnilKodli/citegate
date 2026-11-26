"""Static checks for the paper when no TeX is installed: every macro and citation resolves,
environments balance, and every input file and figure exists. Run: python paper/check.py"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / "citegate.tex").read_text(encoding="utf-8")
macros = (HERE / "tables" / "macros.tex").read_text(encoding="utf-8")
tables = "".join(p.read_text(encoding="utf-8") for p in (HERE / "tables").glob("*.tex"))
bib = (HERE / "refs.bib").read_text(encoding="utf-8")

BS = chr(92)
used = set(re.findall(re.escape(BS) + "([A-Za-z]+)", (s + tables).replace(BS + BS, " ")))
defined = set(re.findall("newcommand{" + re.escape(BS) + "([A-Za-z]+)}", macros))
std = set("""makeatletter makeatother tablebody resizebox documentclass usepackage input begin end title author IEEEauthorblockN IEEEauthorblockA maketitle section
subsection textbf emph cite ref label item caption centering includegraphics textwidth columnwidth toprule midrule
bottomrule cmidrule multicolumn shortstack setlength tabcolsep texttt bibliographystyle bibliography ifnum else fi
kappa quad newcommand""".split())
problems = []
unknown = sorted(used - defined - std)
if unknown:
    problems.append(f"undefined macros: {unknown}")
cites = {c.strip() for m in re.findall(r"cite{([^}]*)}", s) for c in m.split(",")}
keys = set(re.findall(r"@\w+{(\w+),", bib))
if cites - keys:
    problems.append(f"citations missing from refs.bib: {sorted(cites - keys)}")
if keys - cites:
    problems.append(f"uncited references: {sorted(keys - cites)}")
for env in set(re.findall(r"begin{(\w+\*?)}", s)):
    if s.count("begin{" + env + "}") != s.count("end{" + env + "}"):
        problems.append(f"unbalanced environment {env}")
for f in re.findall(r"(?:input|tablebody){([^}]*)}", s) + re.findall(r"includegraphics(?:\[[^\]]*\])?{([^}]*)}", s):
    if not (HERE / f).exists():
        problems.append(f"missing file {f}")
labels, refs = set(re.findall(r"label{([^}]*)}", s)), set(re.findall(r"[^e]ref{([^}]*)}", s))
if refs - labels:
    problems.append(f"references to missing labels: {sorted(refs - labels)}")
if s.count("{") != s.count("}"):
    problems.append(f"brace count differs: {s.count('{')} vs {s.count('}')}")
if "%%" in re.sub(r"(?m)^%%.*$", "", s):
    problems.append("placeholder left in text")
print("words:", len(s.split()), "| references:", len(keys), "| tables:", s.count("begin{table}"), "| figures:", s.count("begin{figure"))
print("\n".join(problems) if problems else "OK")
sys.exit(1 if problems else 0)
