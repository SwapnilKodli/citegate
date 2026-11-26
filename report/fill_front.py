"""Fill the college front-page template for the LLM mini project.

Only text changes: the template keeps its fonts, sizes, logo and layout. Plural
student wording becomes singular (one-student project), "Full Stack Development"
becomes "Large Language Model", and the semester is the seventh.

Run: uv run --with python-docx python report/fill_front.py <template.docx> <out.docx>
"""
from __future__ import annotations

import copy
import sys

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

TITLE = "CiteGate: A Code-Side Citation Gate for Grounded Large Language Model Generation from Web Evidence"
NAME, USN = "Swapnil Kashinath Kodliwadmath", "ENG23CS0665"
GUIDE, GUIDE_ROLE = "Dr. Tanvir Habib Sardar", "Professor"
YEAR = "2026-2027"
COURSE = "Large Language Model"

d = docx.Document(sys.argv[1])
kids = list(d.element.body.iterchildren())


def P(i: int) -> Paragraph:
    return Paragraph(kids[i], d)


def rewrite(p: Paragraph, segments) -> None:
    """Replace a paragraph's text with (text, bold) segments, keeping its first run's format."""
    proto = copy.deepcopy(p.runs[0]._r) if p.runs else None
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    for text, bold in segments:
        run = p.add_run(text)
        if proto is not None and proto.rPr is not None:
            run._r.insert(0, copy.deepcopy(proto.rPr))
        if bold is not None:
            run.bold = bold


def drop(i: int) -> None:
    kids[i].getparent().remove(kids[i])


who = f"{NAME} ({USN})"

# Cover
rewrite(P(7), [("Large Language Model", None)])
rewrite(P(10), [(TITLE, None)])
rewrite(P(14), [(f"{NAME} - {USN}", None)])
rewrite(P(23), [(GUIDE, None)])
rewrite(P(24), [(f"{GUIDE_ROLE}, Department of Computer Science and Engineering", None)])

# Certificate
rewrite(P(39), [
    (f"This is to certify that the {COURSE} Mini Project work titled ", False),
    (f"“{TITLE}”", True), (" is carried out by ", False), (who, True),
    (", a bonafide student of the seventh semester of Bachelor of Technology in Computer Science and Engineering "
     "at the School of Engineering, Dayananda Sagar University, Bangalore in partial fulfillment for the award of "
     f"degree in Bachelor of Technology in Computer Science and Engineering, during the year {YEAR}.", False)])
cert = Table(kids[42], d)
rewrite(cert.rows[0].cells[0].paragraphs[0], [(GUIDE, None)])
role_cell = cert.rows[1].cells[0]
rewrite(role_cell.paragraphs[0], [(GUIDE_ROLE, None)])

# Declaration
rewrite(P(57), [
    ("I, ", False), (who, True),
    (", a student of the seventh semester B. Tech in Computer Science and Engineering, at School of Engineering, "
     "Dayananda Sagar University, hereby declare that the Mini Project titled ", False),
    (f"“{TITLE}”", True),
    (" has been carried out by me and submitted in partial fulfilment for the award of degree in Bachelor of "
     f"Technology in Computer Science and Engineering during the academic year {YEAR}.", False)])
decl = Table(kids[58], d)
cell = decl.rows[1].cells[0]
rewrite(cell.paragraphs[0], [(f"Name: {NAME}", None)])
if len(cell.paragraphs) > 1:
    rewrite(cell.paragraphs[1], [(f"USN: {USN}", None)])
for row in list(decl.rows)[2:5]:
    row._tr.getparent().remove(row._tr)

# Acknowledgement
rewrite(P(75), [("It is a great pleasure for me to acknowledge the assistance and support of many individuals who have "
                 f"been responsible for the successful completion of this {COURSE} mini project work.", None)])
rewrite(P(76), [("First, I take this opportunity to express my sincere gratitude to School of Engineering & Technology, "
                 "Dayananda Sagar University for providing me with a great opportunity to pursue my Bachelor’s degree "
                 "in this institution.", None)])
rewrite(P(77), [("I would like to thank ", False),
                ("Dr. Udaya Kumar Reddy K R, Dean, School of Engineering & Technology, Dayananda Sagar University", True),
                (" for his constant encouragement and expert advice.", False)])
rewrite(P(78), [("It is a matter of immense pleasure to express my sincere thanks to ", False),
                ("Dr. Pon Harshavardhanan, Department Chairman, Computer Science and Engineering, Dayananda Sagar University", True),
                (", for providing right academic guidance that made my task possible.", False)])
rewrite(P(80), [("I would like to thank my guide ", False),
                (f"{GUIDE}, {GUIDE_ROLE}, Dept. of Computer Science and Engineering, Dayananda Sagar University", True),
                (", for sparing valuable time to extend help in every step of my project work, which paved the way for "
                 "smooth progress and fruitful culmination of the project.", False)])
rewrite(P(82), [("I am also grateful to my family and friends who provided me with every requirement throughout the course.", None)])
rewrite(P(83), [("I would like to thank one and all who directly or indirectly helped me in the mini project work.", None)])

# Removals last, so the indices above stay valid: the stray "<" and the three unused student lines.
for i in (55, 17, 16, 15):
    drop(i)

cp = d.core_properties
cp.author = cp.last_modified_by = NAME
cp.title, cp.subject = TITLE, f"{COURSE} Mini Project"
d.save(sys.argv[2])
print("saved", sys.argv[2])
