"""Join the converted front pages and the paper into one PDF, dropping blank front pages."""
import sys
from pypdf import PdfReader, PdfWriter

front, paper, out = sys.argv[1:4]
w = PdfWriter()
for page in PdfReader(front).pages:
    if page.extract_text().strip() or page.get('/Resources', {}).get('/XObject'):
        w.add_page(page)
n_front = len(w.pages)
w.append(paper)
w.write(out)
print(f"{n_front} front pages + {len(w.pages) - n_front} paper pages")
