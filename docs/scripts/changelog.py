"""Escape the wildcard in the historical Tableau colour example for Quarto"""

from __future__ import annotations

from pathlib import Path

page = Path("changelog.qmd")
if page.exists():
    text = page.read_text()
    page.write_text(text.replace('"tab:*"', r'"tab:\*"'))
