"""Block deployment if Great Docs omitted a published release"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def check_changelog(site: Path, releases: set[str], tag: str) -> None:
    if not (site / "changelog/index.html").is_file():
        raise SystemExit("Missing redirect from /mizani/changelog/")
    page = (site / "changelog.html").read_text()
    rendered = set(re.findall(r'<a href="([^"]+)">GitHub</a>', page))
    missing = releases - rendered
    if missing:
        raise SystemExit("Missing releases: " + ", ".join(sorted(missing)))
    if not any(url.endswith(f"/releases/tag/{tag}") for url in releases):
        raise SystemExit(f"Missing stable release {tag} in GitHub response")


if __name__ == "__main__":
    urls = Path(sys.argv[1]).read_text().splitlines()
    check_changelog(Path("docs/_site"), set(urls), sys.argv[2])
