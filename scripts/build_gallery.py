"""Write the documentation gallery's figures to docs/_gallery/ (``just gallery``).

One Markdown file per section of :data:`markets_workbench.gallery.SECTIONS`, each holding
raw HTML blocks that docs/gallery.qmd includes. Plotly loads from its CDN, so the pages
stay small. The output folder is gitignored and rebuilt by ``just docs-build``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from markets_workbench import gallery

OUT = Path(__file__).resolve().parents[1] / "docs" / "_gallery"
PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}


def section_markdown(figures: gallery.Figures) -> str:
    parts = []
    for heading, figure in figures:
        figure.update_layout(autosize=True, height=figure.layout.height or 460)
        html = figure.to_html(full_html=False, include_plotlyjs="cdn", config=PLOTLY_CONFIG)
        parts.append(f"### {heading}\n\n```{{=html}}\n{html}\n```\n")
    return "\n".join(parts)


def main(out: Path = OUT) -> int:
    out.mkdir(parents=True, exist_ok=True)
    for slug, (heading, build) in gallery.SECTIONS.items():
        figures = build()
        (out / f"{slug}.md").write_text(section_markdown(figures), encoding="utf-8", newline="\n")
        print(f"{heading}: {len(figures)} figure(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
