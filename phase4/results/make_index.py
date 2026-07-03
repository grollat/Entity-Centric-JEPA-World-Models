"""
Generate FIGURE_INDEX.md from the evidence manifest + the figures actually present on disk. Each entry: id,
title, property proved, draft caption (built from the figure's measurement rows), source data, paper section,
HEADLINE flag, and generation status (generated / PENDING data-gen).

    python make_index.py
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, HERE)
from evidence import FIGURES, ROWS, rows_for

FIGDIR = os.path.join(HERE, "figures")
# qualitative figures with their own data-gen scripts (not in make_figures)
QUAL = {"A1_opponency": "make_qualitative.py", "A2_overlay": "make_qualitative.py",
        "A5_energy": "make_qualitative.py", "A4_filmstrip": "make_qualitative.py",
        "B7_bfo": "TABLE not plot — rows in MEASUREMENTS.csv + per-game scorecards in phase2/portability/BFO_SCORECARD_*.md"}


def caption(fid, proves):
    rs = rows_for(fid)
    nums = "; ".join(f"{r[2]} = {r[3]}" + (f" (base {r[4]})" if r[4] not in ("—", "") else "") for r in rs[:4])
    cap = proves
    if nums:
        cap += f"  Key values: {nums}."
    return cap


def srcs(fid):
    return ", ".join(sorted(set(r[5] for r in rows_for(fid)))) or "(qualitative — model inference)"


def run():
    headline = [f[0] for f in FIGURES if f[4]]
    lines = ["# FIGURE INDEX — evidence package", "",
             f"{len(FIGURES)} figures. **HEADLINE set ({len(headline)} money figures):** "
             + ", ".join(f"`{h}`" for h in headline) + ".", "",
             "Every figure's numbers come from `MEASUREMENTS.csv` (single source of truth). Style: `plotstyle.py`. "
             "Quantitative figures: `make_figures.py`; qualitative: `make_qualitative.py`.", ""]
    by_part = [("PART A — front-end (Phase 0)", "A"), ("PART B — world model (Phase 1/2)", "B"),
               ("PART C — corrigibility law", "C"), ("Architecture", "ARCH")]
    gaps = []
    for ptitle, pre in by_part:
        figs = [f for f in FIGURES if f[0].startswith(pre)]
        if not figs:
            continue
        lines.append(f"## {ptitle}\n")
        for fid, title, proves, section, hl in figs:
            exists = os.path.exists(os.path.join(FIGDIR, f"{fid}.png"))
            status = "✅ generated" if exists else f"⏳ PENDING — {QUAL.get(fid, 'data-gen')}"
            if not exists:
                gaps.append(fid)
            lines += [f"### {'⭐ ' if hl else ''}`{fid}` — {title}",
                      f"- **Proves:** {proves}",
                      f"- **Caption (draft):** {caption(fid, proves)}",
                      f"- **Source data:** {srcs(fid)}",
                      f"- **Paper section:** {section}  ·  **Headline:** {'YES' if hl else 'no'}  ·  **Status:** {status}", ""]
    lines += ["## Gap list (figures still needing a data-gen run)", ""]
    lines += [f"- `{g}` — {QUAL.get(g, 'data-gen script')}" for g in gaps] or ["- none — all figures generated."]
    with open(os.path.join(HERE, "FIGURE_INDEX.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"FIGURE_INDEX.md — {len(FIGURES)} figures, {len(headline)} headline, {len(gaps)} pending: {gaps}")


if __name__ == "__main__":
    run()
