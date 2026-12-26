#!/usr/bin/env python3
"""Redraws the charts (charts/*.svg) and the tables of the README from results/ and quality/."""

import html
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STYLE = """
text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;fill:#1a1a19} .t{font-size:15px;font-weight:600} .l,.n{font-size:12px;fill:#5f5e5a} .v{font-size:12px} .g{font-size:12px;font-weight:600}
.f{fill:#fff;stroke:#e1e0db} .a{fill:#a6a6a6} .b{fill:#2a78d6}
@media(prefers-color-scheme:dark){text{fill:#f0efea} .l,.n{fill:#b3b2ab} .f{fill:#1a1a19;stroke:#3a3a37} .a{fill:#8b8b88} .b{fill:#3987e5}}
"""
TESTS = {"bigcodebench": "Code (BigCodeBench)", "musr": "Reasoning (MuSR)", "bfcl": "Tool calls (BFCL)"}


def num(v, dec=0):
    return f"{v:,.{dec}f}"


def read_lines(path):
    return [json.loads(li) for li in (ROOT / path).read_text(encoding="utf-8").splitlines() if li.strip()]


def chart(name, title, legends, rows, width=420, x0=150, full=205, unit="", top=None, right=None, dec=0):
    """rows: [(label, [(class, value)], text on the right)]. Bars start from zero."""
    top = top or max(v for _, vals, _ in rows for _, v in vals)
    body, x, y = [], 16, 38
    for css, legend in legends:
        body.append(f'<rect class="{css}" x="{x}" y="{y}" width="10" height="10" rx="2"/><text class="l" x="{x + 15}" y="{y + 9}">{html.escape(legend)}</text>')
        x += 34 + round(len(legend) * 6.8)
    if right:
        body.append(f'<text class="l" x="{width - 16}" y="{y + 9}" text-anchor="end">{html.escape(right)}</text>')
    y += 28 if legends else 8
    for label, vals, end in rows:
        middle = y + len(vals) * 7 + 3
        body.append(f'<text class="n" x="{x0 - 10}" y="{middle}" text-anchor="end">{html.escape(label)}</text>')
        for i, (css, v) in enumerate(vals):
            w, yy = max(4, v / top * full), y + i * 14
            body.append(f'<path class="{css}" d="M{x0} {yy}h{w - 3:.1f}a3 3 0 0 1 3 3v6a3 3 0 0 1-3 3h-{w - 3:.1f}z"/><text class="v" x="{x0 + w + 6:.1f}" y="{yy + 10}">{num(v, dec)}{unit}</text>')
        if end:
            body.append(f'<text class="g" x="{width - 16}" y="{middle}" text-anchor="end">{html.escape(end)}</text>')
        y += len(vals) * 14 + 10
    height = y + 6
    names = dict(legends)
    summary = "; ".join(f"{e}: " + ", ".join(f"{names.get(c, '')} {num(v, dec)}{unit}".strip() for c, v in vals) for e, vals, _ in rows)
    (ROOT / "charts" / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">\n'
        f'<title id="t">{html.escape(title)}</title><desc id="d">{html.escape(summary)}</desc>\n<style>{STYLE}</style>\n'
        f'<rect class="f" x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="8"/>\n<text class="t" x="16" y="26">{html.escape(title)}</text>\n' + "\n".join(body) + "\n</svg>\n", encoding="utf-8")


def compare(a, b):
    """Questions passed by one version only, difference B - A and 95% margin in points, exact McNemar test."""
    if a.keys() != b.keys():
        raise ValueError("the two versions did not answer the same questions")
    n, lost, won = len(a), sum(a[q] > b[q] for q in a), sum(a[q] < b[q] for q in a)
    m, delta = lost + won, (won - lost) / len(a)
    p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(lost, won) + 1)) / 2**m)
    return lost, won, 100 * delta, 196 * math.sqrt((m / n - delta**2) / n), p


def table(text, name, content):
    start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
    if start not in text:
        raise ValueError(f"mark {start} missing from the README")
    return re.sub(f"{re.escape(start)}.*?{re.escape(end)}", lambda _: f"{start}\n{content}\n{end}", text, flags=re.DOTALL)


def main():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    before = json.loads((ROOT / "results/before.json").read_text(encoding="utf-8"))["models"]
    after = sorted(read_lines("results/speed-2026-12-26.jsonl"), key=lambda d: -d["tg"])
    lines, rows = [], []
    for d in after:
        ref = before[d["name"]]
        gain = f"× {num(d['tg'] / ref['tg'], 1)}" if ref["tg"] else "–"
        lines.append(f"| {d['name']} | {num(ref['tg']) if ref['tg'] else '–'} | **{num(d['tg'])}** | {gain} | {num(d['long_pp'])} | {num(d['vram'])} | {'all five' if d['patches'] == '01-05' else '01 and 02'} | {ref['draft']} | {ref['draft_after']} |")
        rows.append((d["name"], [("a", ref["tg"])] * bool(ref["tg"]) + [("b", d["tg"])], gain))
    readme = table(readme, "speed", "| Model | Before (tok/s) | After (tok/s) | Gain | Prompt (tok/s) | VRAM (MiB) | Patches | Draft before | Draft after |\n|---|---:|---:|---:|---:|---:|---|---|---|\n" + "\n".join(lines))
    chart("speed", "Tokens generated per second, RTX 4090", [("a", "before"), ("b", "after")], rows, width=640, x0=186, full=330, right="gain")

    r = {(d["name"], d["patches"]): d["tg"] for d in read_lines("results/other-questions-2026-12-26.jsonl")}
    readme = table(readme, "others", "| 15 other questions | First version (tok/s) | Final version | Gain |\n|---|---:|---:|---:|\n" + "\n".join(
        f"| {n} | {num(r[n, '01-02'])} | **{num(r[n, '01-05'])}** | +{num(100 * (r[n, '01-05'] / r[n, '01-02'] - 1))}% |" for n in sorted({n for n, _ in r}, key=lambda n: -r[n, "01-05"])))

    m = json.loads((ROOT / "results/patches-2026-12-26.json").read_text(encoding="utf-8"))["measurements"]
    names = ["chain of 7", "+ 03, tree of 23", "+ 04, CUDA kernels", "+ 05, logits", "+ Q3_K copy"]
    chart("patches", "Qwen3.8 27B: tok/s, patch by patch", [], [(name, [("b" if i else "a", x[3])], "") for i, (name, x) in enumerate(zip(names, m, strict=False))])

    q = json.loads((ROOT / "quality/results-2026-12-26.json").read_text(encoding="utf-8"))["models"]
    a, b = q["original"], q["optimized"]
    rows, lines, everything = [], [], ({}, {})
    for e, name in TESTS.items():
        ra, rb = a[e]["passed"], b[e]["passed"]
        rows.append((name.split(" (")[0], [("a", 100 * sum(ra.values()) / len(ra)), ("b", 100 * sum(rb.values()) / len(rb))], ""))
        for part, r in zip(everything, (ra, rb), strict=True):
            part.update({(e, k): v for k, v in r.items()})
        lines.append((name, ra, rb))
    lines.append(("**Together**", *everything))
    body = []
    for name, ra, rb in lines:
        lost, won, delta, margin, p = compare(ra, rb)
        body.append(f"| {name} | {len(ra)} | {num(100 * sum(ra.values()) / len(ra), 1)}% | {num(100 * sum(rb.values()) / len(rb), 1)}% | {'+' if delta > 0 else '−' if delta < 0 else ''}{num(abs(delta), 1)} ± {num(margin, 1)} | {lost} / {won} | {num(p, 2)} |")
    readme = table(readme, "quality", "| Test | Questions | Before | After | Difference (points, at 95%) | Passed by one only (before / after) | p |\n|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(body))
    chart("quality", "Qwen3.8 27B: questions passed", [("a", "original llama.cpp"), ("b", "this repository")], rows, unit="%", top=100, dec=1)

    r = {(d["name"], d["ngram_mod"]): d for d in read_lines("results/copying-2026-12-26.jsonl")}
    order = sorted({n for n, _ in r}, key=lambda n: -r[n, True]["copy"])
    readme = table(readme, "copying", "| Model | Copy without `ngram-mod` (tok/s) | Copy with it | New text, without → with |\n|---|---:|---:|---:|\n" + "\n".join(
        f"| {n} | {num(r[n, False]['copy'])} | **{num(r[n, True]['copy'])}** | {num(r[n, False]['new'])} → {num(r[n, True]['new'])} |" for n in order))
    (ROOT / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
