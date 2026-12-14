"""Self-contained SVG charts for the README (light and dark aware, no dependencies)."""

from __future__ import annotations

import html
from typing import Any

STYLE = (
    "<style>.bg{fill:#fff}.t{fill:#1f2328;font:600 15px system-ui,sans-serif}"
    ".s{fill:#59636e;font:12px system-ui,sans-serif}.l{fill:#1f2328;font:12px system-ui,sans-serif}"
    ".g{stroke:#d1d9e0;stroke-width:1}.f{stroke:#2f6fdb;stroke-width:1.5;fill:none;stroke-dasharray:4 3}"
    ".p{fill:#2f6fdb;fill-opacity:.8;stroke:#fff;stroke-width:1}.q{fill:#d97706;fill-opacity:.9;stroke:#fff}"
    ".c{font:600 11px system-ui,sans-serif;fill:#1f2328}"
    ".o{fill:none;stroke:#2f6fdb;stroke-width:2}"
    "@media (prefers-color-scheme:dark){.bg{fill:#0d1117}.t,.l,.c{fill:#e6edf3}.s{fill:#9198a1}"
    ".g{stroke:#30363d}.f{stroke:#5b9cf6}.p{fill:#5b9cf6;stroke:#0d1117}.q{fill:#f0a43a;stroke:#0d1117}.o{stroke:#5b9cf6}}"
    "</style>"
)


def _head(w: int, h: int, label: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{html.escape(label)}">',
        STYLE,
        f'<rect class="bg" width="{w}" height="{h}" rx="8"/>',
    ]


def pareto(points: list[tuple[float, float, int]]) -> list[int]:
    """Indices of points no other point beats on both axes (higher is better)."""
    keep = []
    for x, y, i in points:
        if not any(x2 >= x and y2 >= y and (x2 > x or y2 > y) for x2, y2, _ in points):
            keep.append(i)
    return keep


def render_scatter(data: dict[str, Any], label_top: int = 6) -> str:
    rows = [r for r in data["rows"] if r.get("speed_score") is not None]
    w, h, left, right, top, bottom = 860, 480, 56, 24, 64, 48
    pw, ph = w - left - right, h - top - bottom
    # Zoom on the bulk of the field: the lowest fifth may sit off the axis (drawn on its edge).
    ordered = sorted(r["score"] for r in rows)
    lo = max(0.0, (ordered[len(ordered) // 5] if ordered else 0) - 4)
    hi = min(100.0, (ordered[-1] if ordered else 100) + 2)
    span = max(hi - lo, 1.0)
    below = [r for r in rows if r["score"] < lo]

    def px(r: dict[str, Any]) -> float:
        return float(left + pw * r["speed_score"] / 100)

    def py(r: dict[str, Any]) -> float:
        return float(top + ph * (1 - max(r["score"] - lo, 0) / span))

    out = _head(w, h, "Quality versus speed")
    out += [
        '<text class="t" x="16" y="26">Quality vs. speed</text>',
        f'<text class="s" x="16" y="44">{html.escape(data["generated"])} · up and to the right '
        "is better · dashed line: models nothing beats on both axes</text>",
    ]
    if below:
        out.append(
            f'<text class="s" x="{w - 16}" y="26" text-anchor="end">hollow circles sit below the '
            f"axis ({len(below)}); true score in the label</text>"
        )
    for t in range(0, 101, 25):
        x = left + pw * t / 100
        out.append(f'<line class="g" x1="{x:.0f}" y1="{top}" x2="{x:.0f}" y2="{top + ph}"/>')
        out.append(f'<text class="s" x="{x:.0f}" y="{h - 28}" text-anchor="middle">{t}</text>')
    for k in range(5):
        v = lo + span * k / 4
        y = top + ph * (1 - k / 4)
        out.append(f'<line class="g" x1="{left}" y1="{y:.0f}" x2="{left + pw}" y2="{y:.0f}"/>')
        out.append(f'<text class="s" x="{left - 8}" y="{y + 4:.0f}" text-anchor="end">{v:.0f}</text>')
    out.append(
        f'<text class="s" x="{left + pw / 2:.0f}" y="{h - 10}" text-anchor="middle">'
        "speed score (time to first token and tokens/s, 0-100)</text>"
    )
    out.append(
        f'<text class="s" transform="translate(14 {top + ph / 2:.0f}) rotate(-90)" '
        'text-anchor="middle">quality score</text>'
    )
    front = pareto([(r["speed_score"], r["score"], i) for i, r in enumerate(rows)])
    path = sorted(front, key=lambda i: rows[i]["speed_score"])
    if len(path) > 1:
        pts = " ".join(f"{px(rows[i]):.0f},{py(rows[i]):.0f}" for i in path)
        out.append(f'<polyline class="f" points="{pts}"/>')
    labelled = sorted(
        set(front) | set(range(min(label_top, len(rows)))) | {i for i, r in enumerate(rows) if r["score"] < lo}
    )
    for r in rows:
        title = (
            f"<title>{html.escape(r['display'])}: score {r['score']:.1f}, "
            f"speed {r['speed_score']:.0f}</title>"
        )
        if r["score"] < lo:
            out.append(f'<circle class="o" cx="{px(r):.0f}" cy="{py(r):.0f}" r="6">{title}</circle>')
        else:
            out.append(
                f'<circle class="{"q" if r.get("new") else "p"}" cx="{px(r):.0f}" '
                f'cy="{py(r):.0f}" r="6">{title}</circle>'
            )
    taken: list[tuple[float, float, float, float]] = []
    for i in sorted(labelled, key=lambda k: -rows[k]["score"]):
        r = rows[i]
        text = r["display"].removeprefix("alias-")[:22]
        if r["score"] < lo:
            text += f" ({r['score']:.0f})"
        width = 6.2 * len(text)
        x, y = px(r), py(r)
        anchor_left = x + 12 + width > w - 8
        x0 = x - 10 - width if anchor_left else x + 10
        def clash(bx: tuple[float, float, float, float]) -> bool:
            return any(bx[0] < b[2] and b[0] < bx[2] and bx[1] < b[3] and b[1] < bx[3] for b in taken)

        box = (x0, y - 11, x0 + width, y + 3)
        dy = 0.0
        if r["score"] < lo:
            # Hollow markers must always carry their true score: try nearby free slots,
            # alternating below and above, without leaving the plot area.
            for step in range(0, 20):
                cand = (step + 1) // 2 * 13 * (1 if step % 2 else -1)
                if not top + 8 <= y + cand <= top + ph - 2:
                    continue
                box = (x0, y - 11 + cand, x0 + width, y + 3 + cand)
                dy = float(cand)
                if not clash(box):
                    break
        elif clash(box):
            continue
        y += dy
        taken.append(box)
        anchor = "end" if anchor_left else "start"
        out.append(
            f'<text class="l" x="{x - 10 if anchor_left else x + 10:.0f}" y="{y + 1:.0f}" '
            f'text-anchor="{anchor}">{html.escape(text)}</text>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _shade(value: float | None, lo: float = 50.0) -> str:
    """Blue ramp from ``lo`` to 100, so a saturated field still shows its differences."""
    if value is None:
        return "#8b949e33"
    t = min(max((value - lo) / max(100.0 - lo, 1.0), 0.0), 1.0)
    r = round(235 - 195 * t)
    g = round(240 - 130 * t)
    b = round(250 - 60 * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def render_heatmap(data: dict[str, Any], top: int = 16) -> str:
    rows = data["rows"][:top]
    cats = list(data["categories"])
    left, cell_w, cell_h, head = 210, 62, 24, 118
    w = left + cell_w * (len(cats) + 1) + 16
    h = head + cell_h * len(rows) + 16
    shown = [r["score"] for r in rows] + [
        v for r in rows for v in r["categories"].values() if v is not None
    ]
    lo = min(max(0.0, (min(shown) // 10) * 10), 90.0) if shown else 50.0
    out = _head(w, h, "Score by category")
    out += [
        '<text class="t" x="16" y="26">Score by category</text>',
        f'<text class="s" x="16" y="44">{html.escape(data["generated"])} · top {len(rows)} models · '
        f"darker is better (scale {lo:.0f}-100) · empty cells were not measured</text>",
    ]
    for j, c in enumerate(["overall", *cats]):
        x = left + j * cell_w + cell_w / 2
        out.append(
            f'<text class="s" transform="translate({x:.0f} {head - 8}) rotate(-45)">'
            f"{html.escape(c.capitalize())}</text>"
        )
    for i, r in enumerate(rows):
        y = head + i * cell_h
        name = html.escape(r["display"].removeprefix("alias-")[:30])
        out.append(f'<text class="l" x="{left - 8}" y="{y + 16}" text-anchor="end">{name}</text>')
        for j, value in enumerate([r["score"], *[r["categories"].get(c) for c in cats]]):
            x = left + j * cell_w
            fill = _shade(value, lo)
            dark_text = value is not None and value >= lo + 0.6 * (100 - lo)
            out.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" fill="{fill}"/>')
            if value is not None:
                color = "#fff" if dark_text else "#1f2328"
                out.append(
                    f'<text x="{x + cell_w / 2:.0f}" y="{y + 16}" text-anchor="middle" '
                    f'font="600 11px system-ui" font-size="11" font-weight="600" fill="{color}">'
                    f"{value:.0f}</text>"
                )
    out.append("</svg>")
    return "\n".join(out) + "\n"
