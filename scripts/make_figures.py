"""Regenerate docs/images/*.png.

The hero and the temporal-edge figure are drawn from docs/data/example_run.json
(written by scripts/run_example.py from the example notes). The pipeline and
query-type figures are static diagrams.

    pip install -e ".[figures]"
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import math
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
DATA = ROOT / "docs" / "data" / "example_run.json"

ACCENT = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRAY = "#b4b8bd"
LIGHT = "#e6e8eb"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=100, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def _load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _valid(rel: dict, at: datetime) -> bool:
    start = datetime.fromisoformat(rel["valid_from"])
    end = datetime.fromisoformat(rel["valid_until"]) if rel["valid_until"] else None
    return start <= at and (end is None or at < end)


# ----------------------------------------------------------------------- hero


def _radial(g: nx.Graph) -> dict[str, tuple[float, float]]:
    """Hub in the centre, its neighbours on a circle, nodes further out on the same ray."""
    hub = max(g.nodes, key=lambda n: (g.degree(n), n))
    pos: dict[str, tuple[float, float]] = {hub: (0.0, 0.0)}
    ring = sorted(g.neighbors(hub))
    for i, n in enumerate(ring):
        a = math.pi / 2 + 2 * math.pi * i / len(ring) + 0.4
        pos[n] = (math.cos(a), math.sin(a))
        for j, m in enumerate(sorted(x for x in g.neighbors(n) if x not in pos and x != hub)):
            b = a + 0.45 * (j - 0.0)
            pos[m] = (pos[n][0] + 1.1 * math.cos(b), pos[n][1] + 1.1 * math.sin(b))
    for n in g.nodes:  # anything deeper (not in these examples)
        pos.setdefault(n, (0.0, -1.8))
    return pos


def _component_layout(
    g: nx.Graph, comps: list[set[str]], cell_w: float = 8.0
) -> dict[str, tuple[float, float]]:
    """Lay out each component in its own cell, left to right."""
    pos: dict[str, tuple[float, float]] = {}
    for i, comp in enumerate(comps):
        for n, (x, y) in _radial(g.subgraph(comp)).items():
            pos[n] = (i * cell_w + 2.0 * x, 1.25 * y)
    return pos


def _label_spots(g: nx.Graph, pos: dict[str, tuple[float, float]]) -> dict[str, tuple]:
    """Label each node on the side facing away from its component's centre."""
    spots: dict[str, tuple] = {}
    for comp in nx.connected_components(g):
        cx = sum(pos[n][0] for n in comp) / len(comp)
        cy = sum(pos[n][1] for n in comp) / len(comp)
        for n in comp:
            x, y = pos[n]
            dx, dy = x - cx, y - cy
            norm = (dx * dx + dy * dy) ** 0.5
            if norm < 0.2 or (g.degree(n) > 1 and n != max(comp, key=g.degree)):
                spots[n] = (x, y + 0.14, "center", "bottom")
                continue
            ux, uy = dx / norm, dy / norm
            ha = "left" if ux > 0.35 else "right" if ux < -0.35 else "center"
            va = "bottom" if uy > 0.35 else "top" if uy < -0.35 else "center"
            spots[n] = (x + 0.12 * ux, y + 0.12 * uy, ha, va)
    return spots


def hero(data: dict, t1: datetime, t2: datetime) -> None:
    rels = data["relations"]

    def key(r: dict) -> tuple[str, str]:
        return (r["subject"], r["object"])

    def preds(at: datetime) -> dict[tuple[str, str], str]:
        return {key(r): r["predicate"] for r in rels if _valid(r, at)}

    p1, p2 = preds(t1), preds(t2)
    changed = {k for k in p1.keys() & p2.keys() if p1[k] != p2[k]}

    full = nx.Graph()
    full.add_edges_from(key(r) for r in rels)
    comps = sorted(nx.connected_components(full), key=lambda c: (-len(c), sorted(c)[0]))
    # The components where something changed between the dates, then the largest others.
    focus = [c for c in comps if any(a in c for a, _ in changed)]
    focus += [c for c in comps if c not in focus][: 2 - len(focus)]
    keep = set().union(*focus)
    g = full.subgraph(keep).copy()
    shown = [r for r in rels if r["subject"] in keep]
    pos = _component_layout(g, focus)
    spots = _label_spots(g, pos)

    fig, axes = plt.subplots(2, 1, figsize=(15, 10.5))
    for ax, at in ((axes[0], t1), (axes[1], t2)):
        now = [r for r in shown if _valid(r, at)]
        now_keys = {key(r) for r in now}
        nodes = {n for k in now_keys for n in k}
        off = [key(r) for r in shown if key(r) not in now_keys]
        nx.draw_networkx_edges(g, pos, edgelist=off, ax=ax, edge_color=LIGHT, width=1.4,
                               style="dashed")
        nx.draw_networkx_edges(g, pos, edgelist=[k for k in now_keys if k not in changed],
                               ax=ax, edge_color=GRAY, width=2.2)
        hot = [r for r in now if key(r) in changed]
        nx.draw_networkx_edges(g, pos, edgelist=[key(r) for r in hot], ax=ax,
                               edge_color=ACCENT, width=4.0)
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=70,
                               node_color=[INK if n in nodes else LIGHT for n in g])
        for n, (x, y, ha, va) in spots.items():
            ax.text(x, y, n, ha=ha, va=va, fontsize=13, color=INK if n in nodes else GRAY)
        for r in hot:
            (x1, y1), (x2, y2) = pos[r["subject"]], pos[r["object"]]
            ax.text(x1 + 0.5 * (x2 - x1), y1 + 0.5 * (y2 - y1), r["predicate"],
                    ha="center", va="center", fontsize=14, color=ACCENT, weight="bold",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.set_title(f"Valid at {at:%Y-%m-%d}", fontsize=17, color=INK, loc="left")
        ax.axis("off")
        ax.margins(0.16, 0.18)
    handles = [
        Line2D([], [], color=ACCENT, lw=4.0, label="pair whose predicate changed between the dates"),
        Line2D([], [], color=GRAY, lw=2.2, label="valid at this date"),
    ]
    if any(not _valid(r, t1) or not _valid(r, t2) for r in shown):
        handles.append(Line2D([], [], color=LIGHT, lw=1.4, ls="--", label="not valid at this date"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=13,
               bbox_to_anchor=(0.5, 0.03))
    c = data["conditions"]
    fig.text(0.5, 0.0,
             f"Two of the {len(comps)} connected parts of the graph built from examples/ "
             f"with {c['ner']}, {c['llm']}, {c['embedder']}",
             ha="center", fontsize=12, color=MUTED)
    fig.subplots_adjust(bottom=0.1, hspace=0.12)
    _save(fig, "hero.png")


# -------------------------------------------------------------- pipeline


def _box(ax, x, y, w, h, title, sub="", accent=False, extra=""):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white",
                           edgecolor=ACCENT if accent else MUTED, linewidth=2.4 if accent else 1.4))
    lines = [(title, INK, "bold", 14)]
    if sub:
        lines.append((sub, MUTED, "normal", 12))
    if extra:
        lines.append((extra, ACCENT, "normal", 12))
    step = h / (len(lines) + 1)
    for i, (text, color, weight, size) in enumerate(lines):
        ax.text(x + w / 2, y + h - step * (i + 1), text, ha="center", va="center",
                fontsize=size, color=color, weight=weight)


def _arrow(ax, p, q, color=MUTED):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color,
                                 linewidth=1.6, shrinkA=0, shrinkB=0))


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(16, 7.4))
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0.8, 7.6)
    ax.axis("off")
    w, h, gap = 2.8, 1.1, 0.45
    xs = [0.2 + i * (w + gap) for i in range(5)]
    top = 5.8
    ax.text(0.2, 7.25, "Ingest", fontsize=16, weight="bold", color=INK)
    for x, (t, sub) in zip(xs, [
        ("Notes", "Obsidian, Kindle"),
        ("Chunker", "512 tokens, overlap 64"),
        ("GLiNER", "entities, score >= 0.35"),
        ("LLM (JSON)", "triples, conf >= 0.5"),
        ("Resolve names", "exact or cos >= 0.85"),
    ]):
        _box(ax, x, top, w, h, t, sub)
    for a, b in zip(xs, xs[1:]):
        _arrow(ax, (a + w, top + h / 2), (b, top + h / 2))
    mid = 3.75
    _box(ax, xs[0], mid + 0.15, w, h, "Note date", "frontmatter, Added on")
    _box(ax, xs[1], mid + 0.15, w, h, "Embedder", "chunks, entity names")
    _box(ax, xs[2], mid, 3 * w + 2 * gap, 1.4, "DuckDB",
         "relations hold during [valid_from, valid_until), plus vectors", accent=True,
         extra="a later statement on the same pair closes the earlier one")
    _arrow(ax, (xs[0] + w / 2, top), (xs[0] + w / 2, mid + 0.15 + h))
    _arrow(ax, (xs[1] + w / 2, top), (xs[1] + w / 2, mid + 0.15 + h))
    _arrow(ax, (xs[1] + w, mid + 0.7), (xs[2], mid + 0.7))
    _arrow(ax, (xs[4] + w / 2, top), (xs[4] + w / 2 - 0.6, mid + 1.4))
    # valid_from runs under the embedder box into DuckDB.
    yb = mid - 0.35
    ax.plot([xs[0] + w / 2, xs[0] + w / 2, xs[2] + 0.6], [mid + 0.15, yb, yb],
            color=ACCENT, lw=1.6)
    _arrow(ax, (xs[2] + 0.6, yb), (xs[2] + 0.6, mid), color=ACCENT)
    ax.text(xs[1] + w / 2, yb - 0.12, "note date = valid_from", ha="center", va="top",
            fontsize=12, color=ACCENT)

    low = 1.0
    ax.text(0.2, 2.6, "Ask", fontsize=16, weight="bold", color=INK)
    _box(ax, xs[0], low, w, h, "Question")
    _box(ax, xs[1], low, w, h, "Classify", "keywords, then LLM")
    _box(ax, xs[2], low, 2 * w + gap, h, "Retrieve by type",
         "chunks / paths / timeline / pairs / hubs")
    _box(ax, xs[4], low, w, h, "LLM answer", "from that context only")
    _arrow(ax, (xs[0] + w, low + h / 2), (xs[1], low + h / 2))
    _arrow(ax, (xs[1] + w, low + h / 2), (xs[2], low + h / 2))
    _arrow(ax, (xs[3] + w, low + h / 2), (xs[4], low + h / 2))
    _arrow(ax, (xs[3], mid), (xs[3], low + h), color=ACCENT)
    _save(fig, "pipeline.png")


# ----------------------------------------------------------- query types


QUERY_ROWS = [
    ("simple", "What did I note about Seneca?",
     "vector search over chunks + relations of named entities"),
    ("relational", "What do Drucker and Adler have in common?",
     "BFS paths between the first two named entities (<= 2 hops)"),
    ("temporal", "How has Team Atlas changed over time?",
     "timeline: every relation of the entity, open or closed, by valid_from"),
    ("exploratory", "What themes run through my notes?",
     "degree hubs, connected components, graph counts"),
    ("contradiction", "Are there contradictions in my notes?",
     "same subject + object, different predicate; change or conflict"),
]


def query_types() -> None:
    fig, ax = plt.subplots(figsize=(16, 6.4))
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.4, 6.2)
    ax.axis("off")
    cols = [(0.2, "Type"), (2.6, "Example question"), (9.0, "Retrieval")]
    for x, label in cols:
        ax.text(x, 5.75, label, fontsize=14, weight="bold", color=MUTED)
    ax.plot([0.2, 15.8], [5.5, 5.5], color=MUTED, lw=1.2)
    for i, (qt, q, how) in enumerate(QUERY_ROWS):
        y = 4.85 - i * 1.05
        ax.text(0.2, y, qt, fontsize=15, weight="bold", color=ACCENT, va="center")
        ax.text(2.6, y, f"“{q}”", fontsize=14, color=INK, va="center")
        ax.text(9.0, y, textwrap.fill(how, 46), fontsize=13, color=INK, va="center")
        ax.plot([0.2, 15.8], [y - 0.52, y - 0.52], color=LIGHT, lw=1.0)
    ax.text(0.2, -0.3, "Keyword hints (English and Japanese) decide first; "
            "the LLM classifies only when no hint matches.", fontsize=12, color=MUTED)
    _save(fig, "query_types.png")


# --------------------------------------------------------- temporal edges


def temporal_edges(data: dict, entity: str = "Team Atlas") -> None:
    # Pairs (entity -> object) that carry more than one predicate over time.
    out = [r for r in data["relations"] if r["subject"] == entity]
    counts: dict[str, int] = {}
    for r in out:
        counts[r["object"]] = counts.get(r["object"], 0) + 1
    rels = sorted((r for r in out if counts[r["object"]] > 1),
                  key=lambda r: (r["object"], r["valid_from"]))
    end_all = datetime(2025, 12, 31)
    probe = datetime(2024, 9, 1)
    fig, ax = plt.subplots(figsize=(15, 1.2 + 0.75 * len(rels)))
    for i, r in enumerate(rels):
        y = len(rels) - 1 - i
        start = datetime.fromisoformat(r["valid_from"])
        end = datetime.fromisoformat(r["valid_until"]) if r["valid_until"] else end_all
        on = _valid(r, probe)
        color = ACCENT if on else GRAY
        ax.plot([start, end], [y, y], color=color, lw=7, solid_capstyle="butt")
        ax.plot([start], [y], marker="|", ms=18, mew=2.2, color=INK)
        if r["valid_until"]:
            ax.plot([end], [y], marker="|", ms=18, mew=2.2, color=INK)
        else:
            ax.text(end, y, "  open", va="center", fontsize=12, color=MUTED)
        ax.text(start, y + 0.3, f"{entity} {r['predicate']} {r['object']}   ({r['source']})",
                fontsize=13, color=INK, zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(probe, color=ACCENT, lw=1.4, ls="--", zorder=1)
    ax.legend(handles=[
        Line2D([], [], color=ACCENT, lw=7, label="valid at the dashed date"),
        Line2D([], [], color=GRAY, lw=7, label="not valid at that date"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=13)
    ax.text(probe, len(rels) - 0.35, f" relations_at({probe:%Y-%m-%d})", color=ACCENT,
            fontsize=13, va="bottom")
    ax.set_ylim(-0.7, len(rels) + 0.2)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Relations of “{entity}” that changed: each holds during "
                 "[valid_from, valid_until)", loc="left", fontsize=16, color=INK, pad=14)
    _save(fig, "temporal_edges.png")


def main() -> None:
    data = _load()
    hero(data, datetime(2024, 3, 1), datetime(2025, 6, 1))
    pipeline()
    query_types()
    temporal_edges(data)


if __name__ == "__main__":
    main()
