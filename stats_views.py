"""Elements of the Stats page: totals, size histograms, the files with
most chunks and the effect of ``--max_chunk_size``."""

from __future__ import annotations

from typing import Optional

import molecules
import theme
from canvas import Canvas, Rect
from models import CODE, DOCS
from stats import TINY, CorpusStats


def loading(canvas: Canvas, rect: Rect, stats: Optional[CorpusStats],
            spinner: str) -> bool:
    """Loading or error state for the whole page; True if drawn."""
    if stats is None:
        return False
    inner = molecules.frame(canvas, rect, "Corpus", False)
    if stats.error:
        molecules.centered(canvas, inner, [
            (f"{theme.ICON_ERR} Cannot compute the statistics", theme.ERR),
            (stats.error, theme.MUTED), ("r retries", theme.ACCENT)])
        return True
    if stats.finished:
        return False
    total = stats.total_files or 1
    molecules.centered(canvas, inner, [
        (f"{spinner} Chunking the corpus…", theme.ACCENT),
        (f"{stats.done_files:,} / {total:,} files", theme.MUTED)])
    bar_w = min(40, inner.w)
    molecules.gauge(canvas, inner.x + (inner.w - bar_w) // 2,
                    inner.y + inner.h // 2 + 2, bar_w, stats.done_files,
                    total)
    return True


def totals(canvas: Canvas, rect: Rect, stats: CorpusStats) -> None:
    """Counts per kind, sizes, tiny chunks, split definitions."""
    inner = molecules.frame(canvas, rect, f"Totals {theme.ICON_SEP} "
                            f"max_chunk_size {stats.max_size:,}", False)
    if inner.h <= 0:
        return
    x, w, y = inner.x, inner.w, inner.y
    every = stats.sizes.get(CODE, []) + stats.sizes.get(DOCS, [])
    rows = [
        ("Files", f"{stats.files:,}", theme.BASE),
        ("Chunks", f"{len(every):,}", theme.BASE),
        ("  code", f"{stats.chunks.get(CODE, 0):,}",
         theme.KIND_STYLES[CODE]),
        ("  docs", f"{stats.chunks.get(DOCS, 0):,}",
         theme.KIND_STYLES[DOCS]),
        ("Median size, code", f"{stats.median(CODE):,.0f}", theme.BASE),
        ("Median size, docs", f"{stats.median(DOCS):,.0f}", theme.BASE),
        (f"Chunks under {TINY}", f"{sum(1 for s in every if s < TINY):,}",
         theme.BASE),
        ("Largest", f"{max(every, default=0):,}", theme.BASE),
        ("Code chunks inside a class/def", f"{stats.split_definitions:,}",
         theme.BASE),
    ]
    if stats.unreadable:
        rows.append(("Unreadable files", f"{stats.unreadable}", theme.WARN))
    for label, value, style in rows[:inner.h - 2]:
        molecules.labeled_value(canvas, x, y, w, label, value, style)
        y += 1
    over = sum(1 for s in every if s > stats.max_size)
    y += 1
    if over:
        molecules.status(canvas, x, y, theme.ICON_ERR,
                         f"{over} chunk(s) over the limit", theme.ERR, w)
    else:
        molecules.status(canvas, x, y, theme.ICON_OK,
                         "every chunk within the limit", theme.OK, w)


def histogram(canvas: Canvas, rect: Rect, stats: CorpusStats,
              kind: str) -> None:
    """Chunk sizes of one kind, one bar per size bucket."""
    inner = molecules.frame(canvas, rect, f"Sizes {theme.ICON_SEP} {kind}",
                            False)
    rows = stats.histogram(kind)
    if inner.h <= 0:
        return
    if not rows:
        molecules.centered(canvas, inner, [("No chunk.", theme.MUTED)])
        return
    molecules.bar_chart(canvas, inner, [label for label, _ in rows],
                        [count for _, count in rows],
                        theme.KIND_STYLES[kind].on(theme.SURFACE))


def top_files(canvas: Canvas, rect: Rect, stats: CorpusStats,
              root: str) -> None:
    """The files cut into the most chunks."""
    inner = molecules.frame(canvas, rect, "Most chunks", False)
    if inner.h <= 0:
        return
    names = [p[len(root):].lstrip("/") if p.startswith(root) else p
             for p, _ in stats.top_files]
    counts = [n for _, n in stats.top_files]
    width = min(inner.w // 2, max((len(n) for n in names), default=0))
    molecules.bar_chart(canvas, inner,
                        [molecules.truncate(n, width) for n in names],
                        counts)


def compared(canvas: Canvas, rect: Rect, stats: CorpusStats) -> None:
    """Chunks per ``--max_chunk_size`` (recall is in the README)."""
    inner = molecules.frame(canvas, rect, "Effect of --max_chunk_size",
                            False)
    if inner.h <= 0:
        return
    head = f"{'size':>6} {'chunks':>8} {'median':>7} {'<' + str(TINY):>6}"
    canvas.put(inner.x, inner.y, head, theme.HEADING, limit=inner.w)
    for i, row in enumerate(stats.compared[:inner.h - 1]):
        style = theme.SELECTED if row.max_size == stats.max_size \
            else theme.BASE
        canvas.put(inner.x, inner.y + 1 + i,
                   f"{row.max_size:>6,} {row.chunks:>8,} {row.median:>7,.0f}"
                   f" {row.tiny:>6,}", style, limit=inner.w)
