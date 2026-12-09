"""Elements of the Chunks and Lab pages: file list, file text with its
chunks, chunk inspector, step list and step inspector."""

from __future__ import annotations

import bisect
from typing import List, Optional, Sequence, Tuple

import molecules
import theme
from canvas import Canvas, Rect
from models import Chunk, FileView, Step
from theme import Style

TAB_WIDTH = 4
GUTTER = 6  # "  12 ▌" : chunk number, then the marker column


def line_offsets(text: str) -> List[int]:
    """Start offset of every line (``\\n`` ends a line), plus the end."""
    starts = [0]
    starts.extend(i + 1 for i, ch in enumerate(text) if ch == "\n")
    if starts[-1] != len(text):
        starts.append(len(text))
    return starts


def line_of(starts: List[int], offset: int) -> int:
    """The line (0-based) holding ``offset``."""
    return max(0, bisect.bisect_right(starts, offset) - 1)


def _chunk_index(chunks: Sequence[Chunk], starts: List[int],
                 offset: int) -> int:
    """Index of the chunk containing ``offset``, or -1 (``starts`` are
    the chunks' start offsets, computed once per frame)."""
    i = bisect.bisect_right(starts, offset) - 1
    if i >= 0 and offset < chunks[i].end:
        return i
    return -1


# ------------------------------------------------------------- lists
def file_list(canvas: Canvas, rect: Rect, files: List[Tuple[str, str]],
              selected: int, focused: bool, query: str,
              root: str) -> None:
    """The corpus files (filtered), one per row; kind in color."""
    title = f"Files {theme.ICON_SEP} {len(files):,}"
    note = f"/{query}" if query else ""
    inner = molecules.frame(canvas, rect, title, focused, note=note)
    if inner.h <= 0:
        return
    if not files:
        molecules.centered(canvas, inner, [
            ("No file matches.", theme.MUTED),
            ("Esc clears the filter", theme.ACCENT)])
        return
    first = molecules.scroll_window(selected, len(files), inner.h)
    for row, (path, kind) in enumerate(files[first:first + inner.h]):
        index = first + row
        short = path[len(root):].lstrip("/") if path.startswith(root) \
            else path
        y = inner.y + row
        molecules.list_row(canvas, inner, y, f"  {short}",
                           index == selected, focused)
        if index != selected:
            canvas.put(inner.x, y, "●", theme.KIND_STYLES[kind])


def step_list(canvas: Canvas, rect: Rect, steps: List[Step], selected: int,
              focused: bool) -> None:
    """The steps of a chunker trace."""
    inner = molecules.frame(canvas, rect, f"Steps {theme.ICON_SEP} "
                            f"{len(steps)}", focused)
    if inner.h <= 0:
        return
    first = molecules.scroll_window(selected, len(steps), inner.h)
    for row, step in enumerate(steps[first:first + inner.h]):
        index = first + row
        molecules.list_row(canvas, inner, inner.y + row,
                           f"{index + 1:>3} {step.title}",
                           index == selected, focused,
                           theme.MUTED if index > selected else theme.BASE)


# ------------------------------------------------------------- text
def file_text(canvas: Canvas, rect: Rect, title: str, text: str,
              chunks: Sequence[Chunk], selected: int, scroll: int,
              focused: bool, focus: Optional[Tuple[int, int]] = None,
              note: str = "") -> int:
    """File text with chunks drawn as alternating backgrounds, the
    selected chunk raised and marked in the gutter. ``focus`` marks a
    range in the gutter (the Lab's current work). Return the scroll used
    (it follows the selected chunk or the focus)."""
    inner = molecules.frame(canvas, rect, title, focused, note=note)
    if inner.h <= 0 or inner.w <= GUTTER:
        return scroll
    if not text:
        molecules.centered(canvas, inner, [("Empty file.", theme.MUTED)])
        return 0
    starts = line_offsets(text)
    lines = len(starts) - 1
    scroll = _follow(starts, chunks, selected, focus, scroll, inner.h,
                     lines)
    width = inner.w - GUTTER
    chunk_starts = [c.start for c in chunks]
    for row in range(inner.h):
        number = scroll + row
        if number >= lines:
            break
        y = inner.y + row
        _gutter(canvas, inner.x, y, starts, number, chunks, chunk_starts,
                selected, focus)
        _line(canvas, inner.x + GUTTER, y, width, text, starts[number],
              starts[number + 1], chunks, chunk_starts, selected)
    return scroll


def _follow(starts: List[int], chunks: Sequence[Chunk], selected: int,
            focus: Optional[Tuple[int, int]], scroll: int, height: int,
            lines: int) -> int:
    """Keep the selected chunk (or the focus) on screen."""
    target: Optional[Tuple[int, int]] = focus
    if target is None and 0 <= selected < len(chunks):
        target = (chunks[selected].start, chunks[selected].end)
    if target is not None:
        top = line_of(starts, target[0])
        bottom = line_of(starts, max(target[0], target[1] - 1))
        if top < scroll or top >= scroll + height:
            scroll = top - 2
        elif bottom >= scroll + height and bottom - top < height:
            scroll = bottom - height + 1
    return min(max(0, scroll), max(0, lines - height))


def _gutter(canvas: Canvas, x: int, y: int, starts: List[int], number: int,
            chunks: Sequence[Chunk], chunk_starts: List[int], selected: int,
            focus: Optional[Tuple[int, int]]) -> None:
    line_start, line_end = starts[number], starts[number + 1]
    index = _chunk_index(chunks, chunk_starts, line_start)
    lo = bisect.bisect_left(chunk_starts, line_start)
    hi = bisect.bisect_left(chunk_starts, max(line_end, line_start + 1))
    begins = list(range(lo, hi))
    if begins:
        canvas.put(x, y, f"{begins[0] + 1:>4} ",
                   theme.CHUNK_GUTTER_SELECTED if begins[0] == selected
                   else theme.CHUNK_GUTTER)
    in_focus = focus is not None and focus[0] < line_end \
        and line_start < focus[1]
    if index == selected and selected >= 0 or in_focus:
        canvas.put(x + GUTTER - 1, y, theme.ICON_SELECT,
                   theme.CHUNK_GUTTER_SELECTED.on(theme.BG))


def _line(canvas: Canvas, x: int, y: int, width: int, text: str,
          start: int, end: int, chunks: Sequence[Chunk],
          chunk_starts: List[int], selected: int) -> None:
    """One file line, each character on its chunk's background."""
    col = 0
    for offset in range(start, end):
        ch = text[offset]
        if ch in "\r\n":
            continue
        cells = " " * (TAB_WIDTH - col % TAB_WIDTH) if ch == "\t" else ch
        if col + len(cells) > width:
            canvas.put(x + width - 1, y, theme.ELLIPSIS, theme.FAINT)
            return
        canvas.put(x + col, y, cells,
                   _style(_chunk_index(chunks, chunk_starts, offset),
                          selected))
        col += len(cells)
    # Paint the rest of the line with the chunk of its line ending, so a
    # chunk reads as a block.
    index = _chunk_index(chunks, chunk_starts, max(start, end - 1))
    if index >= 0 and col < width:
        canvas.put(x + col, y, " " * (width - col), _style(index, selected))


def _style(index: int, selected: int) -> Style:
    if index < 0:
        return theme.UNCHUNKED
    if index == selected:
        return theme.CHUNK_SELECTED
    return theme.CHUNK_ODD if index % 2 else theme.CHUNK_EVEN


# ------------------------------------------------------------- inspectors
def chunk_inspector(canvas: Canvas, rect: Rect, view: Optional[FileView],
                    selected: int, words: Optional[int]) -> None:
    """The selected chunk: range, size, names, words; the file's chunks."""
    inner = molecules.frame(canvas, rect, "Chunk", False)
    if inner.h <= 0:
        return
    if view is None:
        molecules.centered(canvas, inner, [
            ("No file open.", theme.MUTED),
            ("Enter opens the selected file", theme.ACCENT)])
        return
    x, w, y = inner.x, inner.w, inner.y
    if not view.chunks:
        canvas.put(x, y, "This file has no chunk (blank).", theme.MUTED)
        return
    chunk = view.chunks[selected]
    rows = [
        ("Chunk", f"{selected + 1} / {len(view.chunks)}", theme.BASE),
        ("Kind", view.kind, theme.KIND_STYLES[view.kind]),
        ("Range", f"{chunk.start:,}–{chunk.end:,}", theme.BASE),
        ("Size", f"{chunk.size:,} / {view.max_size:,}",
         theme.BASE if chunk.size <= view.max_size else theme.ERR),
    ]
    if words is not None:
        rows.append(("Search words", f"{words:,}", theme.BASE))
    for label, value, style in rows:
        molecules.labeled_value(canvas, x, y, w, label, value, style)
        y += 1
    molecules.gauge(canvas, x, y, w, chunk.size, view.max_size)
    y += 2
    molecules.heading(canvas, x, y,
                      "Names" if view.kind == "code" else "Heading path", w)
    y += 1
    label = chunk.label(view.kind) or "(module code, no name)"
    for line in molecules.wrap(label, w)[:max(0, inner.y + inner.h - y - 4)]:
        canvas.put(x, y, line, theme.TAG)
        y += 1
    y += 1
    if y + 2 < inner.y + inner.h:
        molecules.heading(canvas, x, y, "File", w)
        sizes = [c.size for c in view.chunks]
        molecules.labeled_value(canvas, x, y + 1, w, "Characters",
                                f"{len(view.text):,}", theme.BASE)
        molecules.labeled_value(canvas, x, y + 2, w, "Largest chunk",
                                f"{max(sizes):,}", theme.BASE)


def step_inspector(canvas: Canvas, rect: Rect, steps: List[Step],
                   selected: int, playing: bool, spinner: str) -> None:
    """The selected step: what ran, the sentence, what it produced."""
    inner = molecules.frame(canvas, rect, "Step", False)
    if inner.h <= 0 or not steps:
        return
    step = steps[selected]
    x, w, y = inner.x, inner.w, inner.y
    molecules.labeled_value(canvas, x, y, w, "Step",
                            f"{selected + 1} / {len(steps)}", theme.BASE)
    molecules.gauge(canvas, x, y + 1, w, selected + 1, len(steps))
    y += 3
    molecules.heading(canvas, x, y, step.title, w)
    y += 1
    for line in molecules.wrap(step.detail, w):
        if y >= inner.y + inner.h - 3:
            break
        canvas.put(x, y, line, theme.BASE)
        y += 1
    y += 1
    if step.spans and y < inner.y + inner.h - 1:
        biggest = max(s.size for s in step.spans)
        molecules.labeled_value(canvas, x, y, w, "Pieces",
                                f"{len(step.spans):,}", theme.BASE)
        molecules.labeled_value(canvas, x, y + 1, w, "Largest",
                                f"{biggest:,}", theme.BASE)
    if playing:
        canvas.put(x, inner.y + inner.h - 1, f"{spinner} Playing",
                   theme.ACCENT)
