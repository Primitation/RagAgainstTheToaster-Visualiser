"""Elements of the Run page: question list, question detail (answer,
sources, ground truth), the selected source's text, run progress."""

from __future__ import annotations

from typing import List, Optional

import molecules
import theme
from canvas import Canvas, Rect
from models import MIN_IOU, QuestionRun, Source, iou
from runs import REPORTED_KS, Run

COMPACT_PROGRESS = 14  # below this many rows, Progress goes compact


CORPUS_DIR = "vllm-0.10.1/"


def short_path(path: str) -> str:
    """A corpus path without its ``data/raw/vllm-0.10.1/`` prefix."""
    return path.split(CORPUS_DIR, 1)[-1]


def _found_mark(q: QuestionRun, k: int) -> str:
    value = q.truth_found(k)
    if value is None or not q.sources:
        return " "
    return theme.ICON_OK if value == 1 else (
        theme.ICON_ERR if value == 0 else theme.ICON_WARN)


def _found_style(mark: str) -> theme.Style:
    return {theme.ICON_OK: theme.OK, theme.ICON_ERR: theme.ERR,
            theme.ICON_WARN: theme.WARN}.get(mark, theme.BASE)


def question_list(canvas: Canvas, rect: Rect, run: Run,
                  shown: List[int], selected: int, focused: bool,
                  spinner: str, k: int, misses_only: bool) -> None:
    """One row per question: state, found in top-k, the question."""
    title = f"Questions {theme.ICON_SEP} {len(shown)}"
    inner = molecules.frame(canvas, rect, title, focused,
                            note="misses only" if misses_only else "")
    if inner.h <= 0:
        return
    if not shown:
        molecules.centered(canvas, inner, [
            ("No question to show.", theme.MUTED),
            ("m shows every question" if misses_only else "", theme.ACCENT)])
        return
    first = molecules.scroll_window(selected, len(shown), inner.h)
    for row, index in enumerate(shown[first:first + inner.h]):
        q = run.questions[index]
        y = inner.y + row
        glyph = spinner if q.state in (theme.SEARCHING, theme.ANSWERING) \
            else theme.STATE_GLYPHS[q.state]
        mark = _found_mark(q, k)
        is_selected = first + row == selected
        molecules.list_row(canvas, inner, y, f"{glyph} {mark} {q.question}",
                           is_selected, focused)
        if not is_selected:  # the selected row keeps one style
            canvas.put(inner.x, y, glyph, theme.STATE_STYLES[q.state])
            canvas.put(inner.x + 2, y, mark, _found_style(mark))


def question_detail(canvas: Canvas, rect: Rect, run: Run,
                    q: Optional[QuestionRun], source: int, focused: bool,
                    spinner: str) -> None:
    """Question, answer (streaming), sources with found marks, truth."""
    inner = molecules.frame(canvas, rect, "Question", focused)
    if inner.h <= 0:
        return
    if q is None:
        molecules.centered(canvas, inner, [("No question.", theme.MUTED)])
        return
    x, w, y = inner.x, inner.w, inner.y
    bottom = inner.y + inner.h
    for line in molecules.wrap(q.question, w)[:3]:
        canvas.put(x, y, line, theme.HEADING)
        y += 1
    y += 1
    y = _answer(canvas, x, y, w, bottom, run, q, spinner)
    y += 1
    if y >= bottom:
        return
    molecules.heading(canvas, x, y, f"Sources {theme.ICON_SEP} top "
                      f"{len(q.sources)}", w)
    y += 1
    if not q.searched:
        canvas.put(x, y, "Not searched yet.", theme.MUTED)
        return
    if not q.sources:
        molecules.status(canvas, x, y, theme.ICON_INFO,
                         "No chunk shares a word with the question.",
                         theme.INFO, w)
        y += 1
    sub = Rect(x, y, w, max(0, bottom - y))
    for i, s in enumerate(q.sources):
        if y >= bottom:
            break
        _source_row(canvas, sub, y, i, s, i == source, focused)
        y += 1
    if q.truth and y + 1 < bottom:
        y += 1
        molecules.heading(canvas, x, y, "Ground truth", w)
        for t in q.truth:
            y += 1
            if y >= bottom:
                break
            hit = any(iou(t, s) >= MIN_IOU for s in q.sources)
            icon, style = (theme.ICON_OK, theme.OK) if hit \
                else (theme.ICON_ERR, theme.ERR)
            molecules.status(canvas, x, y, icon,
                             f"{short_path(t.file_path)} "
                             f"[{t.start}:{t.end}]", style, w)


def _answer(canvas: Canvas, x: int, y: int, w: int, bottom: int, run: Run,
            q: QuestionRun, spinner: str) -> int:
    """The answer block; return the next free line."""
    if not run.answering:
        return y - 1
    molecules.heading(canvas, x, y, "Answer", w)
    y += 1
    if q.state == theme.FAILED:
        molecules.status(canvas, x, y, theme.ICON_ERR, q.error or "failed",
                         theme.ERR, w)
        return y + 1
    if not q.answer:
        text = f"{spinner} Writing…" if q.state == theme.ANSWERING \
            else "Not answered yet."
        canvas.put(x, y, text, theme.ACCENT if q.state == theme.ANSWERING
                   else theme.MUTED)
        return y + 1
    room = max(3, (bottom - y) // 2)
    lines = molecules.wrap(q.answer.strip(), w)
    if len(lines) > room:  # streaming: keep the newest text visible
        lines = lines[-room:] if q.state == theme.ANSWERING \
            else lines[:room - 1] + [theme.ELLIPSIS]
    for line in lines:
        canvas.put(x, y, line, theme.BASE)
        y += 1
    if q.state == theme.ANSWERING:
        canvas.put(x + min(w - 1, len(lines[-1]) if lines else 0), y - 1,
                   theme.CURSOR, theme.ACCENT)
    elif q.answer_seconds:
        canvas.put(x, y, f"{q.answer_seconds:.1f} s", theme.MUTED)
        y += 1
    return y


def _source_row(canvas: Canvas, rect: Rect, y: int, rank: int, s: Source,
                selected: bool, focused: bool) -> None:
    mark = " " if s.found is None else (theme.ICON_OK if s.found
                                        else theme.ICON_SEP)
    score = "" if s.score is None else f"{s.score:6.2f} "
    path = short_path(s.file_path)
    text = f"{rank + 1:>2} {mark} {score}{path} [{s.start}:{s.end}]"
    if selected:
        molecules.list_row(canvas, rect, y, text, True, focused)
        return
    canvas.put(rect.x, y, molecules.truncate(text, rect.w), theme.BASE)
    if s.found:
        canvas.put(rect.x + 3, y, theme.ICON_OK, theme.OK)
    elif s.found is not None:
        canvas.put(rect.x + 3, y, theme.ICON_SEP, theme.FAINT)


def source_text(canvas: Canvas, rect: Rect, source: Optional[Source],
                text: str) -> None:
    """The selected source's text, as the model reads it."""
    title = "Source" if source is None else \
        f"Source {theme.ICON_SEP} {source.end - source.start:,} chars"
    inner = molecules.frame(canvas, rect, title, False)
    if inner.h <= 0:
        return
    if source is None:
        molecules.centered(canvas, inner, [
            ("Tab, then ↑ ↓ picks a source", theme.MUTED)])
        return
    lines: List[str] = []
    for raw in text.replace("\t", "    ").splitlines():
        lines.append(molecules.truncate(raw, inner.w))
    for i, line in enumerate(lines[:inner.h]):
        canvas.put(inner.x, inner.y + i, line, theme.BASE)


def progress(canvas: Canvas, rect: Rect, run: Run, spinner: str) -> None:
    """Searched / answered gauges, timing, recall@k so far."""
    inner = molecules.frame(canvas, rect, "Progress", False)
    if inner.h <= 0:
        return
    x, w, y = inner.x, inner.w, inner.y
    total = len(run.questions)
    gauges = [("Searched", run.searched)]
    if run.answering:
        gauges.append(("Answered", run.count(theme.DONE)))
    tight = inner.h < COMPACT_PROGRESS
    if tight:  # recall first: it is what matters on a short panel
        y = _recall_line(canvas, x, y, w, run)
    for label, value in gauges:
        molecules.labeled_value(canvas, x, y, w, label,
                                f"{value} / {total}", theme.BASE)
        molecules.gauge(canvas, x, y + 1, w, value, total)
        y += 2 if tight else 3
    if run.live:
        molecules.labeled_value(canvas, x, y, w, "Elapsed",
                                _duration(run.elapsed()), theme.BASE)
        y += 1
        mean = run.mean_answer_seconds()
        if mean is not None:
            molecules.labeled_value(canvas, x, y, w, "Per answer",
                                    f"{mean:.1f} s", theme.BASE)
            y += 1
        eta = run.eta()
        if eta is not None:
            molecules.labeled_value(canvas, x, y, w, "Left",
                                    f"≈ {_duration(eta)}", theme.BASE)
            y += 1
    if run.has_truth and not tight:
        y += 1
        molecules.heading(canvas, x, y, "Recall so far", w)
        y += 1
        for k in (k for k in REPORTED_KS if k <= run.k):
            recall = run.recall_at(k)
            text = "–" if recall is None else f"{recall:.3f}"
            molecules.labeled_value(canvas, x, y, w, f"@{k}", text,
                                    theme.BASE)
            y += 1
        y += 1
    if y >= inner.y + inner.h:
        return
    if run.error:
        molecules.status(canvas, x, y, theme.ICON_ERR, run.error, theme.ERR,
                         w)
    elif run.finished:
        molecules.status(canvas, x, y, theme.ICON_OK,
                         "Done" if run.live else "Loaded from file",
                         theme.OK, w)
    elif run.paused:
        canvas.put(x, y, "Paused after this question", theme.MUTED, limit=w)
    elif run.stage:
        canvas.put(x, y, f"{spinner} {run.stage.capitalize()}…",
                   theme.ACCENT, limit=w)


def _recall_line(canvas: Canvas, x: int, y: int, w: int, run: Run) -> int:
    """``Recall @1 0.67  @5 0.89 …`` on one line; return the next line."""
    if not run.has_truth:
        return y
    parts = []
    for k in REPORTED_KS:
        if k > run.k:
            break
        recall = run.recall_at(k)
        parts.append(f"@{k} " + ("–" if recall is None else f"{recall:.2f}"))
    canvas.put(x, y, "Recall  " + "  ".join(parts), theme.BASE, limit=w)
    return y + 2


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"
