"""The viewer: four pages (Chunks, Stats, Lab, Run), one keymap each,
the layout and the play loop (built like the Codexion viewer).

Layout (≥ 120 columns; narrower terminals stack or drop zones)::

    ◆ RAG viewer · lora.md               1 Chunks  2 Stats  3 Lab  4 Run
    ╭ Files ─────╮╭ lora.md ─────────────────────────╮╭ Chunk ──────╮
    │ nav        ││ content                          ││ inspector   │
    ╰────────────╯╰──────────────────────────────────╯╰─────────────╯
    ↑ ↓ Move · PgUp PgDn File · [ ] Chunk · - + Size · …   ✓ status

``Viewer`` holds every page's state and has no terminal access, so it is
tested without one; ``run_viewer`` connects it to the terminal.
"""

from __future__ import annotations

import sys
import time as clock
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import chunk_views
import keymap as k
import molecules
import overlays
import run_views
import stats as stats_model
import stats_views
import theme
from canvas import Canvas, Rect
from keymap import Binding, Keymap
from models import FileView, QuestionRun, Source, Step
from runs import Run

FRAME_SECONDS = 0.08        # one tick of the clock (spinner frame)
LAB_STEP_SECONDS = 0.6      # one Lab step per this while playing
STATUS_SECONDS = 4.0        # how long a status message stays
SIZE_STEP = 250             # - + change --max_chunk_size by this
SIZE_MIN, SIZE_MAX = 250, 2000
NAV_MIN, NAV_MAX, NAV_SHARE = 30, 44, 0.26
SIDE_MIN, SIDE_MAX, SIDE_SHARE = 30, 40, 0.24
WIDE, MEDIUM = 120, 80      # breakpoints (STRUCTURE.md §7.5)
TOO_SMALL = (60, 20)
INSPECTOR_UNDER = 12        # inspector height when it goes under
PROGRESS_HEIGHT = 18        # Run page: progress above the source text

TABS = ("Chunks", "Stats", "Lab", "Run")
CHUNKS, STATS, LAB, RUN = range(len(TABS))

_COMMON = [
    Binding(("1", "2", "3", "4"), "tab", "Pages",
            "Switch page: 1 Chunks, 2 Stats, 3 Lab, 4 Run"),
    Binding((k.TAB,), "focus", "Focus",
            "Move focus between the list and the content"),
    Binding(("?",), "help", "Help", "Show every key of this page"),
    Binding((k.CTRL_K,), "palette", "Commands", "Open the command palette"),
    Binding(("q", k.ESC), "quit", "Quit", "Close what is open, then quit"),
]

KEYMAPS = {
    CHUNKS: Keymap([
        Binding((k.UP, k.DOWN), "move", "Move",
                "Select a file (list) or a chunk (text)"),
        Binding((k.PGUP, k.PGDN), "file", "File", "Previous / next file"),
        Binding(("[", "]"), "chunk", "Chunk", "Previous / next chunk"),
        Binding((k.ENTER,), "open", "Open",
                "Open the selected file and focus its text"),
        Binding(("-", "+"), "size", "Size",
                "Smaller / larger --max_chunk_size (re-chunks the file)"),
        Binding(("/",), "filter", "Filter", "Filter the files by name"),
        Binding(("l",), "lab", "Trace",
                "Trace how this file is chunked, step by step (Lab)"),
        Binding((k.HOME, k.END), "ends", "Ends",
                "First / last chunk (or file)", hint=False),
    ] + _COMMON),
    STATS: Keymap([
        Binding(("r",), "refresh", "Recompute",
                "Recompute with the current --max_chunk_size"),
    ] + _COMMON),
    LAB: Keymap([
        Binding((k.LEFT, k.RIGHT), "step", "Step", "Previous / next step"),
        Binding((k.SPACE,), "play", "Play", "Play or pause the steps"),
        Binding((k.UP, k.DOWN), "move", "Select",
                "Select a step (list) or scroll the text"),
        Binding((k.HOME, k.END), "ends", "Ends", "First / last step"),
        Binding(("-", "+"), "size", "Size",
                "Smaller / larger --max_chunk_size (traces again)"),
    ] + _COMMON),
    RUN: Keymap([
        Binding((k.UP, k.DOWN), "move", "Move",
                "Select a question (list) or a source (question)"),
        Binding((k.PGUP, k.PGDN), "question", "Question",
                "Previous / next question"),
        Binding((k.ENTER,), "open", "Open source",
                "Open the selected source in the Chunks page"),
        Binding((k.SPACE,), "pause", "Pause",
                "Pause or resume a live run (after the current answer)"),
        Binding(("m",), "misses", "Misses",
                "Show only questions with a ground-truth source missed"),
    ] + _COMMON),
}

# Palette entries run one fixed direction for two-way actions.
_PALETTE_KEYS = {"move": k.DOWN, "file": k.PGDN, "chunk": "]",
                 "size": "+", "step": k.RIGHT, "ends": k.END,
                 "question": k.PGDN, "tab": ""}
_OVERLAYS = ("help", "palette", "filter")


@dataclass
class Services:
    """What the viewer needs from the project (``bridge`` in real use,
    fakes in tests)."""

    open_file: Callable[[str, str, int], FileView]
    trace: Callable[[FileView], List[Step]]
    word_count: Callable[[str], int]
    read_range: Callable[[Source], str]
    start_stats: Callable[[int], stats_model.CorpusStats]
    pause_run: Callable[[Run], None] = lambda run: None


@dataclass(frozen=True)
class Zones:
    """Where the page's elements go; empty rects are hidden zones."""

    header: Rect
    nav: Rect
    content: Rect
    inspector: Rect
    hints: Rect

    @classmethod
    def compute(cls, width: int, height: int, focus: int) -> Zones:
        body = Rect(0, 1, width, height - 2)
        header, hints = Rect(0, 0, width, 1), Rect(0, height - 1, width, 1)
        none = Rect(0, 0, 0, 0)
        if width >= WIDE:
            nav_w = _clamp(int(width * NAV_SHARE), NAV_MIN, NAV_MAX)
            side_w = _clamp(int(width * SIDE_SHARE), SIDE_MIN, SIDE_MAX)
            return cls(header, Rect(0, body.y, nav_w, body.h),
                       Rect(nav_w, body.y, width - nav_w - side_w, body.h),
                       Rect(width - side_w, body.y, side_w, body.h), hints)
        under = min(INSPECTOR_UNDER, body.h // 3)
        if width >= MEDIUM:
            nav_w = _clamp(int(width * NAV_SHARE), NAV_MIN - 6, NAV_MAX)
            return cls(header, Rect(0, body.y, nav_w, body.h),
                       Rect(nav_w, body.y, width - nav_w, body.h - under),
                       Rect(nav_w, body.y + body.h - under, width - nav_w,
                            under), hints)
        # Narrow: only the focused zone, the inspector under the content.
        if focus == 0:
            return cls(header, body, none, none, hints)
        return cls(header, none, Rect(0, body.y, width, body.h - under),
                   Rect(0, body.y + body.h - under, width, under), hints)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


@dataclass
class ChunksState:
    files: List[Tuple[str, str]]
    query: str = ""
    file: int = 0
    view: Optional[FileView] = None
    chunk: int = 0
    scroll: int = 0
    words: Dict[Tuple[str, int, int], int] = field(default_factory=dict)

    @property
    def shown(self) -> List[Tuple[str, str]]:
        q = self.query.lower()
        return [f for f in self.files if q in f[0].lower()] if q \
            else self.files


@dataclass
class LabState:
    view: Optional[FileView] = None
    steps: List[Step] = field(default_factory=list)
    step: int = 0
    scroll: int = 0
    playing: bool = False
    last_step: float = 0.0


@dataclass
class RunState:
    run: Optional[Run] = None
    question: int = 0          # index in the shown list
    source: int = 0
    misses_only: bool = False
    texts: Dict[Source, str] = field(default_factory=dict)

    def shown(self) -> List[int]:
        if self.run is None:
            return []
        indexes = range(len(self.run.questions))
        if not self.misses_only:
            return list(indexes)
        k = min(5, self.run.k)
        return [i for i in indexes
                if (self.run.questions[i].truth_found(k) or 0) < 1
                and self.run.questions[i].truth]


class Viewer:
    """Every page's state, key handling and drawing (no terminal)."""

    def __init__(self, services: Services, files: List[Tuple[str, str]],
                 root: str, max_size: int, run: Optional[Run] = None,
                 start_tab: int = CHUNKS) -> None:
        self.services = services
        self.root = root
        self.max_size = max_size
        self.tab = start_tab
        self.focus = [0, 0, 0, 0]          # per page: 0 nav, 1 content
        self.chunks = ChunksState(files)
        self.lab = LabState()
        self.runs = RunState(run)
        self.stats: Optional[stats_model.CorpusStats] = None
        self.overlay: Optional[str] = None
        self.query = ""
        self.pick = 0
        self.status: Tuple[str, theme.Style, float] = ("", theme.HINT, 0.0)
        self._actions: Dict[str, Callable[[str], None]] = {
            "tab": self._tab, "focus": self._focus, "move": self._move,
            "file": self._file, "chunk": self._chunk, "open": self._open,
            "size": self._size, "lab": self._to_lab, "ends": self._ends,
            "refresh": self._refresh, "step": self._step,
            "play": self._play, "question": self._question,
            "pause": self._pause, "misses": self._misses,
        }
        if files and start_tab == CHUNKS:
            self._open_selected()

    # -------------------------------------------------------------- keys
    @property
    def keymap(self) -> Keymap:
        return KEYMAPS[self.tab]

    def handle(self, key: str) -> bool:
        """Apply one key; return False to quit."""
        if self.overlay == "palette":
            return self._palette_key(key)
        if self.overlay == "filter":
            self._filter_key(key)
            return True
        if self.overlay is not None:
            self.overlay = None
            return True
        binding = self.keymap.find(key)
        return True if binding is None else self.run(binding.action, key)

    def run(self, action: str, key: str) -> bool:
        if action == "quit":
            if self.tab == CHUNKS and self.chunks.query:
                self.chunks.query = ""  # Esc clears the filter first
                return True
            return False
        if action in ("help", "palette"):
            self.overlay, self.query, self.pick = action, "", 0
            return True
        if action == "filter":
            self.overlay = "filter"
            self.focus[CHUNKS] = 0
            return True
        self._actions[action](key)
        return True

    def say(self, text: str, style: theme.Style = theme.HINT) -> None:
        """A status message on the right of the bottom bar."""
        self.status = (text, style, clock.monotonic())

    def _tab(self, key: str) -> None:
        target = int(key) - 1 if key.isdigit() else (self.tab + 1) % 4
        self.tab = target
        if target == STATS and self.stats is None:
            self._refresh("")
        if target == LAB:
            self._prepare_lab()
        if target == CHUNKS and self.chunks.view is None:
            self._open_selected()

    def _focus(self, _key: str) -> None:
        if self.tab != STATS:
            self.focus[self.tab] ^= 1

    def _move(self, key: str) -> None:
        step = 1 if key == k.DOWN else -1
        focus = self.focus[self.tab]
        if self.tab == CHUNKS:
            if focus == 0:
                self._select_file(self.chunks.file + step, open_it=False)
            else:
                self._select_chunk(self.chunks.chunk + step)
        elif self.tab == LAB:
            if focus == 0:
                self._select_step(self.lab.step + step)
            else:
                self.lab.scroll = max(0, self.lab.scroll + step)
        elif self.tab == RUN:
            if focus == 0:
                self._select_question(self.runs.question + step)
            else:
                q = self._question_obj()
                count = len(q.sources) if q else 0
                self.runs.source = _clamp(self.runs.source + step, 0,
                                          max(0, count - 1))

    # Chunks ------------------------------------------------------------
    def _select_file(self, index: int, open_it: bool = True) -> None:
        shown = self.chunks.shown
        if not shown:
            return
        self.chunks.file = _clamp(index, 0, len(shown) - 1)
        if open_it:
            self._open_selected()

    def _open_selected(self) -> None:
        shown = self.chunks.shown
        if not shown:
            return
        path, kind = shown[self.chunks.file]
        try:
            self.chunks.view = self.services.open_file(path, kind,
                                                       self.max_size)
        except Exception as exc:
            self.say(f"{theme.ICON_ERR} {exc}", theme.ERR)
            return
        self.chunks.chunk, self.chunks.scroll = 0, 0

    def _file(self, key: str) -> None:
        self._select_file(self.chunks.file + (1 if key == k.PGDN else -1))

    def _select_chunk(self, index: int) -> None:
        view = self.chunks.view
        if view is not None and view.chunks:
            self.chunks.chunk = _clamp(index, 0, len(view.chunks) - 1)

    def _chunk(self, key: str) -> None:
        self.focus[CHUNKS] = 1
        self._select_chunk(self.chunks.chunk + (1 if key == "]" else -1))

    def _open(self, _key: str) -> None:
        if self.tab == RUN:
            self._open_source()
            return
        self._open_selected()
        self.focus[CHUNKS] = 1

    def _ends(self, key: str) -> None:
        last = key == k.END
        if self.tab == LAB:
            self._select_step(len(self.lab.steps) - 1 if last else 0)
        elif self.focus[CHUNKS] == 0:
            self._select_file(len(self.chunks.shown) - 1 if last else 0)
        elif self.chunks.view is not None:
            self._select_chunk(len(self.chunks.view.chunks) - 1
                               if last else 0)

    def _size(self, key: str) -> None:
        step = SIZE_STEP if key == "+" else -SIZE_STEP
        new = _clamp(self.max_size + step, SIZE_MIN, SIZE_MAX)
        if new == self.max_size:
            self.say(f"--max_chunk_size stays within {SIZE_MIN}–{SIZE_MAX}")
            return
        self.max_size = new
        view = self.chunks.view
        offset = view.chunks[self.chunks.chunk].start \
            if view is not None and view.chunks else 0
        self._open_selected()
        if self.chunks.view is not None:
            self.chunks.chunk = self.chunks.view.chunk_at(offset)
        if self.tab == LAB:
            self.lab.view = None
            self._prepare_lab()
        n = len(self.chunks.view.chunks) if self.chunks.view else 0
        self.say(f"max_chunk_size {new} {theme.ICON_SEP} {n} chunks")

    def _filter_key(self, key: str) -> None:
        if key == k.ESC:
            self.chunks.query = ""
            self.overlay = None
        elif key == k.ENTER:
            self.overlay = None
            self._open_selected()
        elif key == k.BACKSPACE:
            self.chunks.query = self.chunks.query[:-1]
        elif key in (k.UP, k.DOWN):
            self._move(key)
            return
        elif len(key) == 1 and key.isprintable():
            self.chunks.query += key
        self.chunks.file = 0

    def _to_lab(self, _key: str) -> None:
        self.lab.view = None
        self.tab = LAB
        self._prepare_lab()

    # Stats -------------------------------------------------------------
    def _refresh(self, _key: str) -> None:
        self.stats = self.services.start_stats(self.max_size)

    # Lab ---------------------------------------------------------------
    def _prepare_lab(self) -> None:
        """Trace the file open in Chunks (again if it changed)."""
        if self.chunks.view is None:
            self._open_selected()
        view = self.chunks.view
        if view is None:
            return
        same = self.lab.view is not None and self.lab.view.path == view.path \
            and self.lab.view.max_size == view.max_size
        if same:
            return
        try:
            self.lab.steps = self.services.trace(view)
        except Exception as exc:
            self.say(f"{theme.ICON_ERR} trace failed: {exc}", theme.ERR)
            self.lab.steps = []
        self.lab.view, self.lab.step, self.lab.scroll = view, 0, 0
        self.lab.playing = False

    def _select_step(self, index: int) -> None:
        if self.lab.steps:
            self.lab.step = _clamp(index, 0, len(self.lab.steps) - 1)

    def _step(self, key: str) -> None:
        self.lab.playing = False
        self._select_step(self.lab.step + (1 if key == k.RIGHT else -1))

    def _play(self, _key: str) -> None:
        if self.lab.step >= len(self.lab.steps) - 1:
            self.lab.step = 0
        self.lab.playing = not self.lab.playing
        self.lab.last_step = clock.monotonic()

    # Run ---------------------------------------------------------------
    def _question_obj(self) -> Optional[QuestionRun]:
        shown = self.runs.shown()
        if self.runs.run is None or not shown:
            return None
        index = shown[_clamp(self.runs.question, 0, len(shown) - 1)]
        return self.runs.run.questions[index]

    def _select_question(self, index: int) -> None:
        shown = self.runs.shown()
        if shown:
            self.runs.question = _clamp(index, 0, len(shown) - 1)
            self.runs.source = 0

    def _question(self, key: str) -> None:
        self._select_question(self.runs.question
                              + (1 if key == k.PGDN else -1))

    def _pause(self, _key: str) -> None:
        run = self.runs.run
        if run is None or not run.live or run.finished:
            self.say("Only a live run can pause")
            return
        run.paused = not run.paused
        self.say("Pausing after this answer" if run.paused else "Resumed")

    def _misses(self, _key: str) -> None:
        if self.runs.run is None or not self.runs.run.has_truth:
            self.say("Misses need a ground-truth file (--truth)")
            return
        self.runs.misses_only = not self.runs.misses_only
        self.runs.question = 0

    def _open_source(self) -> None:
        q = self._question_obj()
        if q is None or not q.sources:
            return
        source = q.sources[min(self.runs.source, len(q.sources) - 1)]
        self.chunks.query = ""
        paths = [p for p, _ in self.chunks.files]
        if source.file_path not in paths:
            self.say(f"{theme.ICON_ERR} {source.file_path} is not in the "
                     "corpus", theme.ERR)
            return
        self.chunks.file = paths.index(source.file_path)
        self._open_selected()
        if self.chunks.view is not None:
            self.chunks.chunk = self.chunks.view.chunk_at(source.start)
        self.tab, self.focus[CHUNKS] = CHUNKS, 1

    # Palette -----------------------------------------------------------
    def matches(self) -> List[Binding]:
        q = self.query.lower()
        return [b for b in self.keymap.commands()
                if b.action not in ("help", "palette")
                and (q in b.help.lower() or q in b.label.lower())]

    def _palette_key(self, key: str) -> bool:
        found = self.matches()
        if key == k.ESC:
            self.overlay = None
        elif key == k.UP:
            self.pick = max(0, self.pick - 1)
        elif key == k.DOWN:
            self.pick = min(max(0, len(found) - 1), self.pick + 1)
        elif key == k.BACKSPACE:
            self.query, self.pick = self.query[:-1], 0
        elif key == k.ENTER:
            self.overlay = None
            if found:
                action = found[self.pick].action
                return self.run(action, _PALETTE_KEYS.get(action, ""))
        elif len(key) == 1 and key.isprintable():
            self.query, self.pick = self.query + key, 0
        return True

    # -------------------------------------------------------------- time
    def tick(self, now: float) -> bool:
        """Advance what moves by itself; return True if a redraw is due."""
        moving = False
        if self.lab.playing and now - self.lab.last_step >= LAB_STEP_SECONDS:
            self.lab.last_step = now
            if self.lab.step < len(self.lab.steps) - 1:
                self.lab.step += 1
            else:
                self.lab.playing = False
            moving = True
        run = self.runs.run
        if run is not None and not run.finished:
            moving = True
        if self.stats is not None and not self.stats.finished:
            moving = True
        if self.status[0] and now - self.status[2] > STATUS_SECONDS:
            self.status = ("", theme.HINT, 0.0)
            moving = True
        return moving or self.lab.playing

    # -------------------------------------------------------------- draw
    def draw(self, width: int, height: int, now: float) -> Canvas:
        canvas = Canvas(width, height)
        spinner = theme.SPINNER[int(now / FRAME_SECONDS)
                                % len(theme.SPINNER)]
        if (width, height) < TOO_SMALL or width < TOO_SMALL[0] \
                or height < TOO_SMALL[1]:
            molecules.centered(canvas, Rect(0, 0, width, height), [
                ("Window too small", theme.HEADING),
                (f"needs {TOO_SMALL[0]}×{TOO_SMALL[1]}", theme.MUTED)])
            return canvas
        zones = Zones.compute(width, height, self.focus[self.tab])
        self._header(canvas, zones.header)
        if self.tab == CHUNKS:
            self._draw_chunks(canvas, zones)
        elif self.tab == STATS:
            self._draw_stats(canvas, Rect(0, 1, width, height - 2), spinner)
        elif self.tab == LAB:
            self._draw_lab(canvas, zones, spinner)
        else:
            self._draw_run(canvas, zones, spinner)
        text, style, _ = self.status
        molecules.key_hints(canvas, zones.hints, self.keymap.hints(), text,
                            style)
        screen = Rect(0, 0, width, height)
        if self.overlay == "help":
            overlays.help_overlay(canvas, screen, TABS[self.tab],
                                  self.keymap.commands())
        elif self.overlay == "palette":
            overlays.palette_overlay(canvas, screen, self.query,
                                     self.matches(), self.pick)
        return canvas

    def _header(self, canvas: Canvas, rect: Rect) -> None:
        molecules.unclip(canvas)
        canvas.fill(rect, theme.BASE)
        x = rect.x + 1 + canvas.put(rect.x + 1, rect.y,
                                    f"{theme.ICON_APP} RAG viewer",
                                    theme.APP_TITLE)
        tabs_w = molecules.tabs_width(TABS)
        where = self._location()
        if where:
            canvas.put(x, rect.y, molecules.truncate(
                f" {theme.ICON_SEP} {where}", rect.w - x - tabs_w - 3),
                theme.MUTED)
        molecules.tabs(canvas, rect.x + rect.w - tabs_w - 1, rect.y, TABS,
                       self.tab)

    def _location(self) -> str:
        if self.tab in (CHUNKS, LAB):
            view = self.chunks.view if self.tab == CHUNKS else self.lab.view
            if view is not None:
                return view.path[len(self.root):].lstrip("/") \
                    if view.path.startswith(self.root) else view.path
        if self.tab == RUN and self.runs.run is not None:
            return self.runs.run.title
        if self.tab == STATS:
            return f"max_chunk_size {self.max_size}"
        return ""

    def _draw_chunks(self, canvas: Canvas, zones: Zones) -> None:
        c, focus = self.chunks, self.focus[CHUNKS]
        chunk_views.file_list(canvas, zones.nav, c.shown, c.file,
                              focus == 0, c.query, self.root)
        view = c.view
        if view is None:
            inner = molecules.frame(canvas, zones.content, "File", False)
            molecules.centered(canvas, inner, [
                ("No file open.", theme.MUTED),
                ("Enter opens the selected file", theme.ACCENT)])
        else:
            name = view.path.rsplit("/", 1)[-1]
            note = f"{len(view.chunks)} chunks {theme.ICON_SEP} " \
                f"max {view.max_size}"
            c.scroll = chunk_views.file_text(
                canvas, zones.content, name, view.text, view.chunks,
                c.chunk, c.scroll, focus == 1, note=note)
        words = None
        if view is not None and view.chunks:
            chunk = view.chunks[c.chunk]
            key = (view.path, chunk.start, chunk.end)
            if key not in c.words:
                c.words[key] = self.services.word_count(
                    view.text[chunk.start:chunk.end])
            words = c.words[key]
        chunk_views.chunk_inspector(canvas, zones.inspector, view, c.chunk,
                                    words)
        if self.overlay == "filter":
            rect = overlays.popup_rect(Rect(0, 0, canvas.width,
                                            canvas.height), 50, 5)
            inner = molecules.frame(canvas, rect, "Filter files", True,
                                    popup=True)
            overlays.input_line(canvas, inner, c.query)

    def _draw_stats(self, canvas: Canvas, body: Rect, spinner: str) -> None:
        s = self.stats
        if s is None:
            self._refresh("")
            s = self.stats
        if stats_views.loading(canvas, body, s, spinner) or s is None:
            return
        top_h = max(12, body.h * 3 // 5)
        third = body.w // 3
        stats_views.totals(canvas, Rect(body.x, body.y, third, top_h), s)
        stats_views.histogram(canvas, Rect(body.x + third, body.y, third,
                                           top_h), s, "code")
        stats_views.histogram(canvas, Rect(body.x + 2 * third, body.y,
                                           body.w - 2 * third, top_h), s,
                              "docs")
        bottom = Rect(body.x, body.y + top_h, body.w, body.h - top_h)
        half = bottom.w * 3 // 5
        stats_views.top_files(canvas, Rect(bottom.x, bottom.y, half,
                                           bottom.h), s, self.root)
        stats_views.compared(canvas, Rect(bottom.x + half, bottom.y,
                                          bottom.w - half, bottom.h), s)

    def _draw_lab(self, canvas: Canvas, zones: Zones, spinner: str) -> None:
        lab, focus = self.lab, self.focus[LAB]
        if lab.view is None:
            self._prepare_lab()
        if lab.view is None or not lab.steps:
            inner = molecules.frame(canvas, zones.content, "Lab", True)
            molecules.centered(canvas, inner, [
                ("Nothing to trace.", theme.MUTED),
                ("Open a file in Chunks (1), then l", theme.ACCENT)])
            return
        chunk_views.step_list(canvas, zones.nav, lab.steps, lab.step,
                              focus == 0)
        step = lab.steps[lab.step]
        name = lab.view.path.rsplit("/", 1)[-1]
        scroll = lab.scroll if focus == 1 else -1
        used = chunk_views.file_text(
            canvas, zones.content, f"{name} {theme.ICON_SEP} {step.title}",
            lab.view.text, step.spans, -1, max(0, scroll), focus == 1,
            focus=step.focus if focus == 0 else None,
            note=f"{len(step.spans)} pieces")
        lab.scroll = used
        chunk_views.step_inspector(canvas, zones.inspector, lab.steps,
                                   lab.step, lab.playing, spinner)

    def _draw_run(self, canvas: Canvas, zones: Zones, spinner: str) -> None:
        r, focus = self.runs, self.focus[RUN]
        run = r.run
        if run is None:
            inner = molecules.frame(canvas, zones.content, "Run", True)
            molecules.centered(canvas, inner, [
                ("No run loaded.", theme.MUTED),
                ("Start with --dataset FILE (live) or --results FILE",
                 theme.ACCENT)])
            return
        shown = r.shown()
        r.question = _clamp(r.question, 0, max(0, len(shown) - 1))
        run_views.question_list(canvas, zones.nav, run, shown, r.question,
                                focus == 0, spinner, min(5, run.k),
                                r.misses_only)
        q = self._question_obj()
        run_views.question_detail(canvas, zones.content, run, q, r.source
                                  if focus == 1 else -1, focus == 1, spinner)
        source = None
        if q is not None and q.sources and focus == 1:
            source = q.sources[min(r.source, len(q.sources) - 1)]
            if source not in r.texts:
                r.texts[source] = self.services.read_range(source)
        side = zones.inspector
        if side.w <= 0:
            return
        if side.h >= PROGRESS_HEIGHT + 6:
            prog = Rect(side.x, side.y, side.w, PROGRESS_HEIGHT)
            rest = Rect(side.x, side.y + PROGRESS_HEIGHT, side.w,
                        side.h - PROGRESS_HEIGHT)
        else:
            half = side.w // 2
            prog = Rect(side.x, side.y, half, side.h)
            rest = Rect(side.x + half, side.y, side.w - half, side.h)
        run_views.progress(canvas, prog, run, spinner)
        run_views.source_text(canvas, rest, source,
                              r.texts.get(source, "") if source else "")


def run_viewer(viewer: Viewer) -> int:
    """Open the interactive viewer; return the process exit code."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Error: the viewer needs an interactive terminal "
              "(use --summary otherwise)", file=sys.stderr)
        return 1
    from term import terminal

    try:
        with terminal() as term:
            shown = None
            dirty = True
            while True:
                size = term.size()
                now = clock.monotonic()
                if dirty or size != shown:
                    frame = viewer.draw(size[0], size[1], now)
                    term.write(frame.render())
                    shown, dirty = size, False
                keys = term.read_keys(FRAME_SECONDS)
                for key in keys:
                    if not viewer.handle(key):
                        return 0
                dirty = bool(keys) or viewer.tick(clock.monotonic())
    except KeyboardInterrupt:
        return 0
