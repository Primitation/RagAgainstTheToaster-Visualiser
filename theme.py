"""Atoms: the Quag palette and text styles (as in the Codexion viewer).

This is the only file that knows color values. Everything else asks for
a role such as ``MUTED`` or ``KEY``, or for the look of a question state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Tuple

# Water: backgrounds
BG = "#0E1620"
SURFACE = "#152230"
RAISED = "#1C2D3F"
BORDER = "#2A3F55"
# Ink: text
TEXT = "#E4F3FB"
MUTED_INK = "#93ADC2"
FAINT_INK = "#5F778D"
# Brand
QUAG = "#84D6F7"
QUAG_HI = "#ADE7FF"
BODY = "#639CBD"
GILL = "#A897D6"
# Status
OK_INK = "#7DD3A8"
WARN_INK = "#F2C46D"
ERR_INK = "#F27D7F"

ICON_OK = "✓"
ICON_WARN = "!"
ICON_ERR = "✗"
ICON_INFO = "i"
ICON_APP = "◆"
ICON_SELECT = "▌"
ICON_SEP = "·"
ICON_ARROW = "→"
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
CURSOR = "▏"
ELLIPSIS = "…"


def _truecolor() -> bool:
    if os.environ.get("QUAG_FORCE_256") == "1":
        return False
    return os.environ.get("COLORTERM", "") in ("truecolor", "24bit")


TRUECOLOR = _truecolor()


def _rgb(hex_color: str) -> Tuple[int, int, int]:
    value = int(hex_color.lstrip("#"), 16)
    return value >> 16, (value >> 8) & 0xFF, value & 0xFF


def _nearest_256(hex_color: str) -> int:
    """Closest xterm-256 color (6x6x6 cube or gray ramp)."""
    r, g, b = _rgb(hex_color)
    steps = [0, 95, 135, 175, 215, 255]

    def cube(v: int) -> int:
        return min(range(6), key=lambda i: abs(steps[i] - v))

    ci = (cube(r), cube(g), cube(b))
    cube_rgb = tuple(steps[i] for i in ci)
    gray_i = min(23, max(0, round(((r + g + b) / 3 - 8) / 10)))
    gray = 8 + gray_i * 10

    def dist(c: Tuple[int, ...]) -> int:
        return sum((a - b) ** 2 for a, b in zip(c, (r, g, b)))

    if dist((gray, gray, gray)) < dist(cube_rgb):
        return 232 + gray_i
    return 16 + 36 * ci[0] + 6 * ci[1] + ci[2]


def _color(hex_color: str, layer: int) -> str:
    if TRUECOLOR:
        r, g, b = _rgb(hex_color)
        return f"{layer};2;{r};{g};{b}"
    return f"{layer};5;{_nearest_256(hex_color)}"


@dataclass(frozen=True)
class Style:
    """Foreground, background and the two allowed modifiers."""

    fg: str = TEXT
    bg: str = BG
    bold: bool = False
    underline: bool = False

    def on(self, bg: str) -> Style:
        """The same style on another background."""
        return replace(self, bg=bg)

    def sgr(self) -> str:
        """ANSI escape sequence that switches to this style."""
        parts = ["0", _color(self.fg, 38), _color(self.bg, 48)]
        if self.bold:
            parts.append("1")
        if self.underline:
            parts.append("4")
        return "\x1b[" + ";".join(parts) + "m"


# Roles. Pages and elements use these, never hex values.
BASE = Style()
MUTED = Style(MUTED_INK)
FAINT = Style(FAINT_INK)
APP_TITLE = Style(QUAG, bold=True)
TITLE_FOCUSED = Style(QUAG, bold=True)
TITLE = Style(MUTED_INK)
BORDER_FOCUSED = Style(QUAG)
BORDER_LINE = Style(BORDER)
HEADING = Style(BODY, bold=True)
ACCENT = Style(QUAG)
TAG = Style(GILL)
SELECTED_FOCUSED = Style(QUAG_HI, RAISED, bold=True)
SELECTED = Style(TEXT, SURFACE)
KEY = Style(GILL, SURFACE, bold=True)
HINT = Style(MUTED_INK, SURFACE)
HINT_SEP = Style(FAINT_INK, SURFACE)
BAR = Style(TEXT, SURFACE)
GAUGE_FILL = Style(QUAG, SURFACE)
OK = Style(OK_INK)
WARN = Style(WARN_INK)
ERR = Style(ERR_INK)
INFO = Style(BODY)
POPUP = Style(TEXT, RAISED)
POPUP_BORDER = Style(QUAG, RAISED)
TAB_ACTIVE = Style(QUAG, bold=True, underline=True)
TAB = Style(MUTED_INK)

# Chunks drawn over file text: neighbours alternate between two quiet
# backgrounds so boundaries show without lines; the selected one is
# raised, and its gutter mark is the accent.
CHUNK_EVEN = Style(TEXT, BG)
CHUNK_ODD = Style(TEXT, SURFACE)
CHUNK_SELECTED = Style(QUAG_HI, RAISED)
CHUNK_GUTTER = Style(FAINT_INK)
CHUNK_GUTTER_SELECTED = Style(QUAG, RAISED, bold=True)
UNCHUNKED = Style(FAINT_INK)  # whitespace no chunk covers

# Kinds of chunk, used in lists and stats (chart series order).
KIND_STYLES = {"code": Style(QUAG), "docs": Style(GILL)}

# One look per question state, used everywhere: a glyph and a style.
PENDING, SEARCHING, ANSWERING, DONE, FAILED = (
    "pending", "searching", "answering", "done", "failed")
STATE_GLYPHS = {PENDING: "○", SEARCHING: "◌", ANSWERING: "◐", DONE: "●",
                FAILED: ICON_ERR}
STATE_STYLES = {PENDING: MUTED, SEARCHING: INFO,
                ANSWERING: Style(GILL, bold=True), DONE: BASE, FAILED: ERR}
