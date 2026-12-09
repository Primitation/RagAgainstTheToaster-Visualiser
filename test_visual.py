"""Tests for the RAG viewer: drawing parts, runs, keys and the bridge.

Run from the RAG project root::

    uv run python -m unittest discover -s visual

No terminal and no model needed: runs use a fake searcher and answerer.
The bridge tests use the real project and skip when the corpus is absent.
"""

from __future__ import annotations

import time
import unittest
from pathlib import Path
from typing import Callable, List

import keymap as k
import molecules
import runs
import stats as stats_model
import theme
from canvas import Canvas, Rect
from chunk_views import file_text, line_offsets
from models import Chunk, FileView, Source, Step, iou
from page import (CHUNKS, LAB, RUN, STATS, KEYMAPS, SIZE_MAX, Services,
                  Viewer)
from term import parse_keys

TEXT = "".join(f"line {i}\n" for i in range(40))
CHUNKS_40 = [Chunk(0, 70, ("a",)), Chunk(70, 200, ("b",)),
             Chunk(200, len(TEXT), ("c",))]
FILES = [("data/raw/p/a.py", "code"), ("data/raw/p/docs/b.md", "docs")]


def fake_open(path: str, kind: str, size: int) -> FileView:
    return FileView(path, kind, TEXT, list(CHUNKS_40), size)


def fake_trace(view: FileView) -> List[Step]:
    return [Step("read", "read it", (), (0, len(view.text))),
            Step("result", "done", tuple(view.chunks))]


def services() -> Services:
    def start_stats(size: int) -> stats_model.CorpusStats:
        out = stats_model.CorpusStats(size)
        stats_model.compute(FILES, fake_open, size, out, compare=False)
        return out
    return Services(fake_open, fake_trace, lambda text: len(text.split()),
                    lambda s: "source text", start_stats)


def finished_run() -> runs.Run:
    truth = [Source("data/raw/p/a.py", 0, 70)]
    rows = [("q1", "Where is a?", [Source("data/raw/p/a.py", 0, 70)],
             "In a."),
            ("q2", "Where is b?", [Source("data/raw/p/docs/b.md", 0, 9)],
             "Nowhere.")]
    return runs.from_results("results.json", 10, rows,
                             {"q1": (truth, "ref"), "q2": (truth, "ref")})


class PartsTest(unittest.TestCase):
    def test_iou(self) -> None:
        a = Source("f", 0, 100)
        self.assertEqual(iou(a, Source("f", 0, 100)), 1.0)
        self.assertAlmostEqual(iou(a, Source("f", 50, 150)), 50 / 150)
        self.assertEqual(iou(a, Source("g", 0, 100)), 0.0)

    def test_wrap_and_truncate(self) -> None:
        self.assertEqual(molecules.wrap("aa bb cc", 5), ["aa bb", "cc"])
        self.assertEqual(molecules.wrap("abcdefgh", 3), ["abc", "def", "gh"])
        self.assertEqual(molecules.truncate("abcdef", 4), "abc…")
        self.assertEqual(molecules.truncate("abc", 4), "abc")

    def test_scroll_window(self) -> None:
        self.assertEqual(molecules.scroll_window(0, 5, 10), 0)
        self.assertEqual(molecules.scroll_window(50, 100, 10), 45)
        self.assertEqual(molecules.scroll_window(99, 100, 10), 90)

    def test_line_offsets(self) -> None:
        self.assertEqual(line_offsets("a\nbc\n"), [0, 2, 5])
        self.assertEqual(line_offsets("a\nb"), [0, 2, 3])

    def test_page_keys(self) -> None:
        self.assertEqual(parse_keys("\x1b[5~\x1b[6~"), [k.PGUP, k.PGDN])

    def test_file_text_marks_chunks_and_stays_inside(self) -> None:
        canvas = Canvas(40, 12)
        file_text(canvas, Rect(0, 0, 40, 12), "f", TEXT, CHUNKS_40, 1, 0,
                  True)
        lines = canvas.text().split("\n")
        self.assertTrue(lines[-1].startswith("╰") and lines[-1].endswith("╯"))
        # chunk 2 starts on line 10 (offset 70): its number is in the gutter
        self.assertTrue(any(line[2:6].strip() == "2" for line in lines))
        # the text starts after the frame (2) and the gutter (6)
        self.assertEqual(canvas.styles[3][8], theme.CHUNK_SELECTED)

    def test_frame_clips_content(self) -> None:
        canvas = Canvas(20, 5)
        inner = molecules.frame(canvas, Rect(0, 0, 20, 5), "t", False)
        for y in range(inner.y, inner.y + 10):
            canvas.put(inner.x, y, "x" * 40, theme.BASE)
        lines = canvas.text().split("\n")
        self.assertEqual(lines[-1], "╰" + "─" * 18 + "╯")
        self.assertTrue(all(line.endswith("│") for line in lines[1:-1]))


class FakeSearcher:
    def search(self, question: str, k: int) -> List[Source]:
        return [Source("f.py", 0, 10, 1.0)] if "f" in question else []


class FakeAnswerer:
    device = "cpu"

    def answer(self, question: str, sources: List[Source],
               on_text: Callable[[str], None]) -> str:
        if "boom" in question:
            raise RuntimeError("out of memory")
        for text in ("It", "It is", "It is f."):
            on_text(text)
        return "It is f."


class RunTest(unittest.TestCase):
    def test_live_run(self) -> None:
        rows = [("1", "find f", [Source("f.py", 0, 10)], ""),
                ("2", "boom f", [], ""), ("3", "nothing", [], "")]
        run = runs.from_dataset("d.json", rows, 5, answering=True)
        runs.work(run, FakeSearcher(), FakeAnswerer)
        self.assertTrue(run.finished)
        self.assertEqual(run.searched, 3)
        first, boom, nothing = run.questions
        self.assertEqual((first.state, first.answer), (theme.DONE,
                                                       "It is f."))
        self.assertTrue(first.sources[0].found)
        self.assertEqual((boom.state, boom.error),
                         (theme.FAILED, "out of memory"))
        self.assertEqual(nothing.sources, [])
        self.assertEqual(run.recall_at(1), 1.0)

    def test_search_only(self) -> None:
        run = runs.from_dataset("d.json", [("1", "f", [], "")], 3,
                                answering=False)
        runs.work(run, FakeSearcher(), None)
        self.assertEqual(run.questions[0].state, theme.DONE)
        self.assertEqual(run.questions[0].answer, "")

    def test_replay_marks_found(self) -> None:
        run = finished_run()
        self.assertTrue(run.finished and run.answering and run.has_truth)
        self.assertEqual(run.recall_at(1), 0.5)
        self.assertEqual([q.truth_found(1) for q in run.questions],
                         [1.0, 0.0])


def opened(v: Viewer) -> FileView:
    """The file open in the Chunks page (fails the test if none)."""
    assert v.chunks.view is not None
    return v.chunks.view


class ViewerTest(unittest.TestCase):
    def viewer(self, tab: int = CHUNKS) -> Viewer:
        return Viewer(services(), FILES, "data/raw/p", 2000,
                      finished_run(), start_tab=tab)

    def test_every_page_draws_at_every_width(self) -> None:
        v = self.viewer()
        for tab in (CHUNKS, STATS, LAB, RUN):
            v.handle(str(tab + 1))
            for width, height in ((140, 40), (100, 30), (70, 24)):
                text = v.draw(width, height, time.monotonic()).text()
                self.assertIn("RAG viewer", text)
        self.assertIn("Window too small", v.draw(50, 10, 0).text())

    def test_chunk_and_file_keys(self) -> None:
        v = self.viewer()
        self.assertEqual(opened(v).path, FILES[0][0])
        v.handle("]")
        v.handle("]")
        v.handle("]")
        self.assertEqual(v.chunks.chunk, 2)
        v.handle(k.PGDN)
        self.assertEqual(opened(v).path, FILES[1][0])
        v.handle("+")
        self.assertEqual(v.max_size, SIZE_MAX)  # already at the top
        v.handle("-")
        self.assertEqual(opened(v).max_size, SIZE_MAX - 250)

    def test_filter(self) -> None:
        v = self.viewer()
        for key in ("/", "d", "o", "c", k.ENTER):
            v.handle(key)
        self.assertEqual(v.chunks.shown, [FILES[1]])
        self.assertEqual(opened(v).path, FILES[1][0])
        self.assertTrue(v.handle(k.ESC))  # first Esc clears the filter
        self.assertEqual(v.chunks.query, "")
        self.assertFalse(v.handle(k.ESC))  # the next one quits

    def test_lab_traces_open_file(self) -> None:
        v = self.viewer()
        v.handle("l")
        self.assertEqual(v.tab, LAB)
        self.assertEqual(len(v.lab.steps), 2)
        v.handle(k.RIGHT)
        self.assertEqual(v.lab.step, 1)
        v.handle(k.SPACE)
        self.assertTrue(v.lab.playing)

    def test_open_source_from_run(self) -> None:
        v = self.viewer(RUN)
        v.handle(k.DOWN)          # second question
        v.handle(k.TAB)           # focus its sources
        v.handle(k.ENTER)         # open the first one
        self.assertEqual(v.tab, CHUNKS)
        self.assertEqual(opened(v).path, FILES[1][0])

    def test_misses_only(self) -> None:
        v = self.viewer(RUN)
        v.handle("m")
        self.assertEqual(v.runs.shown(), [1])

    def test_palette_runs_actions(self) -> None:
        v = self.viewer()
        v.handle(k.CTRL_K)
        for ch in "next chunk":
            v.handle(ch)
        v.handle(k.ENTER)
        self.assertIsNone(v.overlay)
        self.assertEqual(v.chunks.chunk, 1)

    def test_every_binding_has_an_action(self) -> None:
        v = self.viewer()
        for keymap in KEYMAPS.values():
            for b in keymap.commands():
                self.assertTrue(b.action in v._actions or b.action in (
                    "quit", "help", "palette", "filter"), b.action)


class BridgeTest(unittest.TestCase):
    """Against the real project; skipped without the corpus."""

    LORA = "data/raw/vllm-0.10.1/docs/features/lora.md"
    MOE = ("data/raw/vllm-0.10.1/vllm/model_executor/layers/fused_moe/"
           "fused_batched_moe.py")

    def setUp(self) -> None:
        if not Path(self.LORA).is_file():
            self.skipTest("corpus not unpacked in data/raw")

    def test_trace_ends_with_the_real_chunks(self) -> None:
        import bridge
        for path, kind in ((self.LORA, "docs"), (self.MOE, "code")):
            view = bridge.open_file(path, kind, 2000)
            steps = bridge.trace(view)
            self.assertEqual(steps[-1].spans, tuple(view.chunks))
            self.assertTrue(all(c.size <= 2000 for c in view.chunks))

    def test_trace_restores_the_chunkers(self) -> None:
        import bridge
        try:
            from src.indexing.chunking import python_chunker as pc
        except ImportError:
            self.skipTest("this branch has no python_chunker")
        before = pc.split_lines
        bridge.trace(bridge.open_file(self.MOE, "code", 500))
        self.assertIs(pc.split_lines, before)


if __name__ == "__main__":
    unittest.main()
