"""Plain data the viewer draws. ``bridge`` fills it from the RAG project,
so nothing here imports the project (and tests can build it by hand)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import theme

CODE, DOCS = "code", "docs"


@dataclass(frozen=True)
class Chunk:
    """A character range of a file, with the names it covers."""

    start: int
    end: int
    names: Tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return self.end - self.start

    def label(self, kind: str) -> str:
        """``Engine.step, Engine.stop`` (code) or a heading path (docs)."""
        joiner = " > " if kind == DOCS else ", "
        return joiner.join(self.names)


@dataclass
class FileView:
    """One corpus file, its exact text and its chunks."""

    path: str
    kind: str
    text: str
    chunks: List[Chunk]
    max_size: int

    def chunk_at(self, offset: int) -> int:
        """Index of the chunk covering ``offset`` (or the nearest one)."""
        for i, chunk in enumerate(self.chunks):
            if offset < chunk.end:
                return i
        return max(0, len(self.chunks) - 1)


@dataclass(frozen=True)
class Step:
    """One step of a chunker trace.

    Attributes:
        title: What ran, e.g. ``split_block(Engine)``.
        detail: A sentence saying what happened and why.
        spans: The ranges this step produced (or looked at).
        focus: The range being worked on, if any.
    """

    title: str
    detail: str
    spans: Tuple[Chunk, ...]
    focus: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class Source:
    """A retrieved source, as the grader sees it, plus what we know."""

    file_path: str
    start: int
    end: int
    score: Optional[float] = None
    names: Tuple[str, ...] = ()
    found: Optional[bool] = None  # matches a ground-truth source?


@dataclass
class QuestionRun:
    """One question on its way through search and answering."""

    question_id: str
    question: str
    state: str = theme.PENDING
    searched: bool = False
    sources: List[Source] = field(default_factory=list)
    truth: List[Source] = field(default_factory=list)
    answer: str = ""
    reference: str = ""
    search_seconds: float = 0.0
    answer_seconds: float = 0.0
    error: str = ""

    def truth_found(self, k: int) -> Optional[float]:
        """recall@k for this question (None without truth)."""
        if not self.truth:
            return None
        top = self.sources[:k]
        return sum(1 for t in self.truth
                   if any(_overlaps(t, s) for s in top)) / len(self.truth)


MIN_IOU = 0.05  # the grader's threshold


def iou(a: Source, b: Source) -> float:
    """Overlap of two ranges, as intersection over union (0 across files)."""
    if a.file_path != b.file_path:
        return 0.0
    inter = min(a.end, b.end) - max(a.start, b.start)
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if inter > 0 and union > 0 else 0.0


def _overlaps(truth: Source, source: Source) -> bool:
    return iou(truth, source) >= MIN_IOU
