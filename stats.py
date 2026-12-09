"""Corpus chunk statistics, computed in a background thread.

Chunking all 2,000 files takes a few seconds, so the Stats page shows a
loading state until the numbers are ready and never shows stale ones.
"""

from __future__ import annotations

import statistics
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from models import CODE, DOCS, FileView

#: Width of one bar of the size histogram, in characters.
BUCKET = 250
#: Chunk sizes compared in the "effect of --max_chunk_size" table.
COMPARED_SIZES = (2000, 1500, 1000, 500)
#: Chunks shorter than this are "tiny" (the chunkers' merge threshold).
TINY = 200
#: Files listed in "most chunks".
TOP_FILES = 8

Opener = Callable[[str, str, int], FileView]


@dataclass
class SizeSummary:
    """Chunk counts for one ``max_chunk_size``."""

    max_size: int
    chunks: int
    median: float
    tiny: int


@dataclass
class CorpusStats:
    """Everything the Stats page shows."""

    max_size: int
    files: int = 0
    unreadable: int = 0
    chunks: Dict[str, int] = field(default_factory=Counter)
    sizes: Dict[str, List[int]] = field(default_factory=dict)
    top_files: List[Tuple[str, int]] = field(default_factory=list)
    split_definitions: int = 0  # code chunks that are part of a definition
    compared: List[SizeSummary] = field(default_factory=list)
    done_files: int = 0
    total_files: int = 0
    finished: bool = False
    error: str = ""

    def histogram(self, kind: str, width: int = BUCKET
                  ) -> List[Tuple[str, int]]:
        """``(label, count)`` per size bucket for one kind."""
        sizes = self.sizes.get(kind, [])
        if not sizes:
            return []
        counts = Counter(min(s, self.max_size - 1) // width for s in sizes)
        last = (self.max_size - 1) // width
        return [(f"{b * width}–{(b + 1) * width}", counts[b])
                for b in range(last + 1)]

    def median(self, kind: str) -> float:
        sizes = self.sizes.get(kind, [])
        return statistics.median(sizes) if sizes else 0


def _summary(max_size: int, sizes: List[int]) -> SizeSummary:
    return SizeSummary(max_size, len(sizes),
                       statistics.median(sizes) if sizes else 0,
                       sum(1 for s in sizes if s < TINY))


def compute(files: List[Tuple[str, str]], opener: Opener, max_size: int,
            out: CorpusStats, compare: bool = True) -> None:
    """Fill ``out`` (progress included) by chunking every file."""
    out.total_files = len(files)
    per_file: List[Tuple[str, int]] = []
    sizes: Dict[str, List[int]] = {CODE: [], DOCS: []}
    for path, kind in files:
        try:
            view = opener(path, kind, max_size)
        except Exception:  # unreadable file: counted, not fatal
            out.unreadable += 1
            out.done_files += 1
            continue
        out.files += 1
        out.chunks[kind] = out.chunks.get(kind, 0) + len(view.chunks)
        sizes[kind].extend(c.size for c in view.chunks)
        per_file.append((path, len(view.chunks)))
        if kind == CODE:
            out.split_definitions += sum(
                1 for c in view.chunks if any("." in n for n in c.names))
        out.done_files += 1
    out.sizes = sizes
    out.top_files = sorted(per_file, key=lambda p: -p[1])[:TOP_FILES]
    if compare:
        all_sizes = sizes[CODE] + sizes[DOCS]
        out.compared.append(_summary(max_size, all_sizes))
        for other in COMPARED_SIZES:
            if other == max_size:
                continue
            other_sizes: List[int] = []
            for path, kind in files:
                try:
                    other_sizes += [c.size for c in
                                    opener(path, kind, other).chunks]
                except Exception:
                    continue
            out.compared.append(_summary(other, other_sizes))
        out.compared.sort(key=lambda s: -s.max_size)
    out.finished = True


def start(files: List[Tuple[str, str]], opener: Opener,
          max_size: int) -> CorpusStats:
    """Start computing in a daemon thread; return the object it fills."""
    out = CorpusStats(max_size)

    def work() -> None:
        try:
            compute(files, opener, max_size, out)
        except Exception as exc:  # shown as the page's error state
            out.error = str(exc)

    threading.Thread(target=work, daemon=True).start()
    return out


def ready(stats: Optional[CorpusStats]) -> bool:
    return stats is not None and stats.finished and not stats.error
