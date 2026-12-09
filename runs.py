"""A run of questions: live (search then answer, in a background thread)
or replayed from the JSON files the project writes."""

from __future__ import annotations

import threading
import time as clock
from dataclasses import dataclass, field
from typing import (Callable, Dict, List, Optional, Protocol, Sequence,
                    Tuple)

import theme
from models import QuestionRun, Source

REPORTED_KS = (1, 3, 5, 10)


class Searcher(Protocol):
    def search(self, question: str, k: int) -> List[Source]: ...


class Answerer(Protocol):
    device: str

    def answer(self, question: str, sources: List[Source],
               on_text: Callable[[str], None]) -> str: ...


@dataclass
class Run:
    """Questions and where each one is.

    Attributes:
        title: What the run is (dataset or results file name).
        live: True when this process searches and answers.
        k: Sources per question.
        answering: Whether answers are generated (live) or present.
        stage: What the worker is doing ("loading the model"...).
    """

    title: str
    questions: List[QuestionRun]
    k: int
    live: bool = False
    answering: bool = True
    stage: str = ""
    error: str = ""
    paused: bool = False
    finished: bool = False
    started: float = field(default_factory=clock.monotonic)
    ended: Optional[float] = None

    # ---------------------------------------------------------- numbers
    def count(self, state: str) -> int:
        return sum(1 for q in self.questions if q.state == state)

    @property
    def searched(self) -> int:
        return sum(1 for q in self.questions if q.searched)

    @property
    def done(self) -> int:
        return self.count(theme.DONE) + self.count(theme.FAILED)

    @property
    def has_truth(self) -> bool:
        return any(q.truth for q in self.questions)

    def recall_at(self, k: int) -> Optional[float]:
        """Average recall@k over the searched questions with truth."""
        values = [q.truth_found(k) for q in self.questions
                  if q.truth and q.searched]
        scored = [v for v in values if v is not None]
        return sum(scored) / len(scored) if scored else None

    def elapsed(self) -> float:
        return (self.ended or clock.monotonic()) - self.started

    def mean_answer_seconds(self) -> Optional[float]:
        times = [q.answer_seconds for q in self.questions
                 if q.state == theme.DONE and q.answer_seconds > 0]
        return sum(times) / len(times) if times else None

    def eta(self) -> Optional[float]:
        """Seconds left, from the mean answer time (live runs)."""
        mean = self.mean_answer_seconds()
        if not self.live or mean is None or self.finished:
            return None
        return mean * (len(self.questions) - self.done)


def mark_found(sources: List[Source], truth: List[Source]) -> List[Source]:
    """The same sources, each marked as matching a truth source or not."""
    from models import MIN_IOU, iou
    if not truth:
        return sources
    return [Source(s.file_path, s.start, s.end, s.score, s.names,
                   any(iou(t, s) >= MIN_IOU for t in truth))
            for s in sources]


def from_dataset(title: str, rows: List[Tuple[str, str, List[Source], str]],
                 k: int, answering: bool) -> Run:
    """A live run over a dataset's questions (truth kept if present)."""
    questions = [QuestionRun(qid, text, truth=truth, reference=ref)
                 for qid, text, truth, ref in rows]
    return Run(title, questions, k, live=True, answering=answering)


def from_results(title: str, k: int,
                 rows: Sequence[Tuple[str, str, List[Source],
                                      Optional[str]]],
                 truth: Dict[str, Tuple[List[Source], str]]) -> Run:
    """A finished run read back from an output file."""
    questions = []
    for qid, text, sources, answer in rows:
        known, ref = truth.get(qid, ([], ""))
        questions.append(QuestionRun(
            qid, text, state=theme.DONE, searched=True,
            sources=mark_found(sources, known),
            truth=known, answer=answer or "", reference=ref))
    answering = any(a is not None for _, _, _, a in rows)
    run = Run(title, questions, k, answering=answering, finished=True)
    run.ended = run.started
    return run


def work(run: Run, searcher: Searcher,
         load_answerer: Optional[Callable[[], Answerer]]) -> None:
    """Search every question, then answer them one by one.

    Search is fast, so every question is searched first: recall@k is
    known right away. Answers then stream in, question by question.
    """
    try:
        run.stage = "searching"
        for q in run.questions:
            q.state = theme.SEARCHING
            began = clock.monotonic()
            q.sources = mark_found(searcher.search(q.question, run.k),
                                   q.truth)
            q.search_seconds = clock.monotonic() - began
            q.searched = True
            q.state = theme.DONE if not run.answering else theme.PENDING
        if not run.answering or load_answerer is None:
            return
        run.stage = "loading the model"
        answerer = load_answerer()
        run.stage = f"answering on {answerer.device}"
        for q in run.questions:
            while run.paused:
                clock.sleep(0.1)
            q.state = theme.ANSWERING
            began = clock.monotonic()

            def stream(text: str, q: QuestionRun = q) -> None:
                q.answer = text
            try:
                q.answer = answerer.answer(q.question, q.sources, stream)
                q.state = theme.DONE
            except Exception as exc:  # one failure must not stop the run
                q.error, q.state = str(exc), theme.FAILED
            q.answer_seconds = clock.monotonic() - began
    except Exception as exc:
        run.error = str(exc)
    finally:
        run.stage = ""
        run.finished = True
        run.ended = clock.monotonic()


def start(run: Run, searcher: Searcher,
          load_answerer: Optional[Callable[[], Answerer]]) -> None:
    """Run :func:`work` in a daemon thread (the viewer keeps drawing)."""
    threading.Thread(target=work, args=(run, searcher, load_answerer),
                     daemon=True).start()
