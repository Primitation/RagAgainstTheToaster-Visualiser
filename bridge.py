"""The only module that imports the RAG project (``src``).

The viewer shows what the project really does: chunks come from its
chunkers, the Lab traces its chunkers while they run, search uses its
index, and answers use its prompt and model. Run the viewer from the
project root with the project's environment (``make visual``).
"""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from models import CODE, Chunk, FileView, Source, Step

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BridgeError(Exception):
    """The project, its index or a file cannot be used."""


def _project() -> None:
    """Fail early, with a clear message, outside the RAG project."""
    try:
        import src.indexing.indexer  # noqa: F401
    except ImportError as exc:
        raise BridgeError(
            f"cannot import the RAG project from {ROOT} ({exc}); run the "
            "viewer from the project root with `make visual`") from exc


# ------------------------------------------------------------- corpus
def list_files(raw_dir: str) -> List[Tuple[str, str]]:
    """``(path, kind)`` of every indexed corpus file, sorted."""
    _project()
    from src.core.errors import RagError
    from src.indexing.corpus import find_files
    try:
        return [(f.path, f.kind) for f in find_files(raw_dir)]
    except RagError as exc:
        raise BridgeError(str(exc)) from exc


def _chunks(spans: List[Any]) -> List[Chunk]:
    return [Chunk(s.start, s.end, tuple(s.names)) for s in spans]


def open_file(path: str, kind: str, max_size: int) -> FileView:
    """Read a file exactly and chunk it with the project's chunkers."""
    _project()
    from src.indexing.corpus import SourceFile, read_exact
    from src.indexing.indexer import chunk_file
    text = read_exact(path)
    if text is None:
        raise BridgeError(f"cannot read {path} as UTF-8")
    spans = chunk_file(SourceFile(path, kind), text, max_size)
    return FileView(path, kind, text, _chunks(spans), max_size)


def word_count(text: str) -> int:
    """Number of search words the project's tokenizer finds."""
    _project()
    from src.indexing.tokenizer import tokenize
    return len(tokenize(text))


# ------------------------------------------------------------- tracing
@contextmanager
def _patched(module: Any, names: Dict[str, Callable[..., Any]]
             ) -> Iterator[None]:
    """Replace module functions for the duration of a trace."""
    saved = {name: getattr(module, name) for name in names}
    try:
        for name, func in names.items():
            setattr(module, name, func)
        yield
    finally:
        for name, func in saved.items():
            setattr(module, name, func)


def trace(view: FileView) -> List[Step]:
    """Run the project's chunker on a file and record every step.

    The project's own functions run; thin wrappers around them note what
    each call got and returned. The last step is the final chunking,
    which is the same as :func:`open_file` gives.
    """
    _project()
    from src.indexing.corpus import SourceFile
    from src.indexing.indexer import chunk_file

    try:
        from src.indexing.chunking import python_chunker as pc
        from src.indexing.chunking import text_chunker as tc
    except ImportError:  # a branch without our own chunkers (chonkie)
        pc = tc = None

    steps: List[Step] = []
    size = view.max_size

    def add(title: str, detail: str, spans: List[Any],
            focus: Optional[Tuple[int, int]] = None) -> None:
        steps.append(Step(title, detail, tuple(_chunks(spans)), focus))

    def wrap_split_lines(module: Any) -> Callable[..., Any]:
        real = module.split_lines

        def split_lines(text: str, span: Any, max_size: int) -> Any:
            pieces = real(text, span, max_size)
            if len(pieces) > 1:
                add("split_lines", f"{span.size:,} characters with no "
                    f"smaller unit left: cut at blank lines or line ends "
                    f"into {len(pieces)} pieces of at most {max_size:,}.",
                    pieces, (span.start, span.end))
            return pieces
        return split_lines

    def wrap_pack(module: Any) -> Callable[..., Any]:
        real = module.pack

        def pack(spans: List[Any], max_size: int) -> Any:
            packed = real(spans, max_size)
            if len(packed) < len(spans):
                add("pack", f"{len(spans)} small neighbours joined into "
                    f"{len(packed)} while each stays ≤ {max_size:,}.",
                    packed, (spans[0].start, spans[-1].end))
            return packed
        return pack

    def wrap_merge_small(module: Any) -> Callable[..., Any]:
        real = module.merge_small

        def merge_small(spans: List[Any], min_size: int,
                        max_size: int) -> Any:
            merged = real(spans, min_size, max_size)
            add("merge_small", f"{len(spans)} pieces; those under "
                f"{min_size} characters joined with a neighbour: "
                f"{len(merged)} left.", merged)
            return merged
        return merge_small

    def wrap_drop_blank(module: Any) -> Callable[..., Any]:
        real = module.drop_blank

        def drop_blank(text: str, spans: List[Any]) -> Any:
            kept = real(text, spans)
            dropped = len(spans) - len(kept)
            add("drop_blank", f"{dropped} whitespace-only piece(s) removed: "
                f"{len(kept)} chunks." if dropped else
                f"No blank piece: {len(kept)} chunks.", kept)
            return kept
        return drop_blank

    class TracingChunker(pc._PythonChunker if pc else object):  # type: ignore[misc]
        def split_block(self, body: Any, span: Any, owner: str) -> Any:
            where = owner or "the module"
            add(f"split_block({owner or 'module'})",
                f"{span.size:,} characters > {size:,}: split {where} into "
                f"its {len(body)} statement(s). Each piece starts right "
                "after the previous statement ends.", [span],
                (span.start, span.end))
            return super().split_block(body, span, owner)

        def split_definition(self, node: Any, span: Any, name: str) -> Any:
            if span.size <= size:
                return super().split_definition(node, span, name)
            add(f"split_definition({name})",
                f"{name} is {span.size:,} characters > {size:,}: "
                "go inside it and split its own statements.", [span],
                (span.start, span.end))
            return super().split_definition(node, span, name)

    def wrap_sections(module: Any) -> Callable[..., Any]:
        real = module._sections

        def sections(text: str, markdown: bool) -> Any:
            found = real(text, markdown)
            how = "headings outside code fences" if markdown \
                else "nothing (a .txt has no headings)"
            add("sections", f"Split at {how}: {len(found)} section(s). "
                f"Sections ≤ {size:,} characters stay whole.", found)
            return found
        return sections

    def wrap_paragraphs(module: Any) -> Callable[..., Any]:
        real = module._paragraphs

        def paragraphs(text: str, section: Any) -> Any:
            found = real(text, section)
            title = " > ".join(section.names) or "the start"
            add(f"paragraphs({title})", f"Section of {section.size:,} "
                f"characters > {size:,}: split at blank lines outside "
                f"code fences into {len(found)} paragraph(s).", found,
                (section.start, section.end))
            return found
        return paragraphs

    add("read", f"{view.path}: {len(view.text):,} characters, read with "
        "newline=\"\" so positions match the grader.",
        [], (0, len(view.text)))
    if len(view.text) <= size:
        add("fits", f"The whole file fits in {size:,} characters: "
            "one chunk.", [Chunk(0, len(view.text))])
    module = pc if view.kind == CODE else tc
    if module is None:
        final = chunk_file(SourceFile(view.path, view.kind), view.text, size)
        add("result", f"{len(final)} chunks from the project's chunker "
            "(it has no steps to trace), the largest "
            f"{max((s.size for s in final), default=0):,} characters "
            f"(limit {size:,}). This is exactly what `index` stores.", final)
        return steps
    patches = {"split_lines": wrap_split_lines(module),
               "pack": wrap_pack(module),
               "merge_small": wrap_merge_small(module),
               "drop_blank": wrap_drop_blank(module)}
    if view.kind == CODE:
        patches["_PythonChunker"] = TracingChunker  # type: ignore
    else:
        patches["_sections"] = wrap_sections(module)
        patches["_paragraphs"] = wrap_paragraphs(module)
    with _patched(module, patches):
        final = chunk_file(SourceFile(view.path, view.kind), view.text, size)
    add("result", f"{len(final)} chunks, the largest "
        f"{max((s.size for s in final), default=0):,} characters "
        f"(limit {size:,}). This is exactly what `index` stores.", final)
    return steps


# ------------------------------------------------------------- search
class Search:
    """The project's searcher, loaded once."""

    def __init__(self, processed_dir: str) -> None:
        _project()
        from src.core.errors import RagError
        from src.retrieval.searcher import Searcher
        try:
            self._searcher = Searcher.load(processed_dir)
        except RagError as exc:
            raise BridgeError(str(exc)) from exc

    def search(self, question: str, k: int) -> List[Source]:
        """Top-k sources for a question, best first."""
        return [Source(h.chunk.file_path, h.chunk.first_character_index,
                       h.chunk.last_character_index, h.score,
                       tuple(h.chunk.names))
                for h in self._searcher.search(question, k)]


def _source(raw: Any) -> Source:
    return Source(raw.file_path, raw.first_character_index,
                  raw.last_character_index)


def load_questions(path: str) -> List[Tuple[str, str, List[Source], str]]:
    """``(id, question, ground-truth sources, reference answer)`` from a
    dataset file (answered or not)."""
    _project()
    from src.core.errors import RagError
    from src.core.json_io import load_model
    from src.core.models import AnsweredQuestion, RagDataset
    try:
        dataset = load_model(path, RagDataset)
    except RagError as exc:
        raise BridgeError(str(exc)) from exc
    rows = []
    for q in dataset.rag_questions:
        if isinstance(q, AnsweredQuestion):
            rows.append((q.question_id, q.question,
                         [_source(s) for s in q.sources], q.answer))
        else:
            rows.append((q.question_id, q.question, [], ""))
    return rows


def load_results(path: str) -> Tuple[int, List[Tuple[str, str, List[Source],
                                                     Optional[str]]]]:
    """``k`` and ``(id, question, sources, answer or None)`` from a
    ``search_dataset`` or ``answer_dataset`` output file."""
    _project()
    from src.core.errors import RagError
    from src.core.json_io import load_model
    from src.core.models import (StudentSearchResults,
                                 StudentSearchResultsAndAnswer)
    try:
        answered = load_model(path, StudentSearchResultsAndAnswer)
        return answered.k, [(r.question_id, r.question,
                             [_source(s) for s in r.retrieved_sources],
                             r.answer) for r in answered.search_results]
    except RagError:
        pass
    try:
        results = load_model(path, StudentSearchResults)
    except RagError as exc:
        raise BridgeError(str(exc)) from exc
    return results.k, [(r.question_id, r.question,
                        [_source(s) for s in r.retrieved_sources], None)
                       for r in results.search_results]


def read_range(source: Source) -> str:
    """The text of a source range ('' if unreadable)."""
    _project()
    from src.indexing.corpus import read_exact
    text = read_exact(source.file_path)
    return "" if text is None else text[source.start:source.end]


# ------------------------------------------------------------- answers
class Answering:
    """The project's model and prompt, with the answer streamed token by
    token (the CLI's ``answer`` uses the same prompt and settings)."""

    def __init__(self, model: str, context_tokens: int,
                 max_new_tokens: int) -> None:
        _project()
        from src.core.errors import RagError
        from src.generation.llm import Generator
        from src.generation.prompt import SourceReader
        try:
            self._generator = Generator(model)
        except RagError as exc:
            raise BridgeError(str(exc)) from exc
        self._reader = SourceReader()
        self.context_tokens = context_tokens
        self.max_new_tokens = max_new_tokens
        self.device = self._generator.device

    def answer(self, question: str, sources: List[Source],
               on_text: Callable[[str], None]) -> str:
        """Generate an answer, calling ``on_text`` with the text so far."""
        from transformers import TextIteratorStreamer

        from src.core.constants import NO_CONTEXT_ANSWER
        from src.core.models import MinimalSource
        from src.generation.llm import clean_answer
        from src.generation.prompt import build_messages, fit_snippets

        raw = [MinimalSource(file_path=s.file_path,
                             first_character_index=s.start,
                             last_character_index=s.end) for s in sources]
        gen = self._generator
        snippets = fit_snippets(self._reader.snippets(raw),
                                gen.count_tokens, self.context_tokens)
        if not snippets:
            return NO_CONTEXT_ANSWER
        inputs = gen.tokenizer.apply_chat_template(
            build_messages(question, snippets), add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt", return_dict=True,
        ).to(gen.device)
        streamer = TextIteratorStreamer(gen.tokenizer, skip_prompt=True,
                                        skip_special_tokens=True)
        worker = threading.Thread(target=gen.model.generate, daemon=True,
                                  kwargs=dict(
                                      **inputs, streamer=streamer,
                                      max_new_tokens=self.max_new_tokens,
                                      do_sample=False,
                                      pad_token_id=gen.tokenizer.eos_token_id))
        worker.start()
        text = ""
        for piece in streamer:
            text += piece
            on_text(text)
        worker.join()
        return clean_answer(text) or NO_CONTEXT_ANSWER
