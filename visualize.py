"""RAG viewer: see how the corpus is chunked, and follow questions
through search and answering, in the terminal.

Usage (from the RAG project root, with its environment)::

    make visual                                     # browse the chunks
    make visual ARGS="--dataset data/datasets/AnsweredQuestions/\
dataset_docs_public.json"
    make visual ARGS="--dataset FILE --no-answer"   # search only (fast)
    make visual ARGS="--results data/output/search_results_and_answer/\
UnansweredQuestions/dataset_docs_public.json \
--truth data/datasets/AnsweredQuestions/dataset_docs_public.json"
    make visual ARGS="--results FILE --truth FILE --summary"

``--dataset`` runs the questions live: every question is searched, then
answered one by one with the answer streaming in. ``--results`` replays
a file written by ``search_dataset`` or ``answer_dataset``. ``--truth``
(an AnsweredQuestions file) marks which sources were found.
``--summary`` prints recall and per-question results without opening
the viewer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bridge
import runs
import stats as stats_model
import theme
from models import Source
from run_views import short_path
from runs import REPORTED_KS, Run

DEFAULT_RAW = "data/raw"
DEFAULT_PROCESSED = "data/processed"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="visualize.py",
        description="See the chunks and follow questions through the RAG "
        "pipeline, in the terminal.")
    parser.add_argument("--raw_dir", default=DEFAULT_RAW,
                        help="corpus folder (default: data/raw)")
    parser.add_argument("--processed_dir", default=DEFAULT_PROCESSED,
                        help="index folder (default: data/processed)")
    parser.add_argument("--max_chunk_size", type=int, default=2000,
                        help="chunk size to show (default: 2000)")
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--dataset", metavar="FILE",
                     help="run these questions live (search, then answer)")
    run.add_argument("--results", metavar="FILE",
                     help="replay a search_dataset / answer_dataset file")
    parser.add_argument("--truth", metavar="FILE",
                        help="AnsweredQuestions file to mark found sources")
    parser.add_argument("--k", type=int, default=10,
                        help="sources per question in a live run")
    parser.add_argument("--no-answer", action="store_true",
                        help="live run: search only, no model")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--context_tokens", type=int, default=3000)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--summary", action="store_true",
                        help="print results and exit (no terminal needed)")
    return parser.parse_args(argv)


def _truth(path: Optional[str]) -> Dict[str, Tuple[List[Source], str]]:
    if not path:
        return {}
    return {qid: (sources, ref)
            for qid, _, sources, ref in bridge.load_questions(path)}


def build_run(args: argparse.Namespace) -> Optional[Run]:
    """The run asked for on the command line (started if live)."""
    if args.results:
        k, rows = bridge.load_results(args.results)
        return runs.from_results(Path(args.results).name, k, rows,
                                 _truth(args.truth))
    if not args.dataset:
        return None
    if args.k < 1:
        raise bridge.BridgeError("--k must be at least 1")
    questions = bridge.load_questions(args.dataset)
    truth = _truth(args.truth)
    if truth:  # truth from another file wins over the dataset's own
        questions = [(qid, text, truth.get(qid, (t, r))[0],
                      truth.get(qid, (t, r))[1])
                     for qid, text, t, r in questions]
    run = runs.from_dataset(Path(args.dataset).name, questions, args.k,
                            answering=not args.no_answer)
    searcher = bridge.Search(args.processed_dir)

    def load_answerer() -> bridge.Answering:
        return bridge.Answering(args.model, args.context_tokens,
                                args.max_new_tokens)
    runs.start(run, searcher, None if args.no_answer else load_answerer)
    return run


def print_summary(run: Run) -> int:
    """The --summary report (waits for a live search to finish)."""
    import time
    while run.live and run.searched < len(run.questions) and not run.error:
        time.sleep(0.05)
    if run.error:
        print(f"Error: {run.error}", file=sys.stderr)
        return 1
    print(f"{run.title} · {len(run.questions)} questions · k={run.k}")
    if run.has_truth:
        print("  ".join(f"recall@{k} {run.recall_at(k):.3f}"
                        for k in REPORTED_KS if k <= run.k))
    for q in run.questions:
        mark = {None: " ", 1.0: theme.ICON_OK, 0.0: theme.ICON_ERR}.get(
            q.truth_found(min(5, run.k)), theme.ICON_WARN)
        top = short_path(q.sources[0].file_path) if q.sources else "-"
        print(f"{mark} {q.question[:70]:<70}  {top}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if not 250 <= args.max_chunk_size <= 2000:
        print("Error: --max_chunk_size must be within 250–2000",
              file=sys.stderr)
        return 1
    try:
        run = build_run(args)
        if args.summary:
            if run is None:
                print("Error: --summary needs --dataset or --results",
                      file=sys.stderr)
                return 1
            return print_summary(run)
        files = bridge.list_files(args.raw_dir)
    except bridge.BridgeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    from page import RUN, Services, Viewer, run_viewer

    def start_stats(size: int) -> stats_model.CorpusStats:
        return stats_model.start(files, bridge.open_file, size)

    services = Services(bridge.open_file, bridge.trace, bridge.word_count,
                        bridge.read_range, start_stats)
    root = str(Path(args.raw_dir) / "vllm-0.10.1") \
        if (Path(args.raw_dir) / "vllm-0.10.1").is_dir() else args.raw_dir
    viewer = Viewer(services, files, root, args.max_chunk_size, run,
                    start_tab=RUN if run is not None else 0)
    return run_viewer(viewer)


if __name__ == "__main__":
    sys.exit(main())
