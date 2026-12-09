# visual: the RAG viewer

A full-screen terminal viewer for
[RagAgainstTheToaster](https://github.com/Primitation/RagAgainstTheToaster):
see how the vLLM corpus is cut into chunks, watch the chunkers work step
by step, and follow questions through search and answering. It is built
like the Codexion viewer (same layers, same look) with the Python standard
library only.

It is a development tool and is not part of the graded program. It lives in
its own repository; the project's Makefile clones it into `visual/` the
first time `make visual` runs. It imports the project (`src/`) through one
module, `bridge.py`, so it always shows what the project really does.

## Usage

From the RAG project root, after `make install` and `make run ARGS=index`:

```sh
make visual                                   # browse the chunks
make visual ARGS="--dataset data/datasets/AnsweredQuestions/dataset_docs_public.json"
make visual ARGS="--dataset FILE --no-answer"   # search only: instant
make visual ARGS="--results data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
                  --truth data/datasets/AnsweredQuestions/dataset_docs_public.json"
make visual ARGS="--results FILE --truth FILE --summary"   # no terminal needed
```

| Option | Meaning |
|---|---|
| `--dataset FILE` | run these questions live: all searched first, then answered one by one, the answer streaming in |
| `--results FILE` | replay a `search_dataset` or `answer_dataset` output file |
| `--truth FILE` | an AnsweredQuestions file: marks each source found ✓ or not, and shows recall@k |
| `--no-answer` | live run without the model (search only) |
| `--k`, `--model`, `--context_tokens`, `--max_new_tokens` | as in the project's CLI |
| `--max_chunk_size` | chunk size shown at start (250–2000; `-` `+` change it live) |
| `--raw_dir`, `--processed_dir` | corpus and index folders |
| `--summary` | print recall and one line per question, then exit |

The interactive viewer needs Linux or macOS (`termios`) and a terminal of at
least 60×20. Truecolor is used when `COLORTERM=truecolor`, otherwise 256
colors (`QUAG_FORCE_256=1` forces it).

## Pages

```
◆ RAG viewer · docs/features/lora.md            1 Chunks  2 Stats  3 Lab  4 Run
╭ Files ──────────╮╭ lora.md ─────────────────────────────╮╭ Chunk ──────────╮
│ the corpus      ││    4 ▌## Dynamically serving LoRA…   ││ 4 / 12 · docs   │
│ (/ to filter)   ││      ▌In addition to serving LoRA…   ││ 4,075–4,695     │
│                 ││    5  ### Using API Endpoints        ││ heading path    │
╰─────────────────╯╰─────────────── 12 chunks · max 2000 ─╯╰─────────────────╯
 ↑ ↓ Move · PgUp PgDn File · [ ] Chunk · Enter Open · - + Size · / Filter · …
```

1. **Chunks**: pick a file; its text shows each chunk as a block (neighbours
   alternate between two backgrounds, the selected one is raised, its number
   and `▌` in the gutter). The inspector gives the range, the size against
   the limit, the search words, and the names (`Engine.step`) or heading
   path the chunk is scored with. `-` `+` re-chunk the file at another
   `--max_chunk_size`, so the effect is visible at once.
2. **Stats**: the whole corpus chunked in the background: chunks per kind,
   median sizes, chunks under 200 characters, a size histogram for code and
   for docs, the files cut into the most chunks, and the chunk counts for
   `--max_chunk_size` 2000 / 1500 / 1000 / 500.
3. **Lab**: the chunking of the open file, step by step (`l` from Chunks).
   The project's own chunkers run; thin wrappers note each call:
   - Python: `split_block` (a body split into statements),
     `split_definition` (a class or function too big, split inside),
     `pack` (small neighbours joined), `split_lines` (line cuts as a last
     resort);
   - Markdown/text: `sections` (headings outside code fences),
     `paragraphs` (blank lines), `pack`, `split_lines`;
   - then `merge_small`, `drop_blank` and the result, which is exactly what
     `index` stores.

   ← → step, Space plays. The text shows the pieces of the step, and the
   gutter marks the range being worked on.
4. **Run**: the questions with their state (`○` waiting, `◌` searching,
   `◐` answering, `●` done, `✗` failed) and, with ground truth, whether the
   top 5 found every correct source (`✓` all, `!` some, `✗` none). The
   selected question shows its answer (streaming, with a cursor, in a live
   run), its sources with their BM25 score, ✓ on those matching the ground
   truth (IoU ≥ 0.05 in the same file, the grader's rule), and the ground
   truth itself. Progress gives searched / answered, elapsed time, time per
   answer, time left, and recall@1/3/5/10 so far. Tab then ↑ ↓ picks a
   source and shows its text; Enter opens it in Chunks.

Every page has its keymap: the bottom bar, `?` (help) and `Ctrl K` (command
palette) all read it. `q` or Esc closes what is open, then quits.

## Files

```
visualize.py    entry point: arguments, live run or replay, --summary
bridge.py       the only module that imports the RAG project (src/)
models.py       plain data: Chunk, FileView, Step, Source, QuestionRun
runs.py         a run: live worker (search all, then answer) or replay
stats.py        corpus statistics, computed in a background thread
theme.py        colors and styles (the only file with hex values)
canvas.py       drawing surface: styled cells, one write per frame
term.py         raw terminal: alternate screen, keys (termios)
keymap.py       bindings shared by hints, help and palette
molecules.py    frame, gauge, tabs, key hints, rows, bar chart, wrap
chunk_views.py  Chunks and Lab elements: file list, text with chunks, ...
stats_views.py  Stats elements: totals, histograms, top files, sizes
run_views.py    Run elements: questions, question detail, source, progress
overlays.py     help, command palette, input line
page.py         the four pages, their keymaps, layout, play loop
test_visual.py  unittest suite: uv run python -m unittest discover -s visual
```

`Viewer` never touches the terminal, so everything except `term.py` is
tested without one; runs are tested with a fake searcher and answerer.
