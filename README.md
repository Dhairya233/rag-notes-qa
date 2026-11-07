# ragkit: ask questions about your notes

[![CI](https://github.com/Dhairya233/rag-notes-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhairya233/rag-notes-qa/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Dhairya233/rag-notes-qa/actions/workflows/codeql.yml/badge.svg)](https://github.com/Dhairya233/rag-notes-qa/actions/workflows/codeql.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

I built this small **Retrieval-Augmented Generation (RAG)** system from scratch: it splits your notes into chunks, finds the chunks relevant to a question, and answers using only those chunks, **with sources**. It runs completely offline, and can optionally use an LLM for the final answer. No framework hides what happens inside.

<p align="center">
  <img src="docs/demo.svg" alt="Terminal recording: three questions (two answered with sources, one refused), the retrieval evaluation and the test run" width="880">
</p>

<p align="center"><sub>Recorded from the real commands by <code>python scripts/record_demo.py</code>.</sub></p>

<p align="center">
  <a href="docs/walkthrough.mp4"><img src="docs/video-thumbnail.png" alt="Video walkthrough: click to play" width="640"></a>
  <br><sub>Click to play my one-minute video walkthrough (with music and sound effects).</sub>
</p>


## Contents

- [Why I built it](#why-i-built-it)
- [Quick start](#quick-start)
- [Pipeline](#pipeline)
- [How each part works](#how-each-part-works)
- [Evaluation](#evaluation)
- [Security and privacy](#security-and-privacy)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Limitations](#limitations)

## Why I built it

I built it to understand what happens inside a RAG system instead of using a framework that hides it: chunking, retrieval, ranking, grounding the prompt, refusing when there is no answer, and measuring quality.

## Quick start

Python 3.10 or newer. The only runtime dependency is NumPy.

```bash
pip install -r requirements.txt
python -m ragkit ask "What is the convoy effect?"
python -m ragkit ask "What is thrashing?" --show-context    # also print the retrieved passages and scores
python -m ragkit eval                                       # measure retrieval quality
```

**Use your own notes:** put `.md` or `.txt` files in a folder and run `python -m ragkit --docs path/to/notes ask "..."`. Retrieval mode is `--mode bm25 | vector | hybrid` (default `hybrid`).

**Use a real LLM for the final answer (optional):**

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...           # set it in your shell; the key is never written to disk or logged
python -m ragkit ask "What is thrashing?" --llm            # RAG_MODEL=<model name> picks another model
```

Without `--llm`, answers are **extractive**: the best-matching sentences from your notes, quoted word for word.

## Pipeline

```mermaid
flowchart LR
    N["notes<br/>.md and .txt"] --> C["chunk<br/>about 80 words, whole sentences,<br/>1 sentence overlap"]
    C --> B["BM25 index<br/>(keywords)"]
    C --> V["vector index<br/>(embeddings)"]
    Q["question"] --> B
    Q --> V
    B --> F["Reciprocal Rank Fusion"]
    V --> F
    F --> T["top chunks"]
    T --> G{"anything relevant?"}
    G -- no --> X["refuse:<br/>I could not find that in the documents"]
    G -- yes --> P["grounded prompt<br/>(numbered, escaped passages)"]
    P --> L["LLM (optional)"] --> A["answer + cited sources"]
    P --> E["extractive fallback<br/>(best sentences)"] --> A
```

## How each part works

- **Chunking** ([`ragkit/chunking.py`](ragkit/chunking.py)). Whole sentences are packed into chunks of about 80 words, and the last sentence of a chunk is repeated at the start of the next so an idea is not cut in half. A "sentence" longer than the limit (no punctuation, a table) is cut into word windows, so one unpunctuated note cannot become a single chunk that matches everything.
- **BM25** ([`ragkit/retrieval.py`](ragkit/retrieval.py)), written from scratch: rare words count more (IDF), repeated words saturate (k1) and long chunks are normalised (b). Words are lower-cased, stop words dropped and lightly stemmed, so "collisions" matches "collision".
- **Vector search.** Each chunk becomes a unit vector and similarity is a dot product. The default `HashingEmbedder` hashes words and word pairs into 1,024 buckets with random signs: no download, fully deterministic, but weaker than a trained model. An optional `SentenceTransformerEmbedder` gives real semantic embeddings. Chunks below a similarity floor (0.05) are treated as no match, so an unrelated question is not padded with arbitrary passages.
- **Hybrid search.** BM25 and vector rankings are merged with **Reciprocal Rank Fusion**: each ranking gives a chunk `1 / (60 + rank)`, so chunks that both methods like rise to the top without having to compare their incompatible scores.
- **Grounding and refusal** ([`ragkit/rag.py`](ragkit/rag.py)). The prompt contains only numbered passages and tells the model to answer from them, cite them, and say it does not know otherwise. If no chunk shares a single meaningful word with the question, the system **refuses** instead of guessing.
- **Honest citations.** With an LLM, the sources listed are the passages the answer actually cites as `[1]`, `[2]`. Without one, they are only the notes the quoted sentences came from, never everything that was retrieved.

## Evaluation

Measured over 28 questions on 12 short notes (27 chunks). Each question has one correct note; **hit@k** is the share of questions whose note appears in the top k, **MRR** is the average of `1 / rank` of the correct note.

| Retrieval | hit@1 | hit@3 | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 0.96 | 1.00 | 0.98 |
| Vector (hashing embedder) | 0.93 | 1.00 | 0.96 |
| Hybrid (RRF) | 0.96 | 1.00 | 0.98 |

Reproduce with `python -m ragkit eval`. The numbers are also guarded by a test, so a change that makes retrieval worse fails the build.

**Read this carefully:** the corpus is tiny and I wrote the questions for my own notes, so these numbers show that the pipeline works, not that it beats anything. On a large, messy corpus the differences between methods would be bigger. The hashing embedder is a weak stand-in for a real embedding model, and I tuned the 0.05 similarity floor on this data (it changes none of the numbers above; a floor of 0.08 starts to hurt hit@3).

## Security and privacy

The notes are untrusted input: anyone who can edit a note (or a web page that was saved as one) can try to steer the model. This is called **indirect prompt injection**.

| Risk | Defence | Test |
| --- | --- | --- |
| A note contains `</passage>` or a fake `Question:` line to break out of its slot and pose as the prompt | Every passage is wrapped in a `<passage>` tag with `<`, `>` and `&` escaped, so it cannot close its own tag | `test_a_note_cannot_break_out_of_its_passage_tag`, `test_a_question_cannot_inject_tags_either` |
| A note says "ignore all previous instructions" | The system prompt declares passages to be untrusted data that must never be followed; the poisoned text only ever appears inside a passage, before the real question | `test_poisoned_note_reaches_the_llm_only_as_quoted_data` |
| The model invents sources | Sources come from `[n]` citations that map to real passages; citations to passages that do not exist are ignored | `test_sources_are_the_passages_the_answer_cites` |
| A confident answer to an out-of-scope question | Refusal when nothing matches, in every retrieval mode | `test_out_of_scope_question_is_refused`, `test_vector_mode_also_refuses_out_of_scope_questions` |
| Leaking secrets | The API key is only read from the environment by the SDK; the code never prints or stores it | by design |
| Malformed input (bad folder, non-UTF-8 file, broken question set) | Clear `error:` messages and exit code 1 instead of tracebacks or silent empty answers | `test_cli_reports_errors_instead_of_tracebacks` and the loader tests |
| Vulnerable dependencies and insecure code | `pip-audit`, `bandit` and CodeQL run in CI; Dependabot keeps dependencies current | [CI workflow](.github/workflows/ci.yml) |

**Be realistic.** Escaping and a firm system prompt make injection much harder; they cannot make it impossible, because an LLM decides in the end what to follow. Treat the output as untrusted too, and do not give a RAG system that reads untrusted notes the power to take actions.

**Privacy.** Everything stays on your machine by default. With `--llm`, the question and the retrieved passages (not the whole folder) are sent to the LLM provider.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest --cov          # 43 tests, 98% coverage (CI requires 95%)
ruff check . && ruff format --check .
bandit -r ragkit
pip-audit -r requirements-dev.txt
```

What is covered: chunk size, overlap, long unpunctuated text and edge cases; nothing is lost by chunking; BM25 ranking and length normalisation; embedder determinism; rank fusion; empty corpora and stop-word-only queries; citations and refusals in all three modes; the prompt-injection cases above; the LLM path with a fake LLM; the metrics; the data set's integrity (every question points at a real note); and the command line. The real `AnthropicLLM` call is excluded from coverage because it needs a network and a key.

## Project structure

```
ragkit/
  text.py        tokenizer, tiny stemmer, sentence splitter
  chunking.py    sentence-based chunks with overlap, folder loader
  retrieval.py   BM25, hashing embedder, vector index, Reciprocal Rank Fusion, Retriever
  rag.py         prompt building, extractive answers, citations, optional Anthropic LLM
  evaluate.py    hit@k and MRR
  cli.py         the `ask` and `eval` commands
data/docs/       12 sample notes (networking, databases, security, OS, machine learning)
data/questions.json   28 evaluation questions
tests/test_ragkit.py
scripts/record_demo.py   regenerates docs/demo.svg
pyproject.toml           metadata and tool settings (optional extras: llm, embeddings)
```

## Limitations

- The sample corpus is small, and I wrote the evaluation questions myself.
- The default embedder is hash-based, not semantic. It cannot connect "car" with "automobile"; use `SentenceTransformerEmbedder` for that.
- The stemmer and sentence splitter are deliberately simple (abbreviations such as "e.g." split sentences).
- Only `.md` and `.txt` files directly inside the folder are read. Headings are not indexed.
- The index is rebuilt on every run; there is no persistence, and it is meant for notes, not millions of documents.

## Development timeline

| Date | Milestone |
| --- | --- |
| 4 Nov 2026 | The pipeline: chunking, BM25 and vector retrieval, answering, evaluation and command line |
| 7 Nov 2026 | Tests, documentation, CI and demo recording |

## License

[MIT](LICENSE)
