# Simple ChromaDB Interface for Collection Creation, Management, Embedding, and Built-in QnA Tool

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

- `certifies_zero_unknowns: false`
- This repository is a 7-file 2023 Python prototype (last code edit 2024-12-07; inspected at commit `54b31211`). It contains no automated tests, no CI workflow, no sample corpus, no benchmark measurements, and no recorded runtime logs.
- We cannot say the tool runs out of the box at `HEAD`: `prompts.py` ends with a stray Markdown fence on line 421 (`SyntaxError` on import), and `utils.py` unconditionally initializes the unofficial `Bard` (`Chatbot`) client on import.
- We cannot say the dependencies or external API calls work against current OpenAI, ChromaDB, or Google Bard/Gemini services. `requirements.txt` pins `chromadb==0.2.0`, `openai==0.10.2`, and `python-dotenv==0.19.0`; `main.py` calls legacy `chromadb.Client(chromadb.config.Settings(chroma_db_impl="duckdb+parquet", persist_directory="ChromaDB"))`; `utils.py` calls legacy `openai.ChatCompletion.create(model='gpt-3.5-turbo', ...)` and imports `Bard`, `colorama`, and `PyPDF2`, none of which are listed in `requirements.txt`.
- We cannot say retrieval precision (`get_context()`), subject classification accuracy (`evaluator()`), PDF extraction fidelity (`get_text_from_pdf()`), or answer/critique quality meet any quantitative threshold.
- We cannot say credentials are handled safely: both `main.py` and `utils.py` print `OPENAI_API_KEY` and `BARD_TOKEN` in plaintext to stdout at startup.

## What We Can Falsify

| Claim | Binary kill condition | Status |
|---|---|---|
| `main.py`, `utils.py`, and `prompts.py` parse without Python syntax errors at `HEAD` (`54b31211`). | `ast.parse` raises `SyntaxError` on any of the three files. | `falsified` (`prompts.py` raises `SyntaxError` at line 421 due to a trailing `` ``` `` fence; `main.py` and `utils.py` parse cleanly) |
| `pip install -r requirements.txt` installs every third-party package imported by `main.py` and `utils.py`. | Any third-party import in `main.py` or `utils.py` is absent from `requirements.txt`. | `falsified` (`requirements.txt` pins only `chromadb==0.2.0`, `openai==0.10.2`, and `python-dotenv==0.19.0`; `Bard`, `colorama`, and `PyPDF2` are missing) |
| Setting only `OPENAI_API_KEY` in `.env` satisfies startup environment reads. | Importing `main.py` triggers an unconditional read and client initialization for another credential. | `falsified` (`utils.py` reads `BARD_TOKEN` and executes `Chatbot(token)` at module import time) |
| Menu option 7 (`Add document from file path`) adds a single `.txt` file path to the loaded collection. | Passing a valid file path triggers `NotADirectoryError` because `add_document_from_file_path()` calls `os.listdir(file_path)`. | `falsified` (`main.py` validates `os.path.isfile(file_path)` and passes that file path to `os.listdir` in `utils.py`) |
| Menu option 9 (`Chat with Athena`) returns cleanly to the main menu when no collection is selected. | Selecting option 9 with no `collection` bound repeats `Error: no collection selected.` in an unbounded loop. | `falsified` (`main.py:105-108` executes `continue` inside the inner chat loop instead of `break`) |
| Removing line 421 from `prompts.py` yields clean AST parsing and defines all 11 prompt lists imported by `main.py`. | `ast.parse` on lines 1–420 of `prompts.py` fails or omits any of `generic`, `atlas`, `biology`, `history`, `math`, `literature`, `art`, `culinary_arts`, `physics`, `chemistry`, `economics`. | `not yet falsified` (checked statically against `54b31211`) |
| End-to-end collection management, embedding, ChromaDB querying, `gpt-3.5-turbo` Q&A, and Bard critique succeed against live services once static blockers are repaired. | Any menu workflow raises an exception or fails to return persisted documents and model responses in a live execution. | `untested` (no live execution or test suite exists in this repository) |

## What We Cannot Falsify

These are chosen human commitments and scope boundaries; they carry zero weight in formal or empirical verdicts:

- Licensing the repository under CC0 1.0 Universal (`LICENSE`) as a public-domain dedication.
- Keeping this repository as a small interactive CLI prototype (`main.py`, `utils.py`, `prompts.py`) rather than a maintained library or production RAG application.
- The choice of 11 subject-tutoring prompt personas ("Athena" across `atlas`, `biology`, `chemistry`, `physics`, `math`, `history`, `art`, `economics`, `literature`, `culinary_arts`, and `generic`), mapping classifier category `10` ("English") to `literature` in `get_prompts()`, the `0.95` distance cutoff for Bard context fallback in `get_context()`, and default word chunking settings (`max_chunk=750`, `min_chunk=150`, `overlap=300`).
- Retaining the 2023 OpenAI + ChromaDB + Bard design as a historical snapshot rather than migrating to current SDKs.

## Overview

This repository contains a Python CLI script (`main.py`, `utils.py`, `prompts.py`) for creating and managing local ChromaDB text collections, ingesting `.txt` documents (with helper routines for PDF text extraction and chunk cleaning/keyword/summary generation), and running chat-style question answering via OpenAI's `gpt-3.5-turbo` (`openai.ChatCompletion.create`) with ChromaDB retrieval and Google Bard fallback/critique calls.

Built-in subject-specific tutoring prompts are defined in `prompts.py`. During chat (menu option 9), `evaluator()` in `utils.py` queries `gpt-3.5-turbo` to classify each prompt into subject numbers `1`–`12` (defaulting to `12`, `generic`, on parse failure) and `get_prompts()` selects the matching prompt list.

### Repository Contents

- `main.py`: Interactive 9-option terminal menu, ChromaDB client setup (`duckdb+parquet`, `persist_directory="ChromaDB"`), and chat loop.
- `utils.py`: ChromaDB helpers, PDF extraction (`PyPDF2`), threaded text chunking/cleaning/keyword/summary routines, OpenAI `gpt-3.5-turbo` calls, and unofficial `Bard` (`Chatbot`) calls.
- `prompts.py`: 11 subject-tutoring prompt message lists (currently blocked from import by a trailing `` ``` `` on line 421).
- `requirements.txt`: Pinned 2021–2023 dependency subset (`chromadb==0.2.0`, `openai==0.10.2`, `python-dotenv==0.19.0`).
- `.env`: Blank environment variable template.
- `LICENSE`: CC0 1.0 Universal legal text.
- `README.md`: Documentation.

## Getting Started

### Prerequisites

- Python 3
- An OpenAI API key (`OPENAI_API_KEY`)
- A local ChromaDB directory (initialized at `./ChromaDB` by `main.py`)
- A Google Bard session token (`BARD_TOKEN`), because `utils.py` initializes `Bard.Chatbot(token)` on import

### Python Packages

Packages referenced in the original setup and source imports:

- `chromadb` (`chromadb==0.2.0` in `requirements.txt`)
- `openai` (`openai==0.10.2` in `requirements.txt`)
- `python-dotenv` (`python-dotenv==0.19.0` in `requirements.txt`)
- `bard api` (`from Bard import Chatbot` in `utils.py`; not listed in `requirements.txt`)
- `colorama` (imported in `main.py` and `utils.py`; not listed in `requirements.txt`)
- `PyPDF2` (imported in `utils.py`; not listed in `requirements.txt`)

Original install command:

```bash
pip install -r requirements.txt
```

Because `requirements.txt` omits `Bard`, `colorama`, and `PyPDF2` and pins legacy `chromadb`/`openai` versions, running only `pip install -r requirements.txt` does not satisfy all imports in `main.py` and `utils.py`.

### Environment Variables (`.env`)

Fill out `.env` in the repository root:

```env
OPENAI_API_KEY=<your OpenAI API key>
BARD_TOKEN=<your Bard session token>
```

Notes verified against the source:

- The committed `.env` template lists blank `OPENAI_API_KEY`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, and `PYDUB_TMP_DIR` entries (the AWS and PyDub entries are not referenced in `main.py` or `utils.py`, while `BARD_TOKEN` is read unconditionally in both files).
- Both `main.py` and `utils.py` print `OPENAI_API_KEY` and `BARD_TOKEN` directly to stdout at startup. Do not run unmodified code in logged or shared terminals with live keys.

### Bard Integration Credit

Instructions for obtaining a Bard token (and the upstream source referenced in commit `71c77633` for the Bard integration):

- https://github.com/Ai-Austin/BardVoice/tree/main

## Usage

Original launch command:

```bash
python main.py
```

(Or `main.py` on systems with `.py` file association. At commit `54b31211`, removing the trailing `` ``` `` on line 421 of `prompts.py` is required before Python can parse `prompts.py`.)

`main.py` prints an interactive menu with 9 options:

1. **Create a collection** — creates a ChromaDB collection and a matching subdirectory under `ChromaDB/` (if a name already exists in `list_collections()`, attempts `load_collection`).
2. **Add documents from a folder to a collection** — loads all `.txt` files in a directory into the active collection.
3. **Load a collection** — lists collections and calls `get_or_create_collection(name=name)`.
4. **Process a PDF** — extracts text to a `.txt` file using `PyPDF2.PdfReader` (note: `remove_unwanted_strings()` in `utils.py` iterates character-by-character over a `str`, stripping individual characters rather than a whole substring).
5. **Process a TXT** — chunks a `.txt` file (`max_chunk=750`, `min_chunk=150`, `overlap=300`), prompts interactively for worker count, and runs threaded `gpt-3.5-turbo` cleaning, keyword extraction, and summarization into `<name>_processed/`.
6. **Delete a collection** — deletes a collection by name.
7. **Add document from file path** — checks `os.path.isfile(file_path)` and calls `add_document_from_file_path()` (note: currently broken because `add_document_from_file_path()` calls `os.listdir(file_path)`).
8. **Exit** — exits the menu loop.
9. **Chat with Athena** — classifies the prompt with `evaluator()`, loads the subject prompt via `get_prompts()`, queries ChromaDB top-1 context via `get_context()` (falling back to `context_bard()` when distance `> 0.95`), generates an answer with `prompt_athena()`, and prints a follow-up critique from `critical_bard()` (note: entering option 9 before selecting a collection loops infinitely printing `Error: no collection selected.`).

Runtime inputs (collection names, file/folder paths, book title, and worker count in option 5) are entered interactively through the terminal prompts; credentials live in `.env`, while database persistence and model settings (`gpt-3.5-turbo`, `ChromaDB`) are hardcoded in `main.py` and `utils.py` rather than exposed in a dedicated configuration menu.

## License

Dedicated to the public domain under CC0 1.0 Universal. See [LICENSE](LICENSE).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
