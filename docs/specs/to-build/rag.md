# Answers from local documents

Status: to build. Nothing here exists on main. Old draft PR #21 has an earlier attempt, not merged and in conflict with main.

Tasks: T35, T36. Issue: #1.

## Purpose

Index a folder of documents and answer questions from it, with the sources shown.

The specification keeps the module names and the commands of PR #21 (`rag/loader.py`, `rag/store.py`, `rag/pipeline.py`, `hellm rag ingest`, `hellm rag chat`). It does not keep the code. LangChain, the local embedding model with `torch`, and the AnythingLLM part are left out, subject to D8.

## Public interface

### T35 Index

Issue: #91

```python
# core/embeddings.py
def embed(texts: list[str], *, model: str = "blablador:alias-embeddings") -> list[list[float]]: ...

# rag/loader.py
@dataclass(frozen=True)
class Chunk:
    text: str
    source: str           # path relative to the ingested folder
    page: int | None      # PDF only
    index: int
def load_documents(path: Path) -> tuple[list[Chunk], list[tuple[Path, str]]]: ...   # chunks, skipped files with reason

# rag/store.py
class VectorStore:
    def __init__(self, directory: Path) -> None: ...
    def replace(self, source: str, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...
    def query(self, vector: list[float], top_k: int = 4) -> list[tuple[Chunk, float]]: ...
```

New optional extra `rag` with `chromadb` and `pypdf`. #1 asks for a vector store and for PDF, so both are needed.

### T36 hellm rag

Issue: #1

```text
hellm rag ingest PATH [--store DIR] [--embedding-model MODEL]
hellm rag chat [QUESTION] --model MODEL [--store DIR] [--top-k 4] [--json]
```

Without `QUESTION` the command reads questions in a loop until an empty line or Ctrl-D.

```python
# rag/pipeline.py
@dataclass(frozen=True)
class RagAnswer:
    text: str
    sources: list[Chunk]
def ingest(path: Path, store: Path) -> IngestReport: ...
def answer(question: str, *, model: str, store: Path, top_k: int = 4) -> RagAnswer: ...
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `HELLM_RAG_DIR` | `~/.local/share/hellmholtz/rag` | Default folder of the index |

## Inputs and outputs

Input files: `.pdf`, `.md`, `.txt`. Text is split with `split_document()` from `anonymizer/chunking.py`, with 2000 characters per chunk. Output of `rag chat`:

```text
ANSWER TEXT [1][2]

Sources:
[1] handbook.pdf, page 12
[2] notes/setup.md
```

The index stores the name of the embedding model and the length of its vectors.

## Invariants and error behaviour

- The sources that are printed are the chunks that were sent to the model. They are not taken from the answer.
- Ingesting a folder again replaces changed files, removes deleted ones and does not add duplicates. Unchanged files, recognised by a hash, are not embedded again.
- A file that cannot be read is skipped and listed with its reason. The exit code is 1 only if no file could be read. PR #21 hides such errors.
- A PDF without text is reported as "no text, probably scanned".
- A question against an index of another embedding model ends with an error that names both models.
- A missing or empty index ends with exit code 1 and names `hellm rag ingest`.
- If the extra is missing, the command names `pip install "hellmholtz[rag]"`. `hellm --help` works without it.
- The first ingest prints the provider that receives the document text.
- `embed()` for Blablador goes through `wait_turn()` and sends texts in batches.
- Text from documents is marked as data in the prompt.

## Limits

Targets, not measured:

- 1000 chunks are embedded within 10 minutes at the external rate limit.
- A search over 10000 chunks takes less than 1 second without the embedding request.
- `chromadb` and `pypdf` do not pull in `torch`. This has to be checked before the pull request.

## Tests to write

`tests/rag/` with a fake `embed` that counts words: `test_pdf_page_is_kept`, `test_ingest_twice_has_no_duplicates`, `test_changed_file_is_replaced`, `test_deleted_file_is_removed`, `test_bad_file_is_reported`, `test_wrong_embedding_model`, `test_sources_are_the_sent_chunks`. `tests/core/test_embeddings.py` with a fake client: batches, order, pacing. `tests/cli/test_rag.py`: both commands, empty index, missing extra.

How they run in CI: the `tests` job of `quality.yml` (PR #59) installs only `--extras mcp`, and `publish.yml` installs no extra. This task adds `--extras rag` to the `tests` and `typecheck` jobs of `quality.yml` and to the test job of `publish.yml`. The test files start with `pytest.importorskip("chromadb")`, so that a local run without the extra still works. In CI they have to run: the log of the `tests` job may not list them as skipped.

The PDF test uses a small PDF in `tests/rag/fixtures/`. The test for the missing extra hides the modules with `monkeypatch`, since they are installed in CI. T36 uses the same setup.

## Acceptance criteria

1. In an installation without the extra, `python -c "import hellmholtz.cli"` works and `hellm rag chat x --model y` names the extra.
2. A folder with one PDF, one Markdown and one text file gives three sources in the index. A question with words from the PDF returns its page.
3. Ingesting twice leaves the number of chunks unchanged and makes no second embedding call.
4. `hellm rag chat` prints "Sources:" with at least one entry.
5. `poetry show --tree` for the extra contains no `torch`.
6. T35: the `tests` job of `quality.yml` runs `tests/rag/` without a skip.
7. T36, live model run: a question about a document in the repository is answered with the right source. The pull request has the output.

## Non-goals

OCR, web pages, Word files, a server, ranking with a second model, chat history in the search, and the AnythingLLM client of PR #21.

## Open questions

- D8: own pipeline or LangChain/LlamaIndex, which store, and whether document text may go to Blablador for embedding.
- `docs/blablador-api.md` gives the vector length of `alias-embeddings` as 4096. The model registry has no such field. Whether the store handles this length well has to be tried first.
