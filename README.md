# AI Scholar

AI Scholar is a research assistance prototype under development. It aims to help researchers explore scientific literature, understand previous work, compare experiments, identify limitations and potential research gaps, and find datasets and code through answers grounded in cited papers.

## Start research chat on Windows

Install [Python 3.12 for Windows](https://www.python.org/downloads/windows/) with SQLite FTS5 and [Ollama for Windows](https://ollama.com/download/windows). Start Ollama. Open PowerShell in the cloned repository and run this command for both first setup and later launches.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

When startup finishes, open [Research chat](http://127.0.0.1:8000/ui/) and register or sign in. Keep the terminal open. Press Ctrl+C to stop. The execution policy option applies only to this PowerShell process.

### What setup does

1. Creates or reuses `$HOME\.venvs\ai-scholar-accounts`, checks Python 3.12 and FTS5, and installs `requirements-accounts.txt` there. Do not use or commit a repo-local `.venv`.
2. Downloads the team collection from Google Drive into `data/chunks/chunks.jsonl` if missing. Setup checks the SHA-256 of both downloads and existing files. A mismatch stops setup without replacing your copy.
3. Checks Ollama on this computer and pulls `qwen3:4b-instruct` if missing. Allow several GB for the first model download.
4. Builds or reuses `knowledge_base/chat-fts-v1.sqlite3` for 120,245 passages and starts the authenticated app on loopback. No PDF processing or corpus embedding is required.

### Options and troubleshooting

Append any of these options to the setup command.

- `-SetupOnly` prepares everything and exits before starting the app.
- `-PythonPath "C:\path\to\python.exe"` selects Python 3.12 when creating the environment. If an old environment is broken, rename it first.
- `-Chunks "C:\Downloads\chunks.jsonl"` supplies a local copy if Drive is blocked. A Google Drive file link also works. Alternatively set `AI_SCHOLAR_CHUNKS_SOURCE`. All sources must match the team checksum. If an existing copy differs, move it aside only after checking which version you need.
- If Ollama is unavailable, start it and retry. Set `AI_SCHOLAR_MODEL` to override the default model. If port 8000 is occupied, stop the previous app instance before rerunning setup.

All signed-in accounts on this computer share the papers. Each account sees its own chats and saved passages. The first registration inherits any pre-account chats. Protect the database and signing key under `backend/data`. Check important claims against the cited passages.

For an explicitly configured FAISS index, use the manual command below from a prepared environment. The team installer stops when custom index settings are present. Leave `SCHOLAR_EMBED_MODEL` unset for keyword search unless the original embedding model and row order are confirmed. Vector search also needs NumPy.

```powershell
& "$HOME\.venvs\ai-scholar-accounts\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

By default the local search requires a relevance score of at least `0.55`. The score is a search heuristic, not confidence that a passage supports a claim. `AI_SCHOLAR_LOCAL_MIN_RELEVANCE` can override it with a value in `(0, 1]`. Tune it with labelled queries against the team collection and any optional embedding model before deployment. Short excerpts under 40 characters are excluded at retrieval time; the verified corpus and its row order are unchanged. The current corpus covers 5,318 papers.

The standalone `scripts/serve_chat.py` preview has no accounts or persistent chat history.

### Answer routing

Every question goes through the same steps.

1. **Scope.** Questions outside AI research get the fixed out-of-scope reply and are never searched. Keyword rules decide clear cases. With `AI_SCHOLAR_SEMANTIC_SCOPE=true`, BGE-M3 accepts questions whose meaning is clearly closer to a research area than to an everyday topic, in Arabic or English. The Qwen gate decides the rest.
2. **Papers.** Arabic questions are translated into an English search query by Qwen. The paper search combines keywords (BM25) with optional BGE-M3 vectors and an optional reranker. Passages at or above the relevance floor are answered with citations.
3. **Web.** An in-scope question with no matching passage is searched on the web (`ddgs`, several engines in turn). The answer cites the web pages and says that they are not from the paper collection. Set `AI_SCHOLAR_ENABLE_WEB_SEARCH=false` to turn this off.
4. **General knowledge.** If the web returns nothing, Qwen answers from general AI knowledge and states that the answer is not from the paper collection.

### Optional semantic search and reranker

These features need extra packages and models (several GB) and work best on an NVIDIA GPU. Install them into the same environment as the app:

```powershell
& "$HOME\.venvs\ai-scholar-accounts\Scripts\python.exe" -m pip install -r requirements-search.txt
```

For a CUDA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first. Then add the settings you need to `.env` in the repository root. `.env` is not committed.

| Variable | Example | Effect |
|---|---|---|
| `SCHOLAR_BGE_DB` | `D:\AI Scholar\knowledge_base\embeddings\batch-5.sqlite3` | BGE-M3 embedding databases from `scripts/embeddings.py`, separated by `;`. Vectors are matched to `chunks.jsonl` by chunk ID and text hash; stale vectors are skipped. |
| `SCHOLAR_RERANKER` | `true` | Reranks the top 20 passages with `BAAI/bge-reranker-v2-m3` and uses its 0–1 score as relevance. |
| `AI_SCHOLAR_RERANK_THRESHOLD` | `0.7` | Relevance floor when the reranker is on. |
| `AI_SCHOLAR_SEMANTIC_SCOPE` | `true` | BGE-M3 scope check before the Qwen gate. It only accepts questions; it never rejects them. |
| `AI_SCHOLAR_WARM_UP` | `true` | Loads the search models at startup so the first question does not wait. |
| `HF_HUB_OFFLINE` | `1` | Use the downloaded models without contacting Hugging Face. |

On 32 labelled questions against the dialect papers (`batch-5`), the reranker at 0.7 separated answerable from unanswerable questions 16 of 16 each way, including 12 questions held out from tuning. Re-tune the floor on the full team collection before relying on it.

## Project status

The OpenAlex collector produces research metadata for AI papers published in 2025 and 2026. The prototype also includes scripts for full-text acquisition, parsing, chunking, and search.

## Intended capabilities

- Explain research methods and summarize previous work.
- Describe recent developments within the dates and sources covered by the collection.
- Compare experiments with their datasets, baselines, metrics, and evaluation conditions.
- Surface reported limitations and potential gaps, checking whether later collected studies address them.
- Investigate conflicting findings while preserving differences in experimental setup.
- Show a topic's historical evolution through dated papers and documented relationships.
- Link to datasets, code, models, and supplements when available.
- Cite supporting passages and tables, and report insufficient evidence.

## System pipeline

```mermaid
flowchart TD
    A[AI research areas and publication years] --> B[Collect metadata through research APIs]
    B --> C[Normalize records and deduplicate]
    C --> D[Store normalized metadata]
    D --> E[Acquire available full text and supplements]
    E --> F[Parse passages, tables, and source locations]
    F --> G[Build local search indexes]
    Q[Research question] --> R[Plan search and retrieve evidence]
    G --> R
    R --> S[Analyze and verify evidence]
    S --> T[Cited answers, comparisons, timeline, and resources]
```

External API access belongs to the collection workflow. The planned RAG workflow will answer from the indexed collection. Collection dates and evidence coverage will inform answers about recent work. Adding papers and refreshing the index will expand the material available for answers.

## Download the team metadata

Download `candidates.jsonl` from the [team Google Drive folder](https://drive.google.com/drive/folders/1otK7LhWERYrk1qeBesgFEeZTWSuJk9hF).
Create the `data/` directory at the repository root if needed and place the file at `data/candidates.jsonl`.

## Setup and collection

The metadata collector uses Python 3.10+ and the standard library. Copy a verified OpenAlex API key from your account settings and set it in your current PowerShell session.

```powershell
$env:OPENALEX_API_KEY = 'YOUR_OPENALEX_API_KEY'
python scripts/collect_metadata.py --limit 40000
```

The collector writes `data/candidates.jsonl`, the default candidate input for `scripts/acquire_pdfs.py`. To run a pilot in a separate directory:

```powershell
python scripts/collect_metadata.py --limit 32 --output data/openalex-pilot
```

- Queries alternate between 2025 and 2026 within each research area. Areas include general AI, NLP, computer vision (including CNNs), machine learning, generative AI, robotics, healthcare, manufacturing, speech and audio, multimodal AI, and trustworthy and explainable AI. Applied domains also include literature and digital humanities, education, finance, agriculture, and energy. Coverage depends on available search matches and overlap between areas.
- The publication date filters include both full calendar years. OpenAlex articles, reviews, and preprints are eligible, and all records are marked unreviewed.
- `--limit` sets a global cap across both years and all research areas. OpenAlex IDs and normalized DOIs are used to deduplicate. The collector saves metadata, abstracts and links when available, and the search that first found each paper.
- Progress is saved every 1,000 new records and when the collector exits normally or with an error. Rerun with the same output directory and cap to continue. The collector replays searches from the beginning and skips saved records. Run one collector per output directory.
- OpenAlex API limits and usage charges depend on your account. Exhausted searches can yield fewer records than the requested cap. See [OpenAlex authentication and rate limits](https://help.openalex.org/api/authentication/).

## Team PDF download

Use the same downloaded `data/candidates.jsonl` on every device. One coordinator initializes an existing team folder available locally through Google Drive for desktop. Set the path to that same shared folder on each device and make it available offline so verification can read the PDFs. The SHA-256 in `team_snapshot.json` pins the exact file and its order. With 40,000 candidates, batches 1 through 4 contain rows 1–10,000, 10,001–20,000, 20,001–30,000, and 30,001–40,000. Smaller snapshots are split into batches whose sizes differ by at most one. Use a new shared folder for a different candidate snapshot.

```powershell
$shared = 'G:\Shared drives\AI Scholar\PDF acquisition'
python .\scripts\acquire_team_pdfs.py --shared $shared init
```

Run `init` once, wait for its manifest to sync, and assign one person to each batch. On separate devices, run the same command with the assigned number and name.

```powershell
python .\scripts\acquire_team_pdfs.py --shared $shared download --batch 1 --member 'Mariam'
```

Each batch stores its PDFs and one atomic JSON result per paper in its own folder. Google Drive synchronization does not provide a distributed lock. Have only one writer per batch across all devices. For a handoff, stop the previous run, wait for its uploads and the next device's downloads to finish, then rerun the same batch with the new member name. The script validates stored PDFs by size and SHA-256 before skipping them, and automatically retries temporary errors and missing or invalid PDFs. Use `--retry-unavailable` to recheck previously unavailable results.

One coordinator can refresh the shared reference after synchronization. Close the CSV in Excel before replacing it.

```powershell
python .\scripts\acquire_team_pdfs.py --shared $shared report
```

`pdf_reference.csv` contains one row per candidate across all four batches, including `pending` rows. `has_open_pdf_link` describes the open PDF link in the metadata. `downloaded` means that the PDF was found and verified in the synced folder. The other statuses are `no_open_pdf`, `unavailable`, and `retryable_failure`. Paths are relative to the shared folder. Rows include the batch, source PDF links, last attempt time in UTC, member name, and errors. Regenerate the report after sync completes to reflect the latest files.

## Data schema

Each line of `data/candidates.jsonl` contains one JSON record.

| Fields | Contents |
| --- | --- |
| `paper_id`, `doi`, `source_ids` | Internal identifier, available DOI, and source identifiers |
| `title`, `abstract`, `authors` | Title, available abstract, and author names |
| `publication_date`, `source_updated_at`, `publication_type` | Dates and publication category |
| `is_retracted`, `referenced_works` | Source-reported retraction flag and referenced OpenAlex works |
| `locations` | Landing pages, PDF links, open-access flags, licenses, and version labels |
| `content_status`, `screening_status` | Currently `metadata_only` and `unreviewed` |
| `topic_ids`, `retrieval_matches`, `first_collected_at` | OpenAlex topic IDs, first matching research area and query, and initial collection time |

Some records lack abstracts, DOIs, or usable full-text links. Exact identifier matching may leave preprint and publication records that need later version reconciliation. Reviews can provide context, while experimental claims need evidence from the studies reporting those experiments.

## User accounts and chat history

The chat app (`backend/` + `ui/`) requires an account. Each user sees only their own chats.

- **Sign up / log in** with a username and password. Passwords are stored as bcrypt hashes. After login, the browser keeps a signed token (JWT, valid for 7 days) and sends it with every request.
- **History**: chats and messages are saved in the database with their dates. The sidebar groups chats by last activity (Today, Yesterday, Previous 7 days, Previous 30 days, then by month). Each answer keeps its sources, so an old chat reopens with its citations.
- **Search**: the sidebar box searches chat titles and message text across all of your chats. Clicking a result opens the chat at that message. **Find** (or Ctrl+F) searches inside the open chat. Search ignores letter case, Arabic diacritics and the variants أ/إ/آ/ا, ة/ه and ى/ي.
- **Existing chats**: the first account created becomes the admin and receives the chats that existed before accounts were added. The admin cannot see other users' chats.

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `AI_SCHOLAR_JWT_SECRET` | generated once into `backend/data/jwt_secret.txt` | Token signing secret. Set it explicitly on a shared server and keep it private. |
| `AI_SCHOLAR_TOKEN_DAYS` | `7` | Login lifetime in days |
| `AI_SCHOLAR_DATABASE_URL` | `sqlite:///./backend/data/ai_scholar.db` | Chat database (any SQLAlchemy URL) |

Run the tests with `python -m pytest tests -q`. They use temporary databases, sample papers and simulated model answers.

## Roadmap

1. Fetch accessible full text and supplements, preserving source URLs and versions and recording download outcomes.
2. Extract passages, tables, captions, and resource links with page, section, and table references.
3. Build local search indexes and evaluate retrieval for different research questions.
4. Generate cited answers and verify numeric results and source support.
5. Add experiment comparisons, gap analysis, historical graphs, and resource discovery.
6. Improve relevance screening, evaluate citation correctness, and implement periodic collection updates.

## OpenAlex references

- [Search API](https://help.openalex.org/api/searching/)
- [Pagination](https://help.openalex.org/api/paging/)
- [Authentication](https://help.openalex.org/api/authentication/)
