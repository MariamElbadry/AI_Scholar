# AI Scholar

AI Scholar is a research assistance prototype under development. It aims to help researchers explore scientific literature, understand previous work, compare experiments, identify limitations and potential research gaps, and find datasets and code through answers grounded in cited papers.

Researchers will be able to ask questions such as “What are the latest developments in this field?”, “How do these methods compare?”, and “Which datasets did these studies use?”. The planned retrieval-augmented generation (RAG) workflow will retrieve evidence from the stored collection and generate an answer with citations.

## Start research chat with accounts

Use Python 3.12 with SQLite FTS5. Start Ollama with the local model `qwen3:4b-instruct` available. Run these PowerShell commands from the repository root. Skip the first two commands if you already have the account environment.

```powershell
python -m venv "$HOME\.venvs\ai-scholar-accounts"
& "$HOME\.venvs\ai-scholar-accounts\Scripts\python.exe" -m pip install -r requirements-accounts.txt
& "$HOME\.venvs\ai-scholar-accounts\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [Research chat](http://127.0.0.1:8000/ui/) and register or sign in. All accounts can search the shared research papers. Conversations and their saved passages belong to the signed-in account. Keep the server on loopback and protect the local database and signing key. The first registration inherits any pre-account chats.

Place the collection at `data/chunks/chunks.jsonl` under the repository root. The first search builds or reuses `knowledge_base/chat-fts-v1.sqlite3`. Only paper text and titles enter that index. The account service uses a registered retriever or explicitly configured FAISS index in preference to this collection. It does not fall back to web search or an unsupported model answer. Check claims against the linked passages. Citation checks verify numbers, not scientific accuracy.

Set `AI_SCHOLAR_MODEL` to override the Ollama chat model. Keep `SCHOLAR_EMBED_MODEL` unset for keyword search unless the original embedding model and row order are confirmed. Vector search also needs NumPy. The standalone `scripts/serve_chat.py` preview has no accounts or persistent chat history.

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
