# AI Scholar

AI Scholar is a research assistance prototype under development. It aims to help researchers explore scientific literature, understand previous work, compare experiments, identify limitations and potential research gaps, and find datasets and code through answers grounded in cited papers.

Researchers will be able to ask questions such as “What are the latest developments in this field?”, “How do these methods compare?”, and “Which datasets did these studies use?”. The planned retrieval-augmented generation (RAG) workflow will retrieve evidence from the stored collection and generate an answer with citations.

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
