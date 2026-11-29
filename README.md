# AI Scholar

AI Scholar is a research assistance prototype under development. It aims to help researchers explore scientific literature, understand previous work, compare experiments, identify limitations and potential research gaps, and find datasets and code through answers grounded in cited papers.

Researchers will be able to ask questions such as “What are the latest developments in this field?”, “How do these methods compare?”, and “Which datasets did these studies use?”. The planned retrieval-augmented generation (RAG) workflow will retrieve evidence from the stored collection and generate an answer with citations.

## Project status

The team has collected papers across **12 research topics** spanning energy forecasting, Arabic natural language processing, industrial computer vision, dentistry, cybersecurity, and education. The collected candidates are retained for the prototype. Collection-wide relevance screening and full-text preparation are subsequent development stages.

| Stage | Status |
| --- | --- |
| Topic configuration | Implemented |
| OpenAlex metadata collection | Implemented |
| Exact OpenAlex ID and DOI deduplication | Implemented |
| Resumable initial collection | Implemented |
| Initial collection across 12 topics | Completed by team members |
| Full-text acquisition | Planned next |
| Document parsing and table extraction | Planned |
| Search indexing and RAG | Planned |
| Research comparisons, historical graph, and interface | Planned |

The records contain metadata, available abstracts, references, and potential full-text links. Full-text acquisition and parsing are needed for detailed answers about methods, experiments, and results.

## Intended capabilities

- Explain research methods and summarize previous work.
- Describe recent developments within the dates and sources covered by the collection.
- Compare experiments with their datasets, baselines, metrics, and evaluation conditions.
- Surface reported limitations and potential gaps, checking whether later collected studies address them.
- Investigate conflicting findings while preserving differences in experimental setup.
- Show a topic's historical evolution through dated papers and documented relationships.
- Link to datasets, code, models, and supplements when available.
- Cite supporting passages and tables, and report insufficient evidence.

## Prototype topics

The team collected the following topics to develop and evaluate the pipeline across related and distinct research areas. Additional fields can be added through configuration.

| Field | Topic | Focus |
| --- | --- | --- |
| Machine learning for energy | Electricity demand forecasting | Predicting electricity consumption using historical usage, weather, and calendar data |
| Machine learning for energy | Solar power generation forecasting | Predicting solar output from weather conditions and past generation |
| Machine learning for energy | Wind power generation forecasting | Predicting wind output using wind conditions and generation histories |
| Arabic NLP | Sentiment analysis for Arabic dialects | Identifying opinions and sentiment in dialect text |
| Arabic NLP | Named entity recognition in Arabic dialect text | Identifying people, places, and organizations in informal Arabic |
| Arabic NLP | Arabic dialect-to-English translation | Translating dialect expressions while preserving meaning |
| Industrial computer vision | Surface defect detection | Locating scratches, cracks, and other manufacturing defects |
| Industrial computer vision | Visual anomaly detection with limited labeled data | Learning normal product appearance and flagging unusual patterns |
| Industrial computer vision | Defect segmentation | Identifying defective pixels to measure defect shape and extent |
| AI in dentistry | Dental diagnosis from OPG and intraoral X-rays | Detecting caries, periapical lesions, and periodontal bone loss |
| AI in cybersecurity | Network intrusion detection | Identifying suspicious traffic and potential attacks |
| AI in education | Student knowledge tracing | Estimating mastery and predicting responses from learning histories |

Each collection configuration defines topic IDs, search phrases, and inclusion/exclusion rules. The collector reads `configs/topics.json` by default and accepts other configurations through `--config`. It collects the topics listed in the selected file, so a contributor's configuration may cover a subset of the team-wide topics. Search matches remain unreviewed. Collection covers all publication years unless year bounds are configured.

## System pipeline

```mermaid
flowchart TD
    A[Topic configuration] --> B[Collect metadata through research APIs]
    B --> C[Normalize records and deduplicate]
    C --> D[Store metadata and original responses]
    D --> E[Acquire available full text and supplements]
    E --> F[Parse passages, tables, and source locations]
    F --> G[Build local search indexes]
    Q[Research question] --> R[Plan search and retrieve evidence]
    G --> R
    R --> S[Analyze and verify evidence]
    S --> T[Cited answers, comparisons, timeline, and resources]
```

External API access belongs to the collection workflow. The planned RAG workflow will answer from the indexed collection. Collection dates and evidence coverage will inform answers about recent work. Adding papers and refreshing the index will expand the material available for answers.

## Repository structure

```text
AI_Scholar/
  configs/
    topics.json                 # Topics, search phrases, and eligibility rules
  scripts/
    collect_metadata.py         # OpenAlex metadata collector
  data/                         # Generated locally and ignored by default
    candidates.jsonl            # Candidate metadata and topic assignments
    sync_state.json             # Per-query resume checkpoints
    raw/                        # Original OpenAlex JSON responses
    collection.log              # Optional redirected console output
  .gitignore
  README.md
```

This tree describes the collection component and its generated outputs. Team members can use separate configurations and output folders for their contributions. Future full-text, parsing, and RAG components will be added as they are implemented. Data is ignored by default. Collect it locally or restore the relevant team data folders.

## Setup and collection

The collector uses **Python 3.10+** and its standard library. It requires network access and an OpenAlex API key for cursor pagination beyond the first search page.

```powershell
git clone https://github.com/MariamElbadry/AI_Scholar.git
cd AI_Scholar
```

Create an OpenAlex account and obtain a verified API key through its settings. Set it in the current PowerShell session, then collect up to 1,200 candidates per topic.

```powershell
$env:OPENALEX_API_KEY = 'YOUR_OPENALEX_API_KEY'
python scripts/collect_metadata.py --limit 1200
```

For a smaller pilot or a separate team configuration, run one of these commands.

```powershell
python scripts/collect_metadata.py --limit 200
python scripts/collect_metadata.py --config path/to/team_topics.json --output data/team_collection --limit 200
```

To save progress messages and errors to a log, create the data folder first if needed.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
python -u scripts/collect_metadata.py --limit 1200 > data/collection.log 2>&1
```

The API key is sent in an authorization header. Keep it out of Git and shared logs. API quotas can apply.

### Collection behavior

- `--limit` controls the number of unique metadata candidates per topic. The default is 200. The configured `target_papers_per_topic` records the project goal and does not override this argument.
- Each topic's search phrases are processed in order, with up to 100 results per page.
- Matching OpenAlex IDs or normalized DOIs are merged, with retrieval provenance retained. One paper may have multiple topic assignments.
- Original responses are preserved. Candidate records are written before checkpoints, allowing replayed pages to be matched against saved records.
- Rerun with the same output folder to resume or increase the limit. Keep candidates and checkpoints together, and run one collector against the folder at a time.
- Use `--config path/to/topics.json` or `--output path/to/data` for alternate paths. Defaults resolve from the repository location. Explicit relative paths resolve from the current working directory.
- Existing metadata and screening fields are retained on resume. For a fresh discovery run, use a new output folder. Periodic revision syncing is planned separately.
- Temporary network failures and selected HTTP errors are retried. Queries may be exhausted or API access may prevent reaching the requested limit.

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
| `topic_ids`, `retrieval_matches`, `first_collected_at` | Topic assignments, query/source provenance, raw-response paths, and initial collection time |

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
