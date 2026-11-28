# AI Scholar

## Step 2 — collect candidate metadata

This starter uses Python 3.10+ and its standard library. It searches OpenAlex for dental radiograph diagnosis with AI, network intrusion detection with AI, and student knowledge tracing. Add topics by editing `configs/topics.json`.

From the repository root, run:

```powershell
python scripts/collect_metadata.py --limit 200
```

To collect only one topic:

```powershell
python scripts/collect_metadata.py --topic dental_diagnosis_ai --limit 200
```

Basic queries can work without an OpenAlex API key. Cursor pagination after the first page requires a key. Set your own verified key in the PowerShell session before running a larger collection:

```powershell
$env:OPENALEX_API_KEY = 'YOUR_KEY'
python scripts/collect_metadata.py --limit 1000
```

Get a key through OpenAlex account settings. The collector sends it as an Authorization header and does not save it in data or checkpoints. API quotas can still apply.

## Project layout

```text
AI_Scholar/
  configs/
    topics.json
  scripts/
    collect_metadata.py
  data/                       # Local data, excluded from Git
    candidates.jsonl
    sync_state.json
    raw/
  .gitignore
  README.md
```

The default configuration and data paths resolve from the repository location, so they also work when the script is launched from another directory. Custom `--config` and `--output` paths are relative to the current working directory.

## Pilot collection

The saved pilot contains 200 unreviewed candidates for each of the three topics, totaling 600 unique records. It uses all publication years and includes both original studies and reviews. Candidate metadata and raw API responses are available locally in `data/`. The next step is relevance screening, followed by full-text acquisition and parsing.

## Outputs

- `data/candidates.jsonl` holds unique candidate records with topic assignments, metadata, abstract when available, and potential full-text locations.
- `data/raw/` preserves the original API responses. This folder contains metadata responses at this stage.
- `data/sync_state.json` stores search cursors for resuming an initial collection.

Records are deduplicated by exact OpenAlex ID or normalized DOI. Distinct preprints and journal papers without a shared identifier still need version matching during screening. Topic assignments indicate search matches. Every record starts as `unreviewed`; inclusion and exclusion rules are for the next screening step and are not automatically applied here. Missing abstracts and links remain missing.

The default pilot requests up to 200 candidates per topic. `target_papers_per_topic` in the config describes the eventual screened-paper goal, whereas `--limit` controls this metadata batch. Neither hitting the limit nor finding a PDF link establishes 1,000 usable full-text papers. Widening a candidate batch can help if many candidates are rejected.

Rerun with the same output folder to resume or increase the limit. Run only one collector against an output folder at a time. Keep the candidates file and its checkpoints together. Existing metadata and screening decisions are retained on resume. To perform a fresh discovery run later, use a new output folder. These cursors resume backfills; a scheduled revision/update sync is a later step.

After collection, review relevance, match versions, fetch accessible full text, and parse it before indexing for RAG. RAG will query the local collection. External API access belongs to this collector.

## API references

- [OpenAlex search](https://help.openalex.org/api/searching/)
- [OpenAlex pagination](https://help.openalex.org/api/paging/)
- [OpenAlex authentication](https://help.openalex.org/api/authentication/)
