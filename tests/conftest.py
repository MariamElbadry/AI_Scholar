import os

# Keep a developer's .env from loading real search models into the tests.
# load_dotenv() does not override variables that are already set.
for name in ("SCHOLAR_BGE_DB", "SCHOLAR_RERANKER", "AI_SCHOLAR_SEMANTIC_SCOPE", "AI_SCHOLAR_WARM_UP"):
    os.environ[name] = ""
