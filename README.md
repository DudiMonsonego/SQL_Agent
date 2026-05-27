# Text-to-SQL RAG Agent

A production-style, **local**, and **cost-free** natural-language interface for querying CSV-backed data. Upload a dataset, ask questions in plain English, and receive agentic reasoning, the generated SQL, and a grounded natural-language answer.

Built for technical interviews: modular architecture, LangChain LCEL, security guardrails, and structured LLM outputs.

## Screenshots

### Dataset upload & preview

![Dataset upload and preview](screenshots/dataset_preview.png)

### Thought → SQL → Answer

![Thought SQL Answer](screenshots/query_answer.png)

## Project Overview

This application ingests a CSV file into a local SQLite database, inspects the live schema, and uses Google Gemini to translate user questions into safe `SELECT` queries. Results are executed against SQLite and summarized into a human-readable response. The entire stack runs on your machine—no cloud database or paid API tiers required beyond Gemini’s free tier.

## Features

- **Agentic reasoning** — Every response exposes the model’s plan (`thought`) before SQL is executed.
- **Structured LLM output** — Gemini returns Pydantic-validated JSON (`thought`, `sql_query`, `answer`) for reliable UI rendering.
- **SQL validation** — Read-only guardrails block `DROP`, `DELETE`, `UPDATE`, and other mutating statements.
- **Few-shot prompting** — Examples teach `COUNT`, `AVG`, `GROUP BY`, and related patterns aligned with your schema.
- **Modular codebase** — `ingestion.py`, `database.py`, `agent.py`, and `app.py` with clear separation of concerns.
- **Streamlit UI** — CSV upload, data preview, schema viewer, and chat interface.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Orchestration | LangChain (LCEL) + `langchain-classic` SQL chain fallback |
| LLM | Google Gemini (`langchain-google-genai`, free tier) |
| Database | SQLite (dynamic, from CSV) |
| Data loading | pandas + SQLAlchemy |
| Frontend | Streamlit |
| Config | python-dotenv |

## Installation

### Prerequisites

- Python 3.10+
- [Google AI Studio API key](https://aistudio.google.com/apikey) (free tier)

### Setup

```bash
git clone <your-repo-url>
cd SQL_Agent

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

copy .env.example .env   # Windows
# cp .env.example .env   # macOS/Linux
```

Edit `.env` and set your key:

```env
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

If you see `429 RESOURCE_EXHAUSTED`, wait a few minutes or try `gemini-2.0-flash-lite`.  
If you see `404 NOT_FOUND`, your model id is invalid/retired — use `gemini-2.5-flash`.

### Run the app

```bash
streamlit run app.py
```

1. Ensure `GOOGLE_API_KEY` is set in `.env`.
2. Click **Load bundled sample data** or upload a CSV.
3. Ask questions in the chat, e.g. *“What is the average unit price?”*

### Run tests

```bash
pytest tests/ -v
```

## How It Works

The pipeline follows a **schema-augmented Text-to-SQL** pattern (often described as RAG-style, because retrieval of schema context grounds the LLM):

```mermaid
flowchart TD
    A[CSV Upload] --> B[ingestion.py]
    B --> C[(SQLite DB)]
    C --> D[database.py: schema introspection]
    D --> E[agent.py: few-shot + schema prompt]
    E --> F[Gemini: structured thought + SQL]
    F --> G[validate_read_only_query]
    G --> H[Execute SELECT]
    H --> I[Gemini: structured answer]
    I --> J[Streamlit UI]
```

1. **Ingestion** — `ingestion.py` loads the CSV into SQLite and returns table metadata.
2. **Schema grounding** — `DatabaseManager` builds a text schema description injected into the system prompt.
3. **SQL generation** — Few-shot examples + `with_structured_output(SQLPlan)` produce `thought` and `sql_query`.
4. **Security** — `validate_read_only_query()` rejects destructive or multi-statement SQL.
5. **Execution** — Results are fetched with an automatic row limit.
6. **Answer synthesis** — A second structured call produces the final `answer` from query results.
7. **UI** — `app.py` displays thought, SQL, optional result table, and the answer.

## Design Decisions

### Why SQLite?

- **Local and free** — No hosted database costs or network latency for interviews and demos.
- **Zero ops** — A single `.db` file is created automatically from any CSV.
- **Portable** — Easy to reset, version-control sample data separately, and run offline after ingestion.

### Why Google Gemini?

- **Free tier** — Suitable for portfolio and interview projects without a credit card-heavy stack.
- **Fast responses** — Default `gemini-2.5-flash`; override via `GEMINI_MODEL` (see [supported models](https://ai.google.dev/gemini-api/docs/models)).
- **Structured output** — Native JSON / schema binding via `with_structured_output` improves parsing reliability versus free-form text.

## Project Structure

```
SQL_Agent/
├── agent.py           # LangChain LCEL agent and structured outputs
├── app.py             # Streamlit UI
├── database.py        # Schema introspection and safe query execution
├── ingestion.py       # CSV → SQLite ingestion
├── sample_data.csv    # Bundled demo dataset
├── requirements.txt
├── tests/
│   └── test_database.py
└── .env.example
```

## License

MIT (or specify your preferred license).
