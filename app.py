"""Streamlit UI for the local Text-to-SQL RAG agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import AgentResponse, TextToSQLAgent, resolve_gemini_model
from database import DatabaseManager
from ingestion import load_csv_to_sqlite

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_CSV = PROJECT_ROOT / "sample_data.csv"
DEFAULT_DB_PATH = DATA_DIR / "app.db"


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "ingestion_meta": None,
        "db_manager": None,
        "agent": None,
        "preview_df": None,
        "last_uploaded_name": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _resolve_api_key() -> Optional[str]:
    """
    Resolve the Gemini API key from environment variables only.

    The UI intentionally does not accept API keys to reduce the risk of
    accidental leaks during screen sharing.
    """
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    return env_key or None


def _ingest_csv(csv_bytes: bytes, filename: str) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / filename
    csv_path.write_bytes(csv_bytes)
    return load_csv_to_sqlite(csv_path, DEFAULT_DB_PATH, if_exists="replace")


def _load_sample_dataset() -> dict[str, Any]:
    if not SAMPLE_CSV.is_file():
        raise FileNotFoundError(f"Sample dataset not found: {SAMPLE_CSV}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return load_csv_to_sqlite(SAMPLE_CSV, DEFAULT_DB_PATH, if_exists="replace")


def _build_agent(api_key: str) -> None:
    db_manager: DatabaseManager = st.session_state.db_manager
    st.session_state.agent = TextToSQLAgent(
        db_manager,
        google_api_key=api_key,
        model=resolve_gemini_model(),
    )


def _on_dataset_ready(meta: dict[str, Any], preview: pd.DataFrame) -> None:
    st.session_state.ingestion_meta = meta
    st.session_state.preview_df = preview
    st.session_state.db_manager = DatabaseManager(meta["db_path"])
    st.session_state.agent = None
    st.session_state.messages = []


def _render_sidebar() -> Optional[str]:
    """Sidebar for dataset controls only; API config stays in .env (not shown in UI)."""
    st.sidebar.header("Dataset")
    api_key = _resolve_api_key()

    uploaded = st.sidebar.file_uploader(
        "Upload CSV",
        type=["csv"],
        help="Builds a local SQLite database from your file.",
    )

    if st.sidebar.button("Load bundled sample data"):
        try:
            meta = _load_sample_dataset()
            preview = pd.read_csv(SAMPLE_CSV)
            _on_dataset_ready(meta, preview)
            st.sidebar.success(
                f"Loaded sample_data ({meta['row_count']} rows) "
                f"into table `{meta['table_name']}`."
            )
        except Exception as exc:
            st.sidebar.error(f"Sample load failed: {exc}")

    if uploaded is not None and uploaded.name != st.session_state.last_uploaded_name:
        try:
            meta = _ingest_csv(uploaded.getvalue(), uploaded.name)
            preview = pd.read_csv(DATA_DIR / uploaded.name)
            _on_dataset_ready(meta, preview)
            st.session_state.last_uploaded_name = uploaded.name
            st.sidebar.success(
                f"Ingested `{uploaded.name}` ({meta['row_count']} rows)."
            )
        except Exception as exc:
            st.sidebar.error(f"Upload failed: {exc}")

    return api_key


def _render_dataset_panel() -> None:
    meta = st.session_state.ingestion_meta
    preview = st.session_state.preview_df

    if meta is None or preview is None:
        st.info(
            "Upload a CSV or load the bundled sample dataset from the sidebar to begin."
        )
        return

    st.subheader("Dataset preview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", meta["row_count"])
    col2.metric("Columns", len(meta["columns"]))
    col3.metric("Table", meta["table_name"])
    st.dataframe(preview.head(10), use_container_width=True)

    with st.expander("Database schema"):
        st.code(st.session_state.db_manager.get_schema_description(), language="text")


def _render_chat_message(response: AgentResponse) -> None:
    payload = response.to_structured_dict()

    with st.chat_message("assistant"):
        st.markdown("**Thought process**")
        st.info(payload.get("thought") or "_No reasoning provided._")

        st.markdown("**SQL query**")
        sql = payload.get("sql_query", "")
        if sql:
            st.code(sql, language="sql")
        else:
            st.warning("_No SQL was generated._")

        if response.error:
            st.error(response.error)

        if response.rows:
            with st.expander("Query results", expanded=False):
                st.dataframe(pd.DataFrame(response.rows), use_container_width=True)

        st.markdown("**Answer**")
        st.success(payload.get("answer", ""))

        with st.expander("Structured JSON", expanded=False):
            st.json(payload)


def _handle_user_question(question: str, api_key: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.db_manager is None:
        error_response = AgentResponse(
            question=question,
            thought="",
            sql_query="",
            answer="Please load a dataset before asking questions.",
            error="No database loaded.",
        )
        st.session_state.messages.append(
            {"role": "assistant", "response": error_response}
        )
        _render_chat_message(error_response)
        return

    if not api_key:
        error_response = AgentResponse(
            question=question,
            thought="",
            sql_query="",
            answer="Server configuration is incomplete. Check the project `.env` file.",
            error="Missing API configuration.",
        )
        st.session_state.messages.append(
            {"role": "assistant", "response": error_response}
        )
        _render_chat_message(error_response)
        return

    if st.session_state.agent is None:
        _build_agent(api_key)

    with st.spinner("Analyzing your question..."):
        response: AgentResponse = st.session_state.agent.invoke(question)

    st.session_state.messages.append({"role": "assistant", "response": response})
    _render_chat_message(response)


def main() -> None:
    st.set_page_config(
        page_title="Text-to-SQL Agent",
        page_icon="🗃️",
        layout="wide",
    )
    _init_session_state()

    st.title("Text-to-SQL RAG Agent")
    st.caption(
        "Local SQLite · LangChain LCEL · Google Gemini · "
        "Upload CSV and chat with your data."
    )

    api_key = _render_sidebar()
    _render_dataset_panel()

    st.divider()
    st.subheader("Chat")

    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            _render_chat_message(message["response"])

    if prompt := st.chat_input("Ask a question about your data..."):
        _handle_user_question(prompt, api_key or "")


if __name__ == "__main__":
    main()
