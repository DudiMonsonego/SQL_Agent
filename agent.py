"""LangChain LCEL agent for Text-to-SQL with structured thought, SQL, and answers."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

try:
    from langchain.chains import create_sql_query_chain
except ImportError:  # LangChain 1.x: SQL chain lives in langchain-classic
    from langchain_classic.chains.sql_database.query import create_sql_query_chain

from langchain_community.utilities import SQLDatabase
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from database import DatabaseManager, UnsafeQueryError

# Override with GEMINI_MODEL in .env. Avoid retired ids (e.g. gemini-1.5-flash).
DEFAULT_MODEL = "gemini-2.5-flash"

# Tried automatically when the preferred model returns 404 NOT_FOUND.
FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
)

T = TypeVar("T")

# Few-shot examples match sample_data.csv (table: sample_data).
FEW_SHOT_EXAMPLES = [
    {
        "input": "How many orders are in the database?",
        "thought": (
            "The user wants a total row count. I will use COUNT(*) on sample_data."
        ),
        "sql_query": "SELECT COUNT(*) AS order_count FROM sample_data",
    },
    {
        "input": "What is the average unit price across all products?",
        "thought": "This requires AVG on the unit_price column.",
        "sql_query": "SELECT AVG(unit_price) AS avg_unit_price FROM sample_data",
    },
    {
        "input": "Show total quantity sold per region.",
        "thought": "I need SUM(quantity) grouped by region.",
        "sql_query": (
            "SELECT region, SUM(quantity) AS total_quantity "
            "FROM sample_data GROUP BY region ORDER BY total_quantity DESC"
        ),
    },
    {
        "input": "Who is the top sales rep by number of orders?",
        "thought": "Count orders per sales_rep and return the top row.",
        "sql_query": (
            "SELECT sales_rep, COUNT(*) AS order_count "
            "FROM sample_data GROUP BY sales_rep "
            "ORDER BY order_count DESC LIMIT 1"
        ),
    },
]


class SQLPlan(BaseModel):
    """Structured LLM output for reasoning and SQL generation."""

    thought: str = Field(description="Step-by-step reasoning and query plan.")
    sql_query: str = Field(description="A single SQLite SELECT statement.")


class AnswerOutput(BaseModel):
    """Structured LLM output for the final natural-language answer."""

    answer: str = Field(description="Concise answer grounded in the query results.")


class AgentStructuredOutput(BaseModel):
    """
    Canonical JSON shape exposed to the UI and API consumers.

    The answer field is populated after SQL execution and answer synthesis.
    """

    thought: str
    sql_query: str
    answer: str

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return self.model_dump_json(indent=2)


@dataclass
class AgentResponse:
    """End-to-end agent result returned to the UI."""

    question: str
    thought: str
    sql_query: str
    answer: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    structured: Optional[AgentStructuredOutput] = None

    @property
    def success(self) -> bool:
        return self.error is None

    def to_structured_dict(self) -> dict[str, str]:
        """Return the three core fields as a plain dictionary."""
        if self.structured is not None:
            return self.structured.model_dump()
        return {
            "thought": self.thought,
            "sql_query": self.sql_query,
            "answer": self.answer,
        }


def resolve_gemini_model() -> str:
    """Return the Gemini model id from the environment or the project default."""
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def resolve_model_candidates(preferred: Optional[str] = None) -> list[str]:
    """Build an ordered list of models to try (preferred first, then fallbacks)."""
    primary = (preferred or resolve_gemini_model()).strip() or DEFAULT_MODEL
    candidates = [primary]
    for model in FALLBACK_MODELS:
        if model not in candidates:
            candidates.append(model)
    return candidates


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Detect Gemini quota / rate-limit failures."""
    message = str(exc).upper()
    return any(
        token in message
        for token in ("429", "RESOURCE_EXHAUSTED", "QUOTA", "RATE LIMIT", "RATE_LIMIT")
    )


def _is_model_not_found_error(exc: BaseException) -> bool:
    """Detect invalid or retired Gemini model ids."""
    message = str(exc).upper()
    return "404" in message or "NOT_FOUND" in message


def _format_llm_error(exc: BaseException) -> str:
    """Return a user-friendly message for common LLM failures."""
    if _is_rate_limit_error(exc):
        model = resolve_gemini_model()
        return (
            f"Gemini API quota or rate limit exceeded for model `{model}`. "
            "Wait a few minutes and try again, check usage at https://ai.dev/rate-limit, "
            "or set `GEMINI_MODEL=gemini-2.5-flash` (or `gemini-2.0-flash-lite`) in your `.env` file."
        )
    if _is_model_not_found_error(exc):
        return (
            "The configured Gemini model was not found (it may be retired). "
            f"Set `GEMINI_MODEL` to a supported id such as `gemini-2.5-flash` or "
            f"`gemini-2.0-flash-lite`. See https://ai.google.dev/gemini-api/docs/models"
        )
    return f"LLM error: {exc}"


def _invoke_with_retry(call: Callable[[], T], *, max_attempts: int = 3) -> T:
    """Retry transient Gemini rate-limit errors with exponential backoff."""
    last_error: Optional[BaseException] = None
    for attempt in range(max_attempts):
        try:
            return call()
        except BaseException as exc:
            last_error = exc
            if not _is_rate_limit_error(exc) or attempt >= max_attempts - 1:
                raise
            time.sleep(2 ** attempt * 2)
    assert last_error is not None
    raise last_error


def _extract_sql_from_text(text: str) -> str:
    """Extract SQL from fenced code blocks or a SQL: labeled section."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    labeled = re.search(r"SQL:\s*(.+)", text, flags=re.DOTALL | re.IGNORECASE)
    if labeled:
        candidate = labeled.group(1).strip()
        if candidate.startswith("```"):
            return _extract_sql_from_text(candidate)
        return candidate.strip().rstrip(";")

    return text.strip().rstrip(";")


def _extract_thought_from_text(text: str) -> str:
    """Extract thought section from free-form LLM output."""
    match = re.search(
        r"Thought:\s*(.*?)(?=SQL:|```|$)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return "No explicit thought provided by the model."


def _coerce_sql_plan(raw: Any) -> SQLPlan:
    """Normalize structured or string LLM output into SQLPlan."""
    if isinstance(raw, SQLPlan):
        return raw
    if isinstance(raw, AIMessage):
        content = raw.content
        if isinstance(content, list):
            content = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        raw = content
    if isinstance(raw, dict):
        return SQLPlan.model_validate(raw)

    text = str(raw)
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return SQLPlan.model_validate(payload)
    except (json.JSONDecodeError, ValueError):
        pass

    return SQLPlan(
        thought=_extract_thought_from_text(text),
        sql_query=_extract_sql_from_text(text),
    )


def _coerce_answer_output(raw: Any) -> AnswerOutput:
    """Normalize structured or string LLM output into AnswerOutput."""
    if isinstance(raw, AnswerOutput):
        return raw
    if isinstance(raw, dict):
        return AnswerOutput.model_validate(raw)

    text = str(raw).strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, dict) and "answer" in payload:
            return AnswerOutput.model_validate(payload)
    except (json.JSONDecodeError, ValueError):
        pass

    return AnswerOutput(answer=text)


def _format_rows_for_prompt(rows: list[dict[str, Any]], max_rows: int = 20) -> str:
    """Serialize query results for the answer-synthesis prompt."""
    if not rows:
        return "No rows returned."
    preview = rows[:max_rows]
    lines = [json.dumps(row, default=str) for row in preview]
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows truncated)")
    return "\n".join(lines)


def _build_structured_llm(
    llm: ChatGoogleGenerativeAI,
    schema: type[BaseModel],
) -> Any:
    """
    Prefer native structured output; fall back to PydanticOutputParser binding.
    """
    if hasattr(llm, "with_structured_output"):
        try:
            return llm.with_structured_output(schema)
        except (NotImplementedError, TypeError, ValueError):
            pass

    parser = PydanticOutputParser(pydantic_object=schema)
    return llm | parser


def _build_few_shot_prompt() -> FewShotChatMessagePromptTemplate:
    example_prompt = ChatPromptTemplate.from_messages(
        [
            ("human", "{input}"),
            (
                "ai",
                '{{"thought": "{thought}", "sql_query": "{sql_query}"}}',
            ),
        ]
    )
    return FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=FEW_SHOT_EXAMPLES,
    )


def _build_sql_generation_prompt(
    few_shot: FewShotChatMessagePromptTemplate,
) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert SQLite analyst.

Rules:
- Use ONLY tables and columns from the schema below. Never invent tables or columns.
- Return exactly one read-only SELECT statement in sql_query.
- No INSERT, UPDATE, DELETE, DROP, or DDL.

Database schema:
{schema}
""",
            ),
            few_shot,
            ("human", "{question}"),
        ]
    )


def _build_answer_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a helpful data analyst. Given a user question, SQL, and results,
produce a concise natural-language answer grounded in the data.
If the result set is empty, say so clearly.
""",
            ),
            (
                "human",
                """Question: {question}

SQL executed:
{sql}

Results:
{results}

Respond with a JSON object containing a single key "answer".""",
            ),
        ]
    )


def _build_agent_response(
    question: str,
    thought: str,
    sql_query: str,
    answer: str,
    *,
    rows: Optional[list[dict[str, Any]]] = None,
    error: Optional[str] = None,
) -> AgentResponse:
    """Construct AgentResponse with a consistent structured payload."""
    structured = AgentStructuredOutput(
        thought=thought,
        sql_query=sql_query,
        answer=answer,
    )
    return AgentResponse(
        question=question,
        thought=thought,
        sql_query=sql_query,
        answer=answer,
        rows=rows or [],
        error=error,
        structured=structured,
    )


class TextToSQLAgent:
    """
    Text-to-SQL agent combining few-shot prompting, LCEL, and guarded execution.

    Uses Gemini structured output (or PydanticOutputParser fallback) for reliable
    JSON fields. Falls back to create_sql_query_chain when SQL generation fails.
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        google_api_key: str,
        model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> None:
        self.db_manager = db_manager
        self.google_api_key = google_api_key
        self.temperature = temperature
        self._model_candidates = resolve_model_candidates(model)
        self._configure_model(self._model_candidates[0])

    def _configure_model(self, model: str) -> None:
        """Rebuild LangChain runnables for a specific Gemini model id."""
        self.model = model
        db_manager = self.db_manager

        self._llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=self.google_api_key,
            temperature=self.temperature,
        )
        self._sql_db = SQLDatabase.from_uri(
            f"sqlite:///{db_manager.db_path.as_posix()}"
        )
        self._fallback_sql_chain = create_sql_query_chain(self._llm, self._sql_db)

        structured_sql_llm = _build_structured_llm(self._llm, SQLPlan)
        few_shot = _build_few_shot_prompt()
        sql_prompt = _build_sql_generation_prompt(few_shot)
        self._sql_generation_chain = (
            {
                "schema": lambda _: db_manager.get_schema_description(),
                "question": RunnablePassthrough(),
            }
            | sql_prompt
            | structured_sql_llm
            | RunnableLambda(_coerce_sql_plan)
        )

        structured_answer_llm = _build_structured_llm(self._llm, AnswerOutput)
        answer_prompt = _build_answer_prompt()
        self._answer_chain = (
            answer_prompt | structured_answer_llm | RunnableLambda(_coerce_answer_output)
        )

    def _with_model_fallback(self, operation: Callable[[], T]) -> T:
        """Try alternate Gemini models when the API returns 404 NOT_FOUND."""
        last_error: Optional[BaseException] = None
        for candidate in self._model_candidates:
            if candidate != self.model:
                self._configure_model(candidate)
            try:
                return operation()
            except BaseException as exc:
                last_error = exc
                if _is_model_not_found_error(exc):
                    continue
                raise
        assert last_error is not None
        raise last_error

    def _generate_sql_plan(self, question: str) -> SQLPlan:
        def _primary() -> SQLPlan:
            plan = _invoke_with_retry(
                lambda: self._sql_generation_chain.invoke(question)
            )
            if not plan.sql_query or not plan.sql_query.strip():
                raise ValueError("Structured SQL generation returned an empty sql_query.")
            return plan

        try:
            return self._with_model_fallback(_primary)
        except BaseException as exc:
            if _is_rate_limit_error(exc) or _is_model_not_found_error(exc):
                raise

            def _fallback() -> SQLPlan:
                raw_sql = _invoke_with_retry(
                    lambda: self._fallback_sql_chain.invoke({"question": question})
                )
                sql = _extract_sql_from_text(str(raw_sql)).strip()
                if not sql:
                    raise ValueError("Fallback SQL generation returned an empty query.")
                return SQLPlan(
                    thought=(
                        "Primary structured generation failed or returned empty sql_query; "
                        f"used create_sql_query_chain fallback (model: {self.model})."
                    ),
                    sql_query=sql,
                )

            return self._with_model_fallback(_fallback)

    def _synthesize_answer(
        self,
        question: str,
        sql: str,
        rows: list[dict[str, Any]],
    ) -> AnswerOutput:
        def _run() -> AnswerOutput:
            return _invoke_with_retry(
                lambda: self._answer_chain.invoke(
                    {
                        "question": question,
                        "sql": sql,
                        "results": _format_rows_for_prompt(rows),
                    }
                )
            )

        return self._with_model_fallback(_run)

    def invoke(self, question: str) -> AgentResponse:
        """
        Run the full Text-to-SQL pipeline for a natural-language question.

        Returns:
            AgentResponse including structured thought, sql_query, and answer.
        """
        question = question.strip()
        if not question:
            return _build_agent_response(
                "",
                "",
                "",
                "Please enter a question.",
                error="Empty question.",
            )

        try:
            plan = self._generate_sql_plan(question)
        except BaseException as exc:
            friendly = _format_llm_error(exc)
            return _build_agent_response(
                question,
                "Failed to generate a query plan.",
                "",
                friendly,
                error=friendly,
            )

        thought = plan.thought.strip()
        sql_query = plan.sql_query.strip()

        try:
            rows = self.db_manager.execute_query(sql_query)
        except UnsafeQueryError as exc:
            return _build_agent_response(
                question,
                thought,
                sql_query,
                "The generated query was blocked by security policy.",
                error=str(exc),
            )
        except (SQLAlchemyError, ValueError) as exc:
            return _build_agent_response(
                question,
                thought,
                sql_query,
                "The query could not be executed. Try rephrasing your question.",
                error=f"SQL execution error: {exc}",
            )

        try:
            answer_output = self._synthesize_answer(question, sql_query, rows)
            answer = answer_output.answer.strip()
        except BaseException as exc:
            friendly = _format_llm_error(exc)
            return _build_agent_response(
                question,
                thought,
                sql_query,
                friendly,
                rows=rows,
                error=friendly,
            )

        return _build_agent_response(
            question,
            thought,
            sql_query,
            answer,
            rows=rows,
        )
