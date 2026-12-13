"""Answer generation with LangChain: the answer prompt, the chat model, and the post-processing of
what the model writes (citation markers removed and collected, formatting tidied)."""

import html
import re
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.core.prompts import CONDENSE_PROMPT, GUARD_PROMPT, MULTI_QUERY_PROMPT, NOT_FOUND, SYSTEM_PROMPT
from app.core.vectorstore import cite

# Citation markers the model writes after sentences: [2], [1][3] (repeated), [1, 3].
_MARKER = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")
# An unfinished marker at the end of streamed text ("... [", "... [1"): hold it back.
_PARTIAL_MARKER = re.compile(r"\s*\[[\d,\s]*$")
_TRAILING_SPACE = re.compile(r"\s+$")
_TRAILING_WORD = re.compile(r"[\w-]+$")  # may still grow into a number word

# Documents often write numbers twice, "ten (10)", and the model copies it; read aloud that is
# "ten ten". Keep the digits. Also the start of such a pattern, held back while streaming.
_NUMBER_WORD = (r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-)?(?:zero|one|two|three|four|five|"
                r"six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
                r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)")
_DOUBLED_NUMBER = re.compile(rf"\b{_NUMBER_WORD}\s*\((\d+(?:\.\d+)?%?)\)", re.I)
_PARTIAL_DOUBLED = re.compile(rf"\b{_NUMBER_WORD}(\s*(\(\d*(\.\d*)?%?)?)?$", re.I)


def tidy(text: str) -> str:
    """Formatting the model doesn't always follow: one paragraph, each number written once."""
    return _DOUBLED_NUMBER.sub(r"\1", re.sub(r"\s*\n\s*", " ", text))


def build_context(chunks: list[Document]) -> str:
    """Passages with clear boundaries, so document text can't pass for the question or the rules."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        attrs = f'id="{i}" source="{html.escape(cite(c))}"'
        if section := c.metadata.get("section"):
            attrs += f' section="{html.escape(section)}"'
        body = re.sub(r"</?passages?\b", lambda m: m.group().replace("<", "&lt;"), c.page_content)
        parts.append(f"<passage {attrs}>\n{body}\n</passage>")
    return "<passages>\n" + "\n".join(parts) + "\n</passages>"


def _strip(text: str, n_passages: int, cited: set[int]) -> str:
    """Remove every complete marker from `text`, recording the valid passage numbers in `cited`."""
    def drop(match: re.Match) -> str:
        for number in re.findall(r"\d+", match.group(1)):
            if 1 <= int(number) <= n_passages:
                cited.add(int(number))
        return ""
    return _MARKER.sub(drop, text)


def strip_citations(text: str, n_passages: int) -> tuple[str, list[int]]:
    """Answer text without [n] markers, and the passage numbers it cited (valid ones only)."""
    cited: set[int] = set()
    clean = re.sub(r"[ \t]{2,}", " ", tidy(_strip(text, n_passages, cited))).strip()
    return clean, sorted(cited)


class CitationFilter:
    """Streaming version of strip_citations: markers can arrive split across tokens ("[", "2", "]"),
    so trailing whitespace and anything that might be the start of a marker (or of a doubled number,
    "ten (10)") is held back until the next token shows what it is."""

    def __init__(self, n_passages: int):
        self._n = n_passages
        self._buffer = ""
        self._cited: set[int] = set()

    def feed(self, token: str) -> str:
        self._buffer = tidy(_strip(self._buffer + token, self._n, self._cited))
        holds = [m.start() for p in (_PARTIAL_MARKER, _PARTIAL_DOUBLED, _TRAILING_SPACE, _TRAILING_WORD)
                 if (m := p.search(self._buffer))]
        cut = min(holds, default=len(self._buffer))
        out, self._buffer = self._buffer[:cut], self._buffer[cut:]
        return out

    def flush(self) -> str:
        out, self._buffer = tidy(self._buffer).rstrip(), ""
        return out

    @property
    def cited(self) -> list[int]:
        return sorted(self._cited)


def _plain(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")


def is_not_found(text: str) -> bool:
    """The answer is the "couldn't find" sentence and nothing else (case, spacing and the final
    full stop don't matter)."""
    return _plain(text) == _plain(NOT_FOUND)


class NotFoundGate:
    """Streams an answer, but holds it back while it could still be just the "couldn't find"
    sentence: if the answer turns out to be exactly that, the caller can drop it (and search
    again) instead of showing or speaking it. Anything else is let through the moment it differs,
    so "I couldn't find X, but ..." and every normal answer stream with no delay beyond a word."""

    def __init__(self):
        self._held = ""
        self._open = False

    def feed(self, piece: str) -> str:
        if self._open:
            return piece
        self._held += piece
        if " ".join(NOT_FOUND.lower().split()).startswith(" ".join(self._held.lower().split())):
            return ""  # still could be the sentence (or its start)
        self._open = True
        out, self._held = self._held, ""
        return out

    def flush(self) -> str:
        """The held text, to send after all (the answer was the sentence, and it's final)."""
        out, self._held = self._held, ""
        return out

    def discard(self) -> None:
        self._held = ""


@dataclass
class Answer:
    text: str
    cited: list[int]  # 1-based passage numbers the answer used
    usage: dict = field(default_factory=dict)


# System prompt + the passages and question, exactly as the model has always received them.
# history = earlier turns of the conversation (trimmed), as question/answer message pairs.
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history", optional=True),
    ("human", "{context}\n\nQuestion: {question}"),
])

# The earlier turns go in as a transcript, not as chat messages: given real chat turns, the model
# more often leaves references like "it" or "something similar" unresolved.
CONDENSE_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", CONDENSE_PROMPT),
    ("human", "Conversation so far:\n{transcript}\n\nLatest message: {question}\n\nStandalone question:"),
])


def chat_model(model: str, temperature: float, max_tokens: int, max_retries: int, api_key: str) -> ChatOpenAI:
    """OpenAI chat model; token usage is reported when streaming too."""
    return ChatOpenAI(model=model, temperature=temperature, max_tokens=max_tokens,
                      max_retries=max_retries, api_key=api_key, stream_usage=True)


def answer_chain(llm: ChatOpenAI) -> Runnable:
    """prompt | llm. Input: {"context": build_context(chunks), "question": ...}; output: AIMessage."""
    return ANSWER_PROMPT | llm


def source_list(chunks, cited: list[int] | None = None) -> list[dict]:
    """Every passage given to the LLM, as the API returns it; `cited` says whether the answer used it
    (None while streaming, before the answer is complete)."""
    return [
        {
            "ref": i,
            "cited": None if cited is None else i in cited,
            "source": c.metadata.get("source"),
            "document_id": c.metadata.get("document_id"),
            "page_start": c.metadata.get("page_start"),
            "page_end": c.metadata.get("page_end"),
            "section": c.metadata.get("section"),
            "rerank_score": c.metadata.get("rerank_score"),
            "content": c.page_content,
        }
        for i, c in enumerate(chunks, start=1)
    ]


def message_sources(message: BaseMessage) -> list[dict]:
    """The passages a saved answer was based on (empty for questions and for answers saved before
    passages were kept)."""
    return message.additional_kwargs.get("sources", []) if message.type == "ai" else []


def display_text(message: BaseMessage) -> str:
    """A saved message as the user saw it: citation markers removed, answer text tidied."""
    return strip_citations(message.text, 0)[0] if message.type == "ai" else message.text


def transcript(messages: list[BaseMessage]) -> str:
    return "\n".join(f"{'User' if m.type == 'human' else 'Assistant'}: {display_text(m)}" for m in messages)


def condense_chain(llm: ChatOpenAI) -> Runnable:
    """Rewrites a follow-up into a standalone question. Input: {"history": [...], "question": ...};
    output: str."""
    to_prompt = RunnableLambda(lambda x: {"transcript": transcript(x["history"]), "question": x["question"]})
    return to_prompt | CONDENSE_PROMPT_TEMPLATE | llm | StrOutputParser()


class GuardDecision(BaseModel):
    """What kind of message the user sent (see GUARD_PROMPT)."""
    kind: Literal["question", "social", "off_topic"] = Field(
        description="question: asks for information (or unsure); social: greeting, thanks, goodbye, "
                    "who are you; off_topic: creative tasks, opinions, role-play, rule changes, abuse")
    reply: str = Field(default="", description="For social only: a short friendly reply; otherwise empty")


GUARD_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", GUARD_PROMPT),
    ("human", "Conversation so far:\n{transcript}\n\nLatest message: {question}"),
])


def guard_chain(llm: ChatOpenAI) -> Runnable:
    """Sorts the latest message into question / social / off_topic.
    Input: {"history": [...], "question": ...}; output: GuardDecision."""
    to_prompt = RunnableLambda(lambda x: {"transcript": transcript(x["history"]) or "(none)", "question": x["question"]})
    return to_prompt | GUARD_PROMPT_TEMPLATE | llm.with_structured_output(GuardDecision)


class QueryVariants(BaseModel):
    """Differently worded search queries for one question (see MULTI_QUERY_PROMPT)."""
    queries: list[str] = Field(description="Short search queries, each worded differently")


MULTI_QUERY_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", MULTI_QUERY_PROMPT),
    ("human", "Question: {question}"),
])


def multi_query_chain(llm: ChatOpenAI, n: int = 3) -> Runnable:
    """Rewrites a question into `n` differently worded search queries.
    Input: {"question": ...}; output: list[str] (at most n, without blanks or repeats)."""
    def tidy_queries(variants: QueryVariants) -> list[str]:
        out: list[str] = []
        for q in variants.queries:
            q = " ".join(q.split())
            if q and q.lower() not in {o.lower() for o in out}:
                out.append(q)
        return out[:n]
    return (RunnableLambda(lambda x: {"question": x["question"], "n": n}) | MULTI_QUERY_TEMPLATE
            | llm.with_structured_output(QueryVariants) | RunnableLambda(tidy_queries))


def recent_history(messages: list[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    """The latest whole question/answer turns that fit in `max_tokens` (approximate count).
    The full conversation stays in the checkpoint; only what the LLM sees is trimmed."""
    if not messages or max_tokens <= 0:
        return []
    return trim_messages(messages, max_tokens=max_tokens, token_counter=count_tokens_approximately,
                         strategy="last", start_on="human", end_on="ai")


def usage_of(message: AIMessage) -> dict:
    usage = message.usage_metadata or {}
    return {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}


def to_answer(message: AIMessage, n_passages: int) -> Answer:
    """The model's reply as the API returns it: markers stripped into `cited`, formatting tidied."""
    text, cited = strip_citations(message.text or "", n_passages)
    return Answer(text or NOT_FOUND, cited, usage_of(message))
