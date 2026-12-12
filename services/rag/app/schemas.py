import uuid

from pydantic import BaseModel, Field

THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    # Conversation to continue. Leave it out to start a new one: the response returns the id to
    # send with follow-ups. A client may also use its own id (e.g. a call id).
    thread_id: str | None = Field(default=None, pattern=THREAD_ID_PATTERN)
    speak: bool = False  # /query/stream only: also stream the answer as speech (audio events)

    def resolved_thread_id(self) -> str:
        return self.thread_id or str(uuid.uuid4())


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
