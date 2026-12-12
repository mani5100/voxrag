"""Speech-to-text with OpenAI's transcription API.

LangChain has no maintained OpenAI speech-to-text component (its Whisper parser is in the archived
langchain-community), so this is a small class on the OpenAI SDK, called from the query graph's
`transcribe` node.

Default model: gpt-4o-mini-transcribe ($0.003 per minute of audio). OpenAI shuts it down on
26 Feb 2027; set TRANSCRIBE_MODEL=gpt-transcribe then (same API, no code change).
"""

from dataclasses import dataclass

from openai import AsyncOpenAI

# Formats the OpenAI transcription API accepts.
AUDIO_EXTENSIONS = (".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm")


class NoSpeechError(ValueError):
    """The audio contained no recognisable speech (silence, noise)."""


@dataclass
class AudioInput:
    data: bytes
    filename: str
    content_type: str | None = None


@dataclass
class Transcript:
    text: str
    model: str
    usage: dict | None = None


class OpenAITranscriber:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini-transcribe", language: str | None = None,
                 prompt: str | None = None, max_retries: int = 5):
        self._client = AsyncOpenAI(api_key=api_key, max_retries=max_retries)
        self.model = model
        self._language = language or None  # None = detected from the audio
        self._prompt = prompt or None  # optional hint: words or names to expect

    async def transcribe(self, audio: AudioInput) -> Transcript:
        kwargs = {"language": self._language, "prompt": self._prompt}
        result = await self._client.audio.transcriptions.create(
            model=self.model,
            file=(audio.filename, audio.data, audio.content_type or "application/octet-stream"),
            response_format="json",
            temperature=0,
            **{k: v for k, v in kwargs.items() if v},
        )
        text = (result.text or "").strip()
        if not text:
            raise NoSpeechError("No speech detected in the audio")
        usage = result.usage.model_dump(exclude_none=True) if getattr(result, "usage", None) else None
        return Transcript(text, self.model, usage)

    async def close(self) -> None:
        await self._client.close()
