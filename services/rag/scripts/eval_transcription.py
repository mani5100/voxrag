"""Evaluate speech-to-text: how well do spoken questions survive transcription?

1. Makes spoken versions of the questions in eval_questions.json with OpenAI text-to-speech
   (gpt-4o-mini-tts, alternating two voices; WAV). They are cached in output/eval_audio/, so this
   costs a fraction of a cent once.
2. Transcribes every clip with TRANSCRIBE_MODEL, with the language set (TRANSCRIBE_LANGUAGE, or
   "en") and with automatic language detection.
3. Reports word error rate against the typed question, the worst cases, latency, cost, and
   retrieval: is the right page in the top 3 after reranking for the transcript vs the typed text
   (throwaway Qdrant collection).

Run from services/rag:  uv run python -m scripts.eval_transcription
"""

import argparse
import asyncio
import io
import json
import re
import statistics
import time
import uuid
import wave
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from openai import AsyncOpenAI

from app.chunking.splitter import MarkdownSectionSplitter
from app.config import get_settings
from app.core.reranker import CrossEncoderCompressor
from app.core.transcriber import AudioInput, OpenAITranscriber
from app.core.vectorstore import HybridQdrantStore
from app.graphs.ingestion import build_ingestion_graph
from scripts.eval_retrieval import first_hit

HERE = Path(__file__).resolve().parent
AUDIO_DIR = HERE / "../../../output/eval_audio"
VOICES = ("alloy", "onyx")
PRICE_PER_MINUTE = {"gpt-4o-mini-transcribe": 0.003, "gpt-transcribe": 0.0045, "gpt-4o-transcribe": 0.006}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9%']+", text.lower().replace("’", "'"))


def word_errors(reference: str, hypothesis: str) -> int:
    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def seconds(wav_bytes: bytes) -> float:
    # Streamed WAVs carry a placeholder frame count in the header: compute from the data size.
    with wave.open(io.BytesIO(wav_bytes)) as w:
        bytes_per_second = w.getframerate() * w.getnchannels() * w.getsampwidth()
    data_start = wav_bytes.find(b"data") + 8
    return (len(wav_bytes) - data_start) / bytes_per_second


async def spoken_questions(client: AsyncOpenAI, questions: list[dict]) -> list[Path]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, q in enumerate(questions):
        path = AUDIO_DIR / f"{i:02d}_{VOICES[i % 2]}.wav"
        if not path.exists():
            speech = await client.audio.speech.create(model="gpt-4o-mini-tts", voice=VOICES[i % 2],
                                                      input=q["q"], response_format="wav")
            path.write_bytes(speech.content)
        paths.append(path)
    return paths


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=HERE / "eval_questions.json")
    args = parser.parse_args()
    s = get_settings()
    spec = json.loads(args.questions.read_text())
    questions = spec["questions"]

    client = AsyncOpenAI(api_key=s.openai_api_key, max_retries=s.openai_max_retries)
    paths = await spoken_questions(client, questions)
    clips = [p.read_bytes() for p in paths]
    minutes = sum(seconds(c) for c in clips) / 60
    print(f"{len(clips)} spoken questions, {minutes * 60:.0f} s of audio in total ({AUDIO_DIR.resolve()})\n")

    language = s.transcribe_language or "en"
    runs = {f"language={language}": language, "auto-detect": None}
    transcripts = {}
    for label, lang in runs.items():
        transcriber = OpenAITranscriber(s.openai_api_key, s.transcribe_model, lang, s.transcribe_prompt, s.openai_max_retries)
        texts, ms = [], []
        for path, data in zip(paths, clips):
            start = time.perf_counter()
            texts.append((await transcriber.transcribe(AudioInput(data, path.name, "audio/wav"))).text)
            ms.append((time.perf_counter() - start) * 1000)
        await transcriber.close()
        transcripts[label] = (texts, ms)

    embeddings = OpenAIEmbeddings(model=s.embedding_model, dimensions=s.embedding_dim, max_retries=s.openai_max_retries,
                                  api_key=s.openai_api_key)
    collection = f"evalstt_{uuid.uuid4().hex[:8]}"
    store = HybridQdrantStore(embeddings, s.qdrant_url, s.qdrant_api_key, collection, s.embedding_dim, s.embedding_model)
    try:
        await store.ensure_collection()
        document = (args.questions.parent / spec["document"]).resolve()
        splitter = MarkdownSectionSplitter(s.chunk_size, s.chunk_overlap, s.chunk_min_tokens)
        await build_ingestion_graph(store, splitter, s.embedding_model).ainvoke(
            {"filename": document.name, "data": document.read_bytes(), "owner": "shared"})
        reranker = CrossEncoderCompressor(model_name=s.reranker_model, top_n=s.rerank_top_n)

        async def hit(query: str, pages: set[int]) -> bool:
            candidates = await store.asimilarity_search(query, k=s.retrieval_top_k, mode=s.retrieval_mode,
                                                        prefetch=s.retrieval_prefetch)
            return first_hit(list(await reranker.acompress_documents(candidates, query)), pages) is not None

        typed_hits = [await hit(q["q"], set(q["pages"])) for q in questions]
        n_words = sum(len(words(q["q"])) for q in questions)
        print(f"Model: {s.transcribe_model}\n")
        print("| run | word error rate | exact | top-3 hit | median latency |")
        print("|---|---|---|---|---|")
        print(f"| typed text (reference) | - | - | {sum(typed_hits)}/{len(questions)} | - |")
        for label, (texts, ms) in transcripts.items():
            errors = [word_errors(q["q"], t) for q, t in zip(questions, texts)]
            hits = [await hit(t, set(q["pages"])) for q, t in zip(questions, texts)]
            exact = sum(e == 0 for e in errors)
            print(f"| {label} | {sum(errors) / n_words:.1%} | {exact}/{len(questions)} | {sum(hits)}/{len(questions)}"
                  f" | {statistics.median(ms):.0f} ms |")
        texts = transcripts[f"language={language}"][0]
        diffs = sorted(((word_errors(q["q"], t), q["q"], t) for q, t in zip(questions, texts)), reverse=True)
        print(f"\nDifferences (language={language}):")
        for errors, typed, heard in diffs:
            if errors:
                print(f"  {errors} | typed: {typed}\n    | heard: {heard}")
        price = PRICE_PER_MINUTE.get(s.transcribe_model)
        if price:
            print(f"\nCost: {minutes:.2f} min x ${price}/min = ${minutes * price:.4f} per run "
                  f"(${price / 60 * 4:.5f} for a typical 4-second question)")
    finally:
        await store.client.delete_collection(collection)
        await store.close()
        await client.close()
        print(f"\nDeleted {collection}")


if __name__ == "__main__":
    asyncio.run(main())
