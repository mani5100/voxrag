"""Evaluate Pocket TTS on this machine: speed, and whether the speech can be understood.

For each model setup, speaks real VoxRAG answers (eval_answers.json) and reports time to the first
audio chunk and the real-time factor (seconds of audio per second of compute; below 1 = playback
would stutter). The speech is transcribed back with OpenAI (gpt-4o-mini-transcribe) and compared
with the answer text: a word error rate for how understandable it is. WAV files go to
output/tts_eval/<setup>/ for listening.

Run from services/tts:  uv run python -m scripts.eval_tts  (OPENAI_API_KEY from the repo's .env) [--voice alba]
Costs: transcribing the audio back, about $0.003 per minute (a few cents).
"""

import argparse
import asyncio
import io
import json
import re
import statistics
import time
import wave
from pathlib import Path

import torch
from openai import AsyncOpenAI

from app.config import get_settings
from app.engine import to_pcm16

HERE = Path(__file__).resolve().parent
OUT = HERE / "../../../output/tts_eval"
SETUPS = {  # name: (language, quantize)
    "english-quantized": ("english", True),
    "english": ("english", False),
    "english_18m": ("english_18m_2026-10", False),
}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9%]+(?:\.[0-9]+)?", text.lower().replace("’", "'"))


def word_errors(reference: str, hypothesis: str) -> int:
    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buffer.getvalue()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voice", default="alba")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--setups", nargs="*", default=list(SETUPS))
    args = parser.parse_args()
    answers = json.loads((HERE / "eval_answers.json").read_text())["answers"]
    client = AsyncOpenAI(api_key=get_settings().openai_api_key, max_retries=5)
    from pocket_tts import TTSModel  # sets torch to 1 thread on import

    rows, worst = [], {}
    for name in args.setups:
        language, quantize = SETUPS[name]
        model = TTSModel.load_model(language=language, quantize=quantize)
        torch.set_num_threads(args.threads)
        state = model.get_state_for_audio_prompt(args.voice)
        folder = OUT / f"{name}-{args.voice}"
        folder.mkdir(parents=True, exist_ok=True)
        firsts, factors, errors, n_words = [], [], [], 0
        for i, text in enumerate(answers):
            start, first, pcm = time.perf_counter(), None, b""
            for chunk in model.generate_audio_stream(state, text):
                first = first or time.perf_counter() - start
                pcm += to_pcm16(chunk)
            compute = time.perf_counter() - start
            audio_seconds = len(pcm) / 2 / model.sample_rate
            firsts.append(first * 1000)
            factors.append(audio_seconds / compute)
            wav = to_wav(pcm, model.sample_rate)
            (folder / f"{i:02d}.wav").write_bytes(wav)
            try:
                heard = (await client.audio.transcriptions.create(
                    model="gpt-4o-mini-transcribe", file=(f"{i}.wav", wav, "audio/wav"), language="en")).text
            except Exception as exc:  # network trouble: keep the speed numbers
                print(f"  {name} {i:02d}: transcription failed ({type(exc).__name__}), skipped", flush=True)
                continue
            e = word_errors(text, heard)
            errors.append(e)
            n_words += len(words(text))
            worst.setdefault(name, []).append((e, text, heard))
            print(f"  {name} {i:02d}: {audio_seconds:4.1f}s audio, {audio_seconds / compute:.2f}x, {e} word errors",
                  flush=True)
        wer = sum(errors) / n_words if n_words else float("nan")
        rows.append((name, statistics.median(firsts), min(factors), statistics.median(factors), wer, len(errors)))

    print(f"\nVoice: {args.voice}, {args.threads} threads, {len(answers)} answers\n")
    print("| setup | first audio (median) | real-time factor (worst / median) | word error rate (round trip) |")
    print("|---|---|---|---|")
    for name, first, worst_factor, median_factor, wer, n in rows:
        print(f"| {name} | {first:.0f} ms | {worst_factor:.2f}x / {median_factor:.2f}x | {wer:.1%} ({n} answers) |")
    for name, cases in worst.items():
        print(f"\nLargest differences ({name}):")
        for e, text, heard in sorted(cases, reverse=True)[:3]:
            print(f"  {e} errors\n    said:  {text}\n    heard: {heard}")
    print(f"\nWAV files: {OUT.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
