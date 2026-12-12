"use client";

import { useRef, useState } from "react";
import { useRecorder, type Recording } from "@/lib/recorder";
import { ArrowUpIcon, CloseIcon, MicIcon, SpeakerIcon, SpeakerOffIcon, StopIcon } from "../icons";

/** The question box: type (Enter sends, Shift+Enter adds a line) or press the mic and speak.
 *  While an answer is being written or spoken, the send button becomes Stop. */
export function Composer({
  onSend,
  onVoice,
  onStop,
  stopLabel,
  canRecord,
  speak,
  onSpeakChange,
  beforeRecord,
  autoFocus = false,
}: {
  onSend: (question: string) => void;
  onVoice: (recording: Recording) => void;
  onStop: () => void;
  /** Set while there's something to stop: "Stop the answer" or "Stop speaking". */
  stopLabel: string | null;
  /** False while an answer is being written (recording is allowed while one is only spoken). */
  canRecord: boolean;
  speak: boolean;
  onSpeakChange: (on: boolean) => void;
  /** Called on the click that starts recording: stops any speech (the mic would hear it) and
   *  unlocks audio playback for the answer. */
  beforeRecord?: () => void;
  autoFocus?: boolean;
}) {
  const [text, setText] = useState("");
  const [micError, setMicError] = useState<string | null>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const recorder = useRecorder({ onLimit: () => void finishRecording() });
  const recording = recorder.state !== "idle";
  const busy = stopLabel !== null;

  function resize() {
    const el = field.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 192)}px`;
  }

  function submit() {
    const question = text.trim();
    if (!question || busy) return;
    onSend(question);
    setText("");
    requestAnimationFrame(resize);
  }

  async function startRecording() {
    setMicError(null);
    beforeRecord?.();
    try {
      await recorder.start();
    } catch (error) {
      setMicError(error instanceof Error ? error.message : String(error));
    }
  }

  async function finishRecording() {
    const result = await recorder.stop();
    if (result) onVoice(result);
    else setMicError("Nothing was recorded. Try again.");
  }

  return (
    <div className="px-4 pb-5 md:px-16 md:pb-8">
      {micError && (
        <p role="alert" className="mb-2 max-w-3xl px-2 text-sm text-ink">
          <span className="mr-2 inline-block size-2 rounded-full bg-live align-middle" aria-hidden="true" />
          {micError}
        </p>
      )}

      {recording ? (
        <RecordingStrip
          starting={recorder.state === "starting"}
          seconds={recorder.seconds}
          maxSeconds={recorder.maxSeconds}
          level={recorder.level}
          onCancel={recorder.cancel}
          onSend={() => void finishRecording()}
        />
      ) : (
        <form
          aria-label="Ask a question"
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
          className="flex max-w-3xl items-end gap-2 rounded-[1.75rem] border border-line bg-white p-2 pl-3 shadow-[0_1px_0_var(--color-line)] focus-within:border-ink focus-within:shadow-[0_0_0_1px_var(--color-ink)]"
        >
          <button
            type="button"
            onClick={() => onSpeakChange(!speak)}
            aria-pressed={speak}
            title={speak ? "Answers are spoken. Click to turn off." : "Answers aren't spoken. Click to turn on."}
            className={`grid size-11 shrink-0 place-items-center rounded-full ${
              speak ? "text-cobalt hover:bg-cobalt/10" : "text-graphite hover:bg-rail"
            }`}
          >
            {speak ? <SpeakerIcon size={20} /> : <SpeakerOffIcon size={20} />}
            <span className="sr-only">Speak answers</span>
          </button>
          <label htmlFor="question" className="sr-only">
            Your question
          </label>
          <textarea
            id="question"
            ref={field}
            rows={1}
            value={text}
            autoFocus={autoFocus}
            placeholder="Ask a question"
            onChange={(event) => {
              setText(event.target.value);
              resize();
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                submit();
              }
            }}
            className="max-h-48 min-h-11 flex-1 resize-none bg-transparent py-2.5 text-lg text-ink outline-none placeholder:text-graphite"
          />
          {canRecord && (
            <button
              type="button"
              onClick={() => void startRecording()}
              className="grid size-11 shrink-0 place-items-center rounded-full bg-cobalt text-paper hover:bg-cobalt-deep"
              aria-label="Ask by voice"
            >
              <MicIcon size={22} />
            </button>
          )}
          {busy ? (
            <button
              type="button"
              onClick={onStop}
              className="grid size-11 shrink-0 place-items-center rounded-full bg-ink text-paper hover:bg-ink/85"
              aria-label={stopLabel}
              title={stopLabel}
            >
              <StopIcon size={18} />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!text.trim()}
              className="grid size-11 shrink-0 place-items-center rounded-full bg-ink text-paper hover:bg-ink/85 disabled:bg-line disabled:text-graphite"
              aria-label="Send question"
            >
              <ArrowUpIcon size={20} />
            </button>
          )}
        </form>
      )}
    </div>
  );
}

const BARS = [0.55, 0.8, 1, 0.7, 0.9, 0.6, 0.85];

/** While recording, the box becomes a live strip: the one place the live colour appears. */
function RecordingStrip({
  starting,
  seconds,
  maxSeconds,
  level,
  onCancel,
  onSend,
}: {
  starting: boolean;
  seconds: number;
  maxSeconds: number;
  level: number;
  onCancel: () => void;
  onSend: () => void;
}) {
  const time = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  const nearLimit = maxSeconds - seconds <= 10;
  return (
    <div
      role="group"
      aria-label="Recording your question"
      onKeyDown={(event) => {
        if (event.key === "Escape") onCancel();
      }}
      className="flex max-w-3xl items-center gap-3 rounded-[1.75rem] border border-live bg-white p-2 pl-5"
    >
      <span className="relative flex size-3 shrink-0" aria-hidden="true">
        <span className="absolute inset-0 animate-ping rounded-full bg-live/60" />
        <span className="relative size-3 rounded-full bg-live" />
      </span>
      <p className="min-w-0 flex-1 text-lg text-ink" aria-live="polite">
        {starting ? "Starting the microphone…" : "Listening"}
        <span className="ml-3 text-base text-graphite tabular-nums">{time}</span>
        {nearLimit && !starting && <span className="ml-2 text-sm text-graphite">sends at {maxSeconds / 60}:00</span>}
      </p>
      <div className="flex h-8 items-center gap-1" aria-hidden="true">
        {BARS.map((weight, i) => (
          <span
            key={i}
            className="w-1 rounded-full bg-live transition-[height] duration-75"
            style={{ height: `${Math.max(12, Math.min(100, level * weight * 160))}%` }}
          />
        ))}
      </div>
      <button
        type="button"
        onClick={onCancel}
        className="grid size-11 shrink-0 place-items-center rounded-full text-graphite hover:bg-rail hover:text-ink"
        aria-label="Cancel recording"
      >
        <CloseIcon size={20} />
      </button>
      <button
        type="button"
        onClick={onSend}
        disabled={starting}
        autoFocus
        className="grid size-11 shrink-0 place-items-center rounded-full bg-live text-paper hover:bg-live/85 disabled:opacity-60"
        aria-label="Send spoken question"
      >
        <ArrowUpIcon size={20} />
      </button>
    </div>
  );
}
