"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, streamVoiceQuery, type Source } from "@/lib/api";
import { SpeechPlayer } from "@/lib/player";
import { useHandsFree } from "@/lib/preferences";
import { useRecorder } from "@/lib/recorder";
import { sourceLabel } from "../chat/sources";
import { ArrowLeftIcon, MicIcon, StopIcon } from "../icons";

type Phase = "idle" | "listening" | "thinking" | "answering";

const THREAD_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

/** Voice mode: a call-like loop over one conversation. Press the button and ask; the question is
 *  sent when you pause, the answer is spoken, and with hands-free on it listens again. Shares
 *  conversations with the chat (?thread=<id> continues one). */
export function VoiceMode() {
  const requested = useSearchParams().get("thread");
  // The saved conversation ("Open in chat" goes there). A new one picks its id with the first
  // question (pendingId) and takes it, and its address, only once the server has saved an answer.
  const [threadId, setThreadId] = useState<string | null>(
    requested && THREAD_PATTERN.test(requested) ? requested : null,
  );
  const pendingId = useRef<string | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState<Source[]>([]);
  const [widening, setWidening] = useState(false); // the first search found nothing: looking further
  const [notice, setNotice] = useState<string | null>(null);
  const [handsFree, setHandsFree] = useHandsFree();

  const player = useRef<SpeechPlayer | null>(null);
  const getPlayer = () => (player.current ??= new SpeechPlayer());
  const controller = useRef<AbortController | null>(null);
  const stoppedByUser = useRef(false);
  const recording = useRef(false); // a send (pause, button or time limit) happens once per recording
  const handsFreeRef = useRef(handsFree);
  useEffect(() => {
    handsFreeRef.current = handsFree;
  }, [handsFree]);

  const recorder = useRecorder({
    onLimit: () => void send(),
    autoStop: {
      onSilence: () => void send(),
      onNoSpeech: () => {
        recording.current = false;
        recorder.cancel();
        setPhase("idle");
        setNotice("Nothing was heard. Press the button when you're ready to ask.");
      },
    },
  });

  // ── Listening ───────────────────────────────────────────────────────
  const listen = useCallback(async () => {
    stoppedByUser.current = false;
    setNotice(null);
    getPlayer().stop();
    getPlayer().unlock();
    // A new question gets a clean screen; earlier turns stay in the chat ("Open in chat").
    setQuestion("");
    setAnswer("");
    setSources([]);
    setWidening(false);
    setPhase("listening");
    try {
      await recorder.start();
      recording.current = true;
    } catch (error) {
      setPhase("idle");
      setNotice(error instanceof Error ? error.message : String(error));
    }
  }, [recorder]);

  // ── Asking ──────────────────────────────────────────────────────────
  async function send() {
    if (!recording.current) return;
    recording.current = false;
    const clip = await recorder.stop();
    if (!clip) {
      setPhase("idle");
      setNotice("Nothing was recorded. Press the button and try again.");
      return;
    }
    const id = threadId ?? (pendingId.current ??= crypto.randomUUID());
    setPhase("thinking");
    setQuestion("");
    setAnswer("");
    setSources([]);
    setWidening(false);

    const abort = new AbortController();
    controller.current = abort;
    let failed = false;
    try {
      for await (const event of streamVoiceQuery(clip.blob, clip.filename, {
        threadId: id,
        speak: true,
        signal: abort.signal,
      })) {
        if (event.type === "transcript") setQuestion(event.text);
        else if (event.type === "sources") setSources(event.sources);
        else if (event.type === "token") {
          setWidening(false);
          setAnswer((a) => a + event.text);
        } else if (event.type === "status") setWidening(true);
        else if (event.type === "audio") {
          getPlayer().enqueue(event.pcm16Base64, event.sampleRate);
          setPhase("answering");
        } else if (event.type === "audio_error") {
          setNotice("This answer couldn't be spoken. It's written above.");
        } else if (event.type === "done") {
          if (!threadId) {
            setThreadId(id);
            window.history.replaceState(null, "", `/voice?thread=${encodeURIComponent(id)}`);
          }
          setSources((list) => list.map((s) => ({ ...s, cited: event.cited.includes(s.ref) })));
        } else if (event.type === "error") {
          failed = true;
          setNotice(`The answer couldn't be completed: ${event.error}`);
        }
      }
    } catch (error) {
      if (abort.signal.aborted) return; // stopped: stop() already reset the screen
      failed = true;
      setNotice(voiceError(error));
    } finally {
      if (controller.current === abort) controller.current = null;
    }

    setPhase("answering");
    await playbackEnded(getPlayer());
    if (stoppedByUser.current) return;
    setPhase("idle");
    // Like a call: listen again for the next question.
    if (handsFreeRef.current && !failed) void listen();
  }

  function stop() {
    stoppedByUser.current = true;
    controller.current?.abort();
    player.current?.stop();
    recording.current = false;
    if (recorder.state !== "idle") recorder.cancel();
    setPhase("idle");
  }

  // Escape stops whatever is happening; leaving the page stops everything.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && stop();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  useEffect(
    () => () => {
      controller.current?.abort();
      player.current?.close();
    },
    [],
  );

  // ── Rendering ───────────────────────────────────────────────────────
  const said =
    question ||
    (phase === "listening" ? "Listening…" : phase === "thinking" ? "Transcribing…" : "Say your question.");
  const cited = sources.filter((s) => s.cited);
  // The big line already says "Listening…"; the status names the other stages.
  const status = widening
    ? "Searching more widely"
    : { idle: null, listening: null, thinking: question ? "Finding the answer" : null, answering: "Speaking" }[phase];

  return (
    <main className="relative isolate flex h-full flex-col overflow-hidden bg-night text-paper">
      {/* While voice is live (listening or speaking), a soft cobalt glow rises from the button. */}
      <div
        aria-hidden="true"
        className={`pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(ellipse_at_8%_100%,rgb(46_58_240/0.42),transparent_60%)] transition-opacity duration-700 ${
          phase === "listening" || phase === "answering" ? "opacity-100" : "opacity-0"
        }`}
      />
      <header className="flex items-center justify-between gap-4 px-6 py-5 md:px-12">
        <Link
          href={threadId ? `/chat/${encodeURIComponent(threadId)}` : "/chat"}
          className="flex items-center gap-2 rounded-sm px-2 py-1.5 font-medium text-paper/85 hover:text-paper"
        >
          <ArrowLeftIcon size={18} />
          {threadId ? "Open in chat" : "Back to chat"}
        </Link>
        <div className="flex items-center gap-6">
          <HandsFreeSwitch on={handsFree} onChange={setHandsFree} />
          <span className="type-said hidden text-2xl leading-none sm:inline">VoxRAG</span>
        </div>
      </header>

      <section className="flex min-h-0 flex-1 flex-col justify-end px-6 pb-8 md:px-12 md:pb-12">
        <div className="min-h-0 overflow-y-auto pb-4 [scrollbar-color:rgb(244_245_250/0.2)_transparent] [scrollbar-width:thin]">
          <p className="flex h-6 items-center gap-2 text-sm font-medium text-signal" role="status">
            {phase === "answering" && !widening && <SignalBars />}
            {status}
          </p>
          <h1
            className={`type-said mt-2 max-w-[18ch] pb-[0.08em] leading-[0.92] ${
              question ? "text-[clamp(2.25rem,6vw,5.5rem)]" : "text-[clamp(3.25rem,10vw,8.5rem)]"
            } ${question || phase === "idle" ? "text-paper" : "text-paper/60"}`}
          >
            {said}
          </h1>
          {answer && (
            <p className="type-read mt-6 max-w-[52ch] text-xl whitespace-pre-line text-paper/85" aria-live="polite">
              {answer}
            </p>
          )}
          {cited.length > 0 && (
            <p className="mt-4 text-sm text-paper/60">
              Based on{" "}
              {cited
                .map((s) => {
                  const { file, place } = sourceLabel(s);
                  return place ? `${file}, ${place.split(",")[0]}` : file;
                })
                .join("; ")}
            </p>
          )}
          {!question && phase === "idle" && !notice && (
            <p className="type-read mt-6 max-w-[42ch] text-lg text-paper/75">
              Press the button and ask out loud. Pause when you&rsquo;re done; the answer is read back from your
              documents.
            </p>
          )}
        </div>

        <div className="mt-8 flex items-center gap-5">
          <TalkButton phase={phase} level={recorder.level} onListen={() => void listen()} onSend={() => void send()} onStop={stop} />
          {notice && (
            <p role="alert" className="max-w-[40ch] text-paper">
              {notice}
            </p>
          )}
        </div>
      </section>
    </main>
  );
}

/** The one big control. Idle: start. Listening: send now (it also sends when you pause).
 *  Thinking or speaking: stop. */
function TalkButton({
  phase,
  level,
  onListen,
  onSend,
  onStop,
}: {
  phase: Phase;
  level: number;
  onListen: () => void;
  onSend: () => void;
  onStop: () => void;
}) {
  const base = "grid size-24 shrink-0 place-items-center rounded-full bg-paper transition-shadow md:size-28";
  if (phase === "listening") {
    return (
      <button
        type="button"
        onClick={onSend}
        className={`${base} text-live`}
        style={{ boxShadow: `0 0 0 ${Math.round(6 + level * 40)}px rgb(140 147 255 / 0.35)` }}
        aria-label="Send now"
      >
        <span className="size-7 rounded-full bg-live" />
      </button>
    );
  }
  if (phase === "thinking" || phase === "answering") {
    return (
      <button type="button" onClick={onStop} className={`${base} text-ink`} aria-label="Stop">
        <StopIcon size={30} />
      </button>
    );
  }
  return (
    <button type="button" onClick={onListen} className={`${base} text-cobalt hover:bg-white`} aria-label="Start speaking">
      <MicIcon size={38} />
    </button>
  );
}

function HandsFreeSwitch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      onClick={() => onChange(!on)}
      title="When on, it listens again after each answer"
      className="flex items-center gap-2.5 rounded-sm px-1 py-1 text-sm font-medium text-paper/85 hover:text-paper"
    >
      <span
        className={`relative h-5 w-9 rounded-full transition-colors ${on ? "bg-signal" : "bg-paper/25"}`}
        aria-hidden="true"
      >
        <span
          className={`absolute top-0.5 size-4 rounded-full transition-[left] ${on ? "left-[1.125rem] bg-night" : "left-0.5 bg-paper"}`}
        />
      </span>
      Hands-free
    </button>
  );
}

function SignalBars() {
  return (
    <span className="flex h-4 items-end gap-[3px]" aria-hidden="true">
      {[0, 1, 2, 3].map((i) => (
        <span key={i} className="signal-bar w-[3px] rounded-full bg-signal" style={{ animationDelay: `${i * 0.14}s` }} />
      ))}
    </span>
  );
}

function playbackEnded(player: SpeechPlayer): Promise<void> {
  if (!player.isPlaying) return Promise.resolve();
  return new Promise((resolve) => {
    const unsubscribe = player.subscribe((playing) => {
      if (!playing) {
        unsubscribe();
        resolve();
      }
    });
  });
}

function voiceError(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 422) return "No speech was heard. Press the button and try again, a little closer to the microphone.";
    if (error.status === 413) return "That was too long to send. Ask a shorter question.";
    return error.message;
  }
  return error instanceof Error ? error.message : String(error);
}
