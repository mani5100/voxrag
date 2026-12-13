"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { ApiError, getConversation, streamQuery, streamVoiceQuery, type StreamEvent, type StreamOptions } from "@/lib/api";
import { SpeechPlayer } from "@/lib/player";
import { useSpeakAnswers } from "@/lib/preferences";
import type { Recording } from "@/lib/recorder";
import { useConversations } from "../conversations";
import { SignalIcon } from "../icons";
import { Composer } from "./composer";
import { TurnView, type Turn } from "./turn";

let sessionCounter = 0;

function threadIdFromPath(pathname: string): string | null {
  return pathname.startsWith("/chat/") ? decodeURIComponent(pathname.slice("/chat/".length)) || null : null;
}

/** /chat and /chat/<id>. A new chat gets its id with its first question, and the address changes
 *  to /chat/<id> without starting over, so the answer being written isn't interrupted. Opening
 *  another conversation (or "New chat") starts a fresh view. */
export function Chat() {
  const routeId = threadIdFromPath(usePathname());
  const [session, setSession] = useState(() => newSession(routeId));

  // After a new chat adopts its id, the address catches up a moment later (Next.js updates
  // usePathname in a transition): until it does, the old address still belongs to this view.
  if (session.previousRoute !== undefined && routeId === session.threadId) {
    setSession({ ...session, previousRoute: undefined });
  } else if (routeId !== session.threadId && routeId !== session.previousRoute) {
    // Navigated somewhere this view didn't put itself: start a fresh view for that address.
    setSession(newSession(routeId));
  }

  const adopt = useCallback((threadId: string) => {
    setSession((s) => ({ ...s, threadId, previousRoute: s.threadId }));
    window.history.replaceState(null, "", `/chat/${encodeURIComponent(threadId)}`);
  }, []);

  return <ChatThread key={session.key} initialThreadId={session.threadId} onThreadCreated={adopt} />;
}

type Session = { key: string; threadId: string | null; previousRoute?: string | null };

function newSession(routeId: string | null): Session {
  return { key: routeId ?? `new-${++sessionCounter}`, threadId: routeId };
}

type LoadState = "ready" | "loading" | "missing" | "failed";

function ChatThread({
  initialThreadId,
  onThreadCreated,
}: {
  initialThreadId: string | null;
  onThreadCreated: (threadId: string) => void;
}) {
  const { refresh } = useConversations();
  // The conversation this view opened with. Read once: when a new chat gets its id the prop
  // changes too, and that must not reload the (not yet saved) conversation.
  const [openedWith] = useState(initialThreadId);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [load, setLoad] = useState<LoadState>(initialThreadId ? "loading" : "ready");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const threadId = useRef(initialThreadId);
  // Whether the conversation exists on the server. A new chat picks its id with the first
  // question, but the server saves it only when an answer completes; until then the address stays
  // /chat, so a failed first question doesn't leave a link to a conversation that isn't there.
  const [saved, setSaved] = useState(Boolean(initialThreadId));
  const controller = useRef<AbortController | null>(null);

  // ── Loading an existing conversation ────────────────────────────────
  const loadHistory = useCallback(async (id: string) => {
    setLoad("loading");
    try {
      const { messages } = await getConversation(id);
      const loaded: Turn[] = [];
      for (const m of messages) {
        if (m.role === "user") {
          loaded.push({ id: crypto.randomUUID(), question: m.content, answer: "", sources: [], status: "done" });
        } else if (loaded.length) {
          loaded[loaded.length - 1].answer = m.content;
          loaded[loaded.length - 1].sources = m.sources ?? [];
        }
      }
      setTurns(loaded);
      setLoad("ready");
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) setLoad("missing");
      else {
        setLoadError(e instanceof ApiError ? e.message : "Couldn't load this conversation.");
        setLoad("failed");
      }
    }
  }, []);

  useEffect(() => {
    if (openedWith) void loadHistory(openedWith);
  }, [openedWith, loadHistory]);

  // Leaving the conversation stops an answer that's still being written (and spoken, below).
  useEffect(() => () => controller.current?.abort(), []);

  // ── Speaking ────────────────────────────────────────────────────────
  const [speak, setSpeak] = useSpeakAnswers();
  const player = useRef<SpeechPlayer | null>(null);
  const getPlayer = () => (player.current ??= new SpeechPlayer());
  const [speakingTurn, setSpeakingTurn] = useState<string | null>(null);
  useEffect(() => {
    const speech = (player.current ??= new SpeechPlayer());
    const unsubscribe = speech.subscribe((playing) => !playing && setSpeakingTurn(null));
    return () => {
      unsubscribe();
      speech.close(); // leaving the conversation stops speaking
    };
  }, []);

  // ── Asking ──────────────────────────────────────────────────────────
  const update = (id: string, change: (turn: Turn) => Partial<Turn>) =>
    setTurns((list) => list.map((t) => (t.id === id ? { ...t, ...change(t) } : t)));

  /** Runs one turn, typed or spoken: streams the answer in, and plays it if speaking is on. */
  async function run(turn: Omit<Turn, "id" | "answer" | "sources" | "status">, open: (options: StreamOptions) => AsyncGenerator<StreamEvent>) {
    getPlayer().stop(); // a new question interrupts the previous answer
    if (speak) getPlayer().unlock();
    threadId.current ??= crypto.randomUUID();
    const id = crypto.randomUUID();
    setTurns((list) => [...list, { ...turn, id, answer: "", sources: [], status: "streaming" }]);
    setGenerating(true);
    stickToBottom.current = true;

    const abort = new AbortController();
    controller.current = abort;
    let completed = false;
    try {
      for await (const event of open({ threadId: threadId.current, signal: abort.signal, speak })) {
        switch (event.type) {
          case "transcript":
            update(id, () => ({ question: event.text }));
            break;
          case "sources":
            update(id, () => ({ sources: event.sources }));
            break;
          case "token":
            update(id, (t) => ({ answer: t.answer + event.text }));
            break;
          case "status":
            update(id, () => ({ note: event.message }));
            break;
          case "audio":
            getPlayer().enqueue(event.pcm16Base64, event.sampleRate);
            setSpeakingTurn(id);
            break;
          case "audio_error":
            update(id, () => ({ audioError: "This answer couldn't be spoken. The text is complete." }));
            break;
          case "done":
            completed = true;
            update(id, (t) => ({
              status: "done",
              sources: t.sources.map((s) => ({ ...s, cited: event.cited.includes(s.ref) })),
            }));
            break;
          case "error":
            update(id, () => ({ status: "error", error: `The answer couldn't be completed: ${event.error}` }));
            break;
        }
      }
      // The stream ended without "done" or "error": the connection dropped.
      setTurns((list) =>
        list.map((t) =>
          t.id === id && t.status === "streaming"
            ? { ...t, status: "error", error: "The connection closed before the answer was complete." }
            : t,
        ),
      );
    } catch (e) {
      if (abort.signal.aborted) update(id, () => ({ status: "stopped" }));
      else update(id, () => ({ status: "error", error: errorText(e, turn.spoken) }));
    } finally {
      if (controller.current === abort) controller.current = null;
      setGenerating(false);
      if (completed) {
        if (!saved) {
          setSaved(true);
          onThreadCreated(threadId.current); // now it has an address
        }
        void refresh(); // the rail shows the new conversation, or moves this one to the top
      }
    }
  }

  const ask = (question: string) => void run({ question }, (o) => streamQuery(question, o));
  const askByVoice = (recording: Recording) =>
    void run({ question: "", spoken: true, recording }, (o) =>
      streamVoiceQuery(recording.blob, recording.filename, o),
    );

  function retry(turn: Turn) {
    setTurns((list) => list.filter((t) => t.id !== turn.id));
    if (turn.recording) askByVoice(turn.recording);
    else ask(turn.question);
  }

  function stop() {
    controller.current?.abort();
    player.current?.stop();
  }

  // ── Keeping the latest words in view ────────────────────────────────
  const scroller = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [turns]);

  // ── Rendering ───────────────────────────────────────────────────────
  if (load === "missing") {
    return (
      <Notice title="This conversation isn't here.">
        It may have been deleted. Start a new one and ask again.
      </Notice>
    );
  }
  if (load === "failed") {
    return (
      <Notice title="Couldn't open this conversation." retry={() => openedWith && void loadHistory(openedWith)}>
        {loadError}
      </Notice>
    );
  }

  const empty = load === "ready" && turns.length === 0;
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div
        ref={scroller}
        onScroll={(event) => {
          const el = event.currentTarget;
          stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}
        className="min-h-0 flex-1 overflow-y-auto"
      >
        {/* The questions are the visible headings (h2); this names the page for screen readers. */}
        {!empty && <h1 className="sr-only">Conversation</h1>}
        {empty ? (
          <EmptyChat />
        ) : load === "loading" ? (
          <p className="px-6 pt-12 text-graphite md:px-16">Loading conversation…</p>
        ) : (
          <div className="max-w-[64rem] space-y-16 px-6 pt-12 pb-10 md:px-16 md:pt-16">
            {saved && threadId.current && (
              <Link
                href={`/voice?thread=${encodeURIComponent(threadId.current)}`}
                className="-mb-8 inline-flex items-center gap-2 rounded-full bg-cobalt px-3.5 py-1.5 text-sm font-medium text-paper hover:bg-cobalt-deep"
              >
                <SignalIcon size={15} />
                Continue in voice mode
              </Link>
            )}
            {turns.map((turn, index) => (
              <TurnView
                key={turn.id}
                turn={turn}
                speaking={turn.id === speakingTurn}
                onRetry={turn.status === "error" && index === turns.length - 1 && !generating ? () => retry(turn) : undefined}
              />
            ))}
          </div>
        )}
      </div>
      <Composer
        onSend={ask}
        onVoice={askByVoice}
        onStop={stop}
        stopLabel={generating ? "Stop the answer" : speakingTurn ? "Stop speaking" : null}
        speak={speak}
        onSpeakChange={setSpeak}
        canRecord={!generating}
        beforeRecord={() => {
          getPlayer().stop();
          if (speak) getPlayer().unlock();
        }}
        autoFocus={empty}
      />
    </div>
  );
}

function EmptyChat() {
  return (
    <section className="flex min-h-full flex-col justify-end px-6 pb-10 md:px-16 md:pb-14">
      <h1 className="type-said max-w-[12ch] text-[clamp(3.25rem,9vw,7.5rem)] leading-[0.88] text-ink">
        Ask your documents.
      </h1>
      <p className="type-read mt-6 max-w-[46ch] text-lg text-graphite">
        Type a question or press the mic and say it. Answers come only from your organisation&rsquo;s
        documents, with the passages they&rsquo;re based on.
      </p>
    </section>
  );
}

function Notice({ title, children, retry }: { title: string; children: React.ReactNode; retry?: () => void }) {
  return (
    <section className="px-6 pt-16 md:px-16">
      <h1 className="type-said text-3xl text-ink">{title}</h1>
      <p className="type-read mt-3 max-w-[52ch] text-lg text-graphite">{children}</p>
      <div className="mt-6 flex gap-3">
        {retry && (
          <button type="button" onClick={retry} className="rounded-sm bg-ink px-4 py-2 font-medium text-paper">
            Try again
          </button>
        )}
        <Link href="/chat" className="rounded-sm border border-line px-4 py-2 font-medium text-ink hover:border-ink">
          New chat
        </Link>
      </div>
    </section>
  );
}

function errorText(error: unknown, spoken?: boolean): string {
  if (error instanceof ApiError) {
    if (spoken && error.status === 422) return "No speech was heard in the recording. Try again, a little closer to the microphone.";
    if (spoken && error.status === 413) return "The recording is too long. Ask a shorter question.";
    return error.message;
  }
  return error instanceof Error ? error.message : String(error);
}
