import type { Source } from "@/lib/api";
import type { Recording } from "@/lib/recorder";
import { MicIcon } from "../icons";
import { Sources } from "./sources";

export type TurnStatus = "streaming" | "done" | "stopped" | "error";

export type Turn = {
  id: string;
  question: string;
  answer: string;
  sources: Source[];
  status: TurnStatus;
  /** What the search is doing while there's no answer yet (e.g. searching more widely). */
  note?: string;
  error?: string;
  /** Asked by voice: the question is the transcript, filled in when it arrives. */
  spoken?: boolean;
  recording?: Recording; // kept so a failed spoken question can be sent again
  audioError?: string;
};

/** One question and its answer, set like a script: the question is the line someone says,
 *  the answer is read back, and the passages sit in the margin (below it on narrow screens). */
export function TurnView({ turn, speaking = false, onRetry }: { turn: Turn; speaking?: boolean; onRetry?: () => void }) {
  const writing = turn.status === "streaming";
  return (
    <article className="xl:grid xl:grid-cols-[minmax(0,1fr)_15rem] xl:gap-x-12">
      {turn.question ? (
        <h2 className="type-said max-w-[30ch] text-[clamp(1.75rem,2.6vw,2.4375rem)] leading-[1.02] text-ink xl:col-span-2">
          {turn.question}
        </h2>
      ) : (
        <h2 className="flex items-center gap-2 text-lg text-graphite xl:col-span-2">
          <MicIcon size={18} className="text-cobalt" />
          {writing ? "Transcribing your question…" : "Your spoken question"}
        </h2>
      )}
      {speaking && <SpeakingSignal />}

      <div className="mt-4 min-w-0" aria-live={writing ? "polite" : undefined} aria-busy={writing}>
        {turn.answer ? (
          <p className="type-read max-w-[64ch] text-lg whitespace-pre-line text-ink">
            {turn.answer}
            {writing && <Caret />}
          </p>
        ) : writing ? (
          <p className="text-graphite">
            {turn.note ?? "Searching your documents"}
            <Caret />
          </p>
        ) : null}

        {turn.audioError && <p className="mt-3 text-sm text-graphite">{turn.audioError}</p>}
        {turn.status === "stopped" && (
          <p className="mt-3 text-sm text-graphite">Stopped. This answer wasn&rsquo;t saved to the conversation.</p>
        )}
        {turn.status === "error" && (
          <div className="mt-3 rounded-sm border border-live/40 bg-live/5 px-3 py-2.5 text-sm text-ink" role="alert">
            <p>{turn.error ?? "The answer couldn't be completed."}</p>
            {onRetry && (
              <button type="button" onClick={onRetry} className="mt-1.5 font-medium text-ink underline">
                Ask again
              </button>
            )}
          </div>
        )}
      </div>

      {turn.sources.length > 0 && (
        <div className="mt-5 xl:mt-4">
          <Sources sources={turn.sources} settled={turn.status !== "streaming"} />
        </div>
      )}
    </article>
  );
}

/** The cobalt signal at the end of a line while it's being written. */
function Caret() {
  return (
    <span
      aria-hidden="true"
      className="ml-1 inline-block h-[1em] w-[0.45ch] translate-y-[0.15em] animate-pulse rounded-[1px] bg-cobalt"
    />
  );
}

/** The one motion moment: cobalt signal bars while the answer is being spoken. */
function SpeakingSignal() {
  return (
    <p className="mt-3 flex items-center gap-2 text-sm font-medium text-cobalt xl:col-span-2" role="status">
      <span className="flex h-4 items-end gap-[3px]" aria-hidden="true">
        {[0, 1, 2, 3].map((i) => (
          <span key={i} className="signal-bar w-[3px] rounded-full bg-cobalt" style={{ animationDelay: `${i * 0.14}s` }} />
        ))}
      </span>
      Speaking
    </p>
  );
}
