"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { ApiError, deleteConversation, listConversations, type Conversation } from "@/lib/api";
import { TrashIcon } from "./icons";

// The conversation list, shared by the rail (shows it) and the chat (refreshes it after a turn).

type ConversationsState = {
  conversations: Conversation[] | null; // null until the first load
  error: string | null;
  refresh: () => Promise<void>;
  remove: (threadId: string) => Promise<void>;
};

const ConversationsContext = createContext<ConversationsState | null>(null);

export function useConversations(): ConversationsState {
  const value = useContext(ConversationsContext);
  if (!value) throw new Error("useConversations must be used inside <ConversationsProvider>");
  return value;
}

export function ConversationsProvider({ children }: { children: React.ReactNode }) {
  const [conversations, setConversations] = useState<Conversation[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setConversations(await listConversations(100));
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Couldn't load your conversations.");
    }
  }, []);

  const remove = useCallback(async (threadId: string) => {
    await deleteConversation(threadId);
    setConversations((list) => list?.filter((c) => c.thread_id !== threadId) ?? null);
  }, []);

  useEffect(() => {
    // Initial load; state is set when the request resolves.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void refresh();
  }, [refresh]);

  return (
    <ConversationsContext.Provider value={{ conversations, error, refresh, remove }}>
      {children}
    </ConversationsContext.Provider>
  );
}

/** The history in the rail: most recently active first; the open one is highlighted. */
export function ConversationList() {
  const { conversations, error, refresh } = useConversations();
  const pathname = usePathname();
  const activeId = pathname.startsWith("/chat/") ? decodeURIComponent(pathname.slice("/chat/".length)) : null;

  if (error && !conversations) {
    return (
      <div className="px-2 text-xs text-graphite">
        <p>{error}</p>
        <button type="button" onClick={() => void refresh()} className="mt-2 font-medium text-ink underline">
          Try again
        </button>
      </div>
    );
  }
  if (!conversations) return <p className="px-2 text-xs text-graphite">Loading conversations…</p>;
  if (!conversations.length) {
    return <p className="px-2 text-xs text-graphite">Your conversations will be listed here.</p>;
  }

  return (
    <>
      <h2 className="px-2 pb-2 text-xs text-graphite">Conversations</h2>
      <ul className="space-y-0.5">
        {conversations.map((c) => (
          <ConversationItem key={c.thread_id} conversation={c} active={c.thread_id === activeId} />
        ))}
      </ul>
    </>
  );
}

function ConversationItem({ conversation, active }: { conversation: Conversation; active: boolean }) {
  const { remove } = useConversations();
  const router = useRouter();
  const [confirming, setConfirming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const title = conversation.title || "Untitled conversation";

  async function confirmDelete() {
    setDeleting(true);
    setError(null);
    try {
      await remove(conversation.thread_id);
      if (active) router.push("/chat");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Couldn't delete it. Try again.");
      setDeleting(false);
    }
  }

  if (confirming) {
    return (
      <li className="rounded-sm bg-paper px-2 py-2">
        <p className="text-sm text-ink">Delete &ldquo;{title}&rdquo;?</p>
        {error && <p className="mt-1 text-xs text-live">{error}</p>}
        <div className="mt-2 flex gap-2 text-sm">
          <button
            type="button"
            onClick={() => void confirmDelete()}
            disabled={deleting}
            className="rounded-sm bg-ink px-2.5 py-1 font-medium text-paper disabled:opacity-60"
          >
            {deleting ? "Deleting…" : "Delete"}
          </button>
          <button
            type="button"
            onClick={() => setConfirming(false)}
            disabled={deleting}
            className="rounded-sm px-2.5 py-1 text-graphite hover:text-ink"
          >
            Cancel
          </button>
        </div>
      </li>
    );
  }

  return (
    <li className="group relative">
      <Link
        href={`/chat/${encodeURIComponent(conversation.thread_id)}`}
        aria-current={active ? "page" : undefined}
        title={title}
        className={`block truncate rounded-sm py-2 pr-9 pl-2 text-sm ${
          active ? "bg-paper font-medium text-ink" : "text-ink/80 hover:bg-paper/60 hover:text-ink"
        }`}
      >
        {title}
      </Link>
      <button
        type="button"
        onClick={() => setConfirming(true)}
        className="absolute top-1/2 right-1 -translate-y-1/2 rounded-sm p-1.5 text-graphite hover:text-ink md:opacity-0 md:group-hover:opacity-100 md:focus-visible:opacity-100"
        aria-label={`Delete conversation: ${title}`}
      >
        <TrashIcon size={16} />
      </button>
    </li>
  );
}
