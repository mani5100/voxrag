// Typed client for the RAG API, reached through this app's proxy (/api/rag/*).
import { readEvents } from "./sse";

export const API_BASE = "/api/rag";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// ── Shapes ─────────────────────────────────────────────────────────────

/** The signed-in account. Admins can also add shared documents. */
export type Account = { id: string; email: string; role: "user" | "admin"; created_at: string };

export type Conversation = {
  thread_id: string;
  title: string;
  turns: number;
  created_at: string;
  updated_at: string;
};

/** A saved message. Answers carry the passages they were based on (empty for older answers). */
export type Message = { role: "user" | "assistant"; content: string; sources?: Source[] };

export type ConversationDetail = { thread_id: string; messages: Message[] };

/** A passage given to the model. `cited` is null while streaming, until the answer is complete. */
export type Source = {
  ref: number;
  cited: boolean | null;
  source: string | null;
  document_id: string | null;
  page_start: number | null;
  page_end: number | null;
  section: string | null;
  rerank_score: number | null;
  content: string;
};

/** One stored document, as listed by the API (file-level metadata). `shared`: an admin added it
 *  for everyone; otherwise it's the signed-in person's own. */
export type StoredDocument = {
  document_id: string;
  source: string;
  shared: boolean;
  file_type?: string;
  size_bytes?: number;
  ingested_at?: string;
  total_pages?: number;
  title?: string | null;
  author?: string | null;
  [key: string]: unknown;
};

/** What indexing made of an upload (a job's `result` once it's ready). */
export type IngestResult = {
  status: "created" | "replaced" | "skipped";
  document_id: string;
  source: string;
  chunks?: number;
  replaced_document_ids?: string[];
  /** For "skipped": the name the identical file is already stored under. */
  stored_as?: string;
};

/** An upload being indexed in the background: queued → processing → ready or failed. */
export type UploadJob = {
  job_id: string;
  filename: string;
  size_bytes: number;
  shared: boolean;
  status: "queued" | "processing" | "ready" | "failed";
  result: IngestResult | null;
  error: string | null;
  created_at: string;
  updated_at: string;
};

/** Accepted files become jobs; files that can't be indexed are rejected at once, with the reason. */
export type UploadResult = {
  jobs: UploadJob[];
  rejected: Array<{ filename: string; error: string }>;
};

export type Health = { status: "ok" | "degraded"; qdrant: boolean };

export type Usage = Record<string, number> | null;

/** Events of /query/stream and /voice/query/stream, in the order they can arrive. */
export type StreamEvent =
  | { type: "transcript"; text: string; model: string; usage: Usage }
  | { type: "sources"; sources: Source[] }
  | { type: "token"; text: string }
  /** The first search found nothing: a wider one is running (the answer follows, with new sources). */
  | { type: "status"; stage: string; message: string }
  | { type: "audio"; seq: number; sentence: number; text?: string; pcm16Base64: string; sampleRate: number }
  | { type: "audio_done"; chunks: number; sentences: number }
  | { type: "audio_error"; error: string }
  | { type: "done"; cited: number[]; usage: Usage; threadId: string; searchQuery: string; widened: boolean }
  | { type: "error"; error: string };

// ── Requests ───────────────────────────────────────────────────────────

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await send(path, init);
  return (await response.json()) as T;
}

/** fetch through the proxy; a non-2xx response becomes an ApiError with the API's message. */
async function send(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Can't reach VoxRAG. Check your connection and try again.", 0);
  }
  if (!response.ok) {
    // The session ended (expired, or the account was deleted elsewhere): the proxy has cleared
    // the cookie, so sign in again and come back here.
    if (response.status === 401 && typeof window !== "undefined") goToSignIn();
    throw new ApiError(await errorMessage(response), response.status);
  }
  return response;
}

function goToSignIn() {
  const here = window.location.pathname + window.location.search;
  window.location.assign(here === "/chat" ? "/login" : `/login?next=${encodeURIComponent(here)}`);
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    const detail = body?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail[0]?.msg) return detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    // not JSON
  }
  return `The request failed (HTTP ${response.status}).`;
}

export const listConversations = (limit = 50, offset = 0) =>
  request<{ conversations: Conversation[] }>(`/conversations?limit=${limit}&offset=${offset}`).then(
    (r) => r.conversations,
  );

export const getConversation = (threadId: string) =>
  request<ConversationDetail>(`/conversations/${encodeURIComponent(threadId)}`);

export const deleteConversation = (threadId: string) =>
  request<{ status: string }>(`/conversations/${encodeURIComponent(threadId)}`, { method: "DELETE" });

export const listDocuments = (scope: "all" | "mine" | "shared" = "all") =>
  request<{ documents: StoredDocument[] }>(`/documents?scope=${scope}`).then((r) => r.documents);

export const deleteDocument = (documentId: string) =>
  request<{ status: string; chunks_deleted: number }>(`/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });

/** Hands files over for indexing. `shared` (admins only) makes them searchable by everyone. */
export function uploadDocuments(files: File[], options: { shared?: boolean; signal?: AbortSignal } = {}) {
  const form = new FormData();
  for (const file of files) form.append("file", file, file.name);
  form.append("scope", options.shared ? "shared" : "mine");
  return request<UploadResult>("/upload_document", { method: "POST", body: form, signal: options.signal });
}

/** Your uploads and how their indexing went, newest first. */
export const listUploads = (limit = 50) =>
  request<{ jobs: UploadJob[] }>(`/documents/jobs?limit=${limit}`).then((r) => r.jobs);

export const getHealth = () => request<Health>("/health");

/** A WAV of any text, spoken by the TTS service. */
export async function speak(text: string, signal?: AbortSignal): Promise<Blob> {
  const response = await send("/speak", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text }),
    signal,
  });
  return response.blob();
}

// ── Streams ────────────────────────────────────────────────────────────

export type StreamOptions = { threadId?: string; speak?: boolean; signal?: AbortSignal };

/** A typed question, answered as a stream. Abort the signal to stop generation. */
export async function* streamQuery(query: string, options: StreamOptions = {}): AsyncGenerator<StreamEvent> {
  const response = await send("/query/stream", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ query, thread_id: options.threadId, speak: options.speak ?? false }),
    signal: options.signal,
  });
  yield* toStreamEvents(response);
}

/** A spoken question (recorded audio), answered as a stream; spoken back unless speak is false. */
export async function* streamVoiceQuery(
  audio: Blob,
  filename: string,
  options: StreamOptions = {},
): AsyncGenerator<StreamEvent> {
  const form = new FormData();
  form.append("audio", audio, filename);
  if (options.threadId) form.append("thread_id", options.threadId);
  form.append("speak", String(options.speak ?? true));
  const response = await send("/voice/query/stream", { method: "POST", body: form, signal: options.signal });
  yield* toStreamEvents(response);
}

async function* toStreamEvents(response: Response): AsyncGenerator<StreamEvent> {
  for await (const { event, data } of readEvents(response)) {
    const d = data as Record<string, unknown>;
    switch (event) {
      case "transcript":
        yield { type: "transcript", text: String(d.text), model: String(d.model), usage: d.usage as Usage };
        break;
      case "sources":
        yield { type: "sources", sources: data as Source[] };
        break;
      case "token":
        yield { type: "token", text: String(data) };
        break;
      case "status":
        yield { type: "status", stage: String(d.stage), message: String(d.message) };
        break;
      case "audio":
        yield {
          type: "audio",
          seq: d.seq as number,
          sentence: d.sentence as number,
          text: d.text as string | undefined,
          pcm16Base64: d.pcm16_base64 as string,
          sampleRate: d.sample_rate as number,
        };
        break;
      case "audio_done":
        yield { type: "audio_done", chunks: d.chunks as number, sentences: d.sentences as number };
        break;
      case "audio_error":
        yield { type: "audio_error", error: String(d.error) };
        break;
      case "done":
        yield {
          type: "done",
          cited: d.cited as number[],
          usage: d.usage as Usage,
          threadId: String(d.thread_id),
          searchQuery: String(d.search_query),
          widened: Boolean(d.widened),
        };
        break;
      case "error":
        yield { type: "error", error: String(d.error) };
        break;
    }
  }
}

// ── Accounts ───────────────────────────────────────────────────────────
// Signing in and up go to /api/auth/*, which keeps the token in an httpOnly cookie.

async function authRequest(path: string, body?: object): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: body ? { "content-type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError("Can't reach VoxRAG. Check your connection and try again.", 0);
  }
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status);
  return response;
}

export async function signIn(email: string, password: string): Promise<Account> {
  return (await (await authRequest("/api/auth/login", { email, password })).json()).user;
}

export async function signUp(email: string, password: string): Promise<Account> {
  return (await (await authRequest("/api/auth/register", { email, password })).json()).user;
}

export async function signOut(): Promise<void> {
  await authRequest("/api/auth/logout");
}

export const getAccount = () => request<Account>("/auth/me");

/** Deletes the account and everything it owns. Signs out too. */
export const deleteAccount = (password: string) =>
  request<{ deleted: { documents: number; conversations: number; uploads: number } }>("/auth/me", {
    method: "DELETE",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ password }),
  });
