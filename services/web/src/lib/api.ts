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

/** One stored document, as listed by the API (file-level metadata). */
export type StoredDocument = {
  document_id: string;
  source: string;
  file_type?: string;
  size_bytes?: number;
  ingested_at?: string;
  total_pages?: number;
  title?: string | null;
  author?: string | null;
  [key: string]: unknown;
};

export type UploadResult = {
  status: "completed";
  successful_uploads: Array<{
    status: string;
    document_id: string;
    source: string;
    chunks?: number;
    reason?: string;
    stored_as?: string;
    replaced_document_ids?: string[];
  }>;
  failed_uploads: Array<{ filename: string; error: string }>;
  total_processed: number;
  total_failed: number;
};

export type Health = { status: "ok" | "degraded"; qdrant: boolean };

export type Usage = Record<string, number> | null;

/** Events of /query/stream and /voice/query/stream, in the order they can arrive. */
export type StreamEvent =
  | { type: "transcript"; text: string; model: string; usage: Usage }
  | { type: "sources"; sources: Source[] }
  | { type: "token"; text: string }
  | { type: "audio"; seq: number; sentence: number; text?: string; pcm16Base64: string; sampleRate: number }
  | { type: "audio_done"; chunks: number; sentences: number }
  | { type: "audio_error"; error: string }
  | { type: "done"; cited: number[]; usage: Usage; threadId: string; searchQuery: string }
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
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status);
  return response;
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

export const listDocuments = () =>
  request<{ documents: StoredDocument[] }>("/documents").then((r) => r.documents);

export const deleteDocument = (documentId: string) =>
  request<{ status: string; chunks_deleted: number }>(`/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });

export function uploadDocuments(files: File[], signal?: AbortSignal) {
  const form = new FormData();
  for (const file of files) form.append("file", file, file.name);
  return request<UploadResult>("/upload_document", { method: "POST", body: form, signal });
}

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
        };
        break;
      case "error":
        yield { type: "error", error: String(d.error) };
        break;
    }
  }
}
