"use client";

import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  type Account,
  ApiError,
  deleteDocument,
  getAccount,
  listDocuments,
  listUploads,
  type StoredDocument,
  type UploadJob,
  uploadDocuments,
} from "@/lib/api";

const ACCEPT = ".pdf,.docx,.txt,.md";
const POLL_MS = 1500;

type Rejected = { key: string; filename: string; error: string };

/** Add, follow and delete documents. Uploads are indexed in the background: each file shows up as
 *  "waiting", then "reading", then joins the list below (or says why it couldn't be added). */
export function DocumentsManager() {
  const [account, setAccount] = useState<Account | null>(null);
  const [documents, setDocuments] = useState<StoredDocument[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  // Uploads followed on this page: the ones sent from here, and any still running when it opened.
  const [jobs, setJobs] = useState<UploadJob[]>([]);
  const [rejected, setRejected] = useState<Rejected[]>([]);
  const [sending, setSending] = useState(0);
  const [sendError, setSendError] = useState<string | null>(null);
  const [shareWithEveryone, setShareWithEveryone] = useState(false);

  // The latest jobs, for the poller to compare against (state updates don't apply synchronously).
  const jobsRef = useRef<UploadJob[]>([]);
  useEffect(() => {
    jobsRef.current = jobs;
  }, [jobs]);

  const isAdmin = account?.role === "admin";
  const active = jobs.some((j) => j.status === "queued" || j.status === "processing");

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
      setLoadError(null);
    } catch (e) {
      setLoadError(e instanceof ApiError ? e.message : "The documents couldn't be loaded.");
    }
  }, []);

  // First load: who you are, your documents, and uploads that are still being read.
  useEffect(() => {
    let live = true;
    getAccount()
      .then((a) => live && setAccount(a))
      .catch(() => {});
    listUploads()
      .then((all) => live && setJobs(all.filter((j) => j.status === "queued" || j.status === "processing")))
      .catch(() => {});
    void (async () => {
      try {
        const docs = await listDocuments();
        if (live) setDocuments(docs);
      } catch (e) {
        if (live) setLoadError(e instanceof ApiError ? e.message : "The documents couldn't be loaded.");
      }
    })();
    return () => {
      live = false;
    };
  }, []);

  // While anything is being read, check on it; when one finishes, the list below gains it.
  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(async () => {
      let latest: UploadJob[];
      try {
        latest = await listUploads();
      } catch {
        return; // try again on the next tick
      }
      const byId = new Map(latest.map((j) => [j.job_id, j]));
      const before = jobsRef.current;
      const after = before.map((job) => byId.get(job.job_id) ?? job);
      jobsRef.current = after;
      setJobs(after);
      if (after.some((job, i) => job.status === "ready" && before[i].status !== "ready")) void refreshDocuments();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [active, refreshDocuments]);

  const send = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      setSendError(null);
      setSending(files.length);
      try {
        const result = await uploadDocuments(files, { shared: isAdmin && shareWithEveryone });
        setJobs((current) => [...result.jobs, ...current]);
        setRejected((current) => [
          ...result.rejected.map((r) => ({ ...r, key: `${r.filename}-${crypto.randomUUID()}` })),
          ...current,
        ]);
      } catch (e) {
        setSendError(e instanceof ApiError ? e.message : "The files couldn't be sent. Try again.");
      } finally {
        setSending(0);
      }
    },
    [isAdmin, shareWithEveryone],
  );

  const finishedCount = jobs.filter((j) => j.status === "ready" || j.status === "failed").length + rejected.length;
  const clearFinished = () => {
    setJobs((current) => current.filter((j) => j.status === "queued" || j.status === "processing"));
    setRejected([]);
  };

  const remove = async (doc: StoredDocument) => {
    await deleteDocument(doc.document_id);
    setDocuments((current) => current?.filter((d) => d.document_id !== doc.document_id) ?? null);
  };

  const yours = documents?.filter((d) => !d.shared) ?? [];
  const shared = documents?.filter((d) => d.shared) ?? [];

  return (
    <>
      <AddFiles
        onFiles={send}
        sending={sending}
        isAdmin={isAdmin}
        shareWithEveryone={shareWithEveryone}
        onShareChange={setShareWithEveryone}
      />

      {sendError && (
        <p role="alert" className="mt-4 rounded-sm border border-live/40 bg-live/5 px-3 py-2.5 text-sm text-ink">
          {sendError}
        </p>
      )}

      {(jobs.length > 0 || rejected.length > 0) && (
        <section aria-labelledby="uploads-heading" className="mt-10">
          <div className="flex items-baseline justify-between gap-4">
            <h2 id="uploads-heading" className="text-lg font-semibold text-ink">
              Adding
            </h2>
            {finishedCount > 0 && (
              <button type="button" onClick={clearFinished} className="rounded-sm text-sm text-graphite hover:text-ink">
                Clear finished
              </button>
            )}
          </div>
          <ul className="mt-3 border-t border-line" aria-live="polite">
            {rejected.map((r) => (
              <UploadRow key={r.key} name={r.filename} tone="failed" status={r.error} />
            ))}
            {jobs.map((job) => (
              <UploadRow key={job.job_id} name={job.filename} shared={job.shared} {...describe(job)} />
            ))}
          </ul>
        </section>
      )}

      {loadError && (
        <div role="alert" className="mt-10 rounded-sm border border-live/40 bg-live/5 px-3 py-2.5 text-sm text-ink">
          <p>{loadError}</p>
          <button type="button" onClick={refreshDocuments} className="mt-1.5 font-medium underline">
            Try again
          </button>
        </div>
      )}

      {documents === null && !loadError ? (
        <p className="mt-12 text-graphite">Loading documents…</p>
      ) : (
        documents && (
          <>
            <DocumentList
              heading="Yours"
              documents={yours}
              canDelete={() => true}
              onDelete={remove}
              empty="Nothing of yours yet. Add a file above and your questions will search it too."
            />
            <DocumentList
              heading="Shared with everyone"
              documents={shared}
              canDelete={() => isAdmin}
              onDelete={remove}
              empty={
                isAdmin
                  ? "No shared documents yet. Add a file above with “Everyone” chosen."
                  : "No shared documents yet."
              }
            />
          </>
        )
      )}
    </>
  );
}

// ── Adding files ───────────────────────────────────────────────────────

function AddFiles({
  onFiles,
  sending,
  isAdmin,
  shareWithEveryone,
  onShareChange,
}: {
  onFiles: (files: File[]) => void;
  sending: number;
  isAdmin: boolean;
  shareWithEveryone: boolean;
  onShareChange: (value: boolean) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const hintId = useId();

  // Files can be dropped anywhere on the page; while they're held over it, the page says so.
  useEffect(() => {
    let depth = 0;
    const hasFiles = (e: DragEvent) => e.dataTransfer?.types.includes("Files") ?? false;
    const enter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      depth += 1;
      setDragging(true);
    };
    const leave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragging(false);
    };
    const over = (e: DragEvent) => {
      if (hasFiles(e)) e.preventDefault(); // allows the drop
    };
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      setDragging(false);
      onFiles(Array.from(e.dataTransfer?.files ?? []));
    };
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragleave", leave);
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
    };
  }, [onFiles]);

  return (
    <section aria-label="Add documents" className="mt-10 rounded-sm border border-line bg-white px-5 py-6 md:px-7">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-4">
        <button
          type="button"
          onClick={() => input.current?.click()}
          disabled={sending > 0}
          aria-describedby={hintId}
          className="rounded-sm bg-cobalt px-5 py-3 font-medium text-paper hover:bg-cobalt-deep disabled:cursor-wait disabled:opacity-70"
        >
          {sending > 0 ? `Sending ${sending === 1 ? "1 file" : `${sending} files`}…` : "Choose files"}
        </button>
        <p id={hintId} className="text-graphite">
          <span className="max-sm:hidden">or drop them anywhere on this page. </span>PDF, Word, text or Markdown, up
          to 25 MB each.
        </p>
      </div>

      {isAdmin && (
        <fieldset className="mt-5 border-t border-line pt-4">
          <legend className="sr-only">Who can search them</legend>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <span className="text-sm font-medium text-ink" aria-hidden="true">
              Who can search them
            </span>
            <ShareOption checked={!shareWithEveryone} onChange={() => onShareChange(false)} label="Only me" />
            <ShareOption checked={shareWithEveryone} onChange={() => onShareChange(true)} label="Everyone" />
          </div>
        </fieldset>
      )}

      <input
        ref={input}
        type="file"
        multiple
        accept={ACCEPT}
        className="hidden"
        onChange={(e) => {
          onFiles(Array.from(e.target.files ?? []));
          e.target.value = ""; // the same file can be chosen again
        }}
      />

      {dragging && (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 z-50 grid place-items-center bg-cobalt/95 px-6 text-center text-paper"
        >
          <div>
            <p className="type-said text-[clamp(3rem,9vw,7rem)] leading-[0.9]">Drop to add.</p>
            <p className="type-read mt-4 text-xl text-paper/85">
              {isAdmin && shareWithEveryone ? "Everyone's questions will search them." : "Only your questions will search them."}
            </p>
          </div>
        </div>
      )}
    </section>
  );
}

function ShareOption({ checked, onChange, label }: { checked: boolean; onChange: () => void; label: string }) {
  return (
    <label className="flex cursor-pointer items-center gap-2 text-ink">
      <input type="radio" name="share" checked={checked} onChange={onChange} className="size-4 accent-cobalt" />
      {label}
    </label>
  );
}

// ── Uploads in progress ────────────────────────────────────────────────

type Tone = "waiting" | "working" | "done" | "failed";

function describe(job: UploadJob): { tone: Tone; status: string } {
  switch (job.status) {
    case "queued":
      return { tone: "waiting", status: "Waiting to be read" };
    case "processing":
      return { tone: "working", status: "Reading and indexing…" };
    case "failed":
      return { tone: "failed", status: job.error ?? "It couldn't be added." };
    case "ready": {
      const result = job.result;
      if (result?.status === "skipped") {
        const as = result.stored_as && result.stored_as !== job.filename ? ` as “${result.stored_as}”` : "";
        return { tone: "done", status: `Already here${as}, so nothing changed` };
      }
      if (result?.status === "replaced") return { tone: "done", status: "Added, replacing the older version" };
      return { tone: "done", status: "Added" };
    }
  }
}

const TONE_DOT: Record<Tone, string> = {
  waiting: "border-2 border-graphite/60",
  working: "bg-cobalt motion-safe:animate-pulse",
  done: "bg-ink",
  failed: "bg-live",
};

function UploadRow({ name, status, tone, shared }: { name: string; status: string; tone: Tone; shared?: boolean }) {
  return (
    <li className="flex flex-col gap-1 border-b border-line py-3 sm:flex-row sm:items-baseline sm:gap-4">
      <span className="flex min-w-0 items-baseline gap-3 sm:w-1/2">
        <span className={`inline-block size-2.5 shrink-0 translate-y-[-1px] rounded-full ${TONE_DOT[tone]}`} aria-hidden="true" />
        <span className="truncate font-medium text-ink" title={name}>
          {name}
        </span>
        {shared && <span className="shrink-0 text-sm text-graphite">Shared</span>}
      </span>
      <span className={`pl-5.5 text-sm sm:pl-0 ${tone === "failed" ? "text-ink" : "text-graphite"}`}>{status}</span>
    </li>
  );
}

// ── Stored documents ───────────────────────────────────────────────────

function DocumentList({
  heading,
  documents,
  canDelete,
  onDelete,
  empty,
}: {
  heading: string;
  documents: StoredDocument[];
  canDelete: (doc: StoredDocument) => boolean;
  onDelete: (doc: StoredDocument) => Promise<void>;
  empty: string;
}) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="mt-12">
      <h2 id={headingId} className="text-lg font-semibold text-ink">
        {heading} <span className="font-normal text-graphite">{documents.length}</span>
      </h2>
      {documents.length === 0 ? (
        <p className="mt-3 border-t border-line pt-4 text-graphite">{empty}</p>
      ) : (
        <>
          <div className="mt-3 hidden grid-cols-[minmax(0,1fr)_5rem_5.5rem_7rem_6rem] gap-4 border-b border-line pb-2 text-sm text-graphite md:grid">
            <span>Name</span>
            <span className="text-right">Pages</span>
            <span className="text-right">Size</span>
            <span>Added</span>
            <span />
          </div>
          <ul className="max-md:mt-3 max-md:border-t max-md:border-line">
            {[...documents]
              .sort((a, b) => (b.ingested_at ?? "").localeCompare(a.ingested_at ?? ""))
              .map((doc) => (
                <DocumentRow key={doc.document_id} doc={doc} deletable={canDelete(doc)} onDelete={onDelete} />
              ))}
          </ul>
        </>
      )}
    </section>
  );
}

function DocumentRow({
  doc,
  deletable,
  onDelete,
}: {
  doc: StoredDocument;
  deletable: boolean;
  onDelete: (doc: StoredDocument) => Promise<void>;
}) {
  const [confirming, setConfirming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const title = doc.title && doc.title !== doc.source ? doc.title : null;

  async function confirmDelete() {
    setDeleting(true);
    setError(null);
    try {
      await onDelete(doc);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "It couldn't be deleted. Try again.");
      setDeleting(false);
    }
  }

  if (confirming) {
    return (
      <li className="flex flex-col gap-3 border-b border-line bg-live/5 px-3 py-4 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-ink">
          Delete <span className="font-medium break-all">{doc.source}</span>?{" "}
          <span className="text-graphite">
            {doc.shared ? "No one's answers will use it any more." : "Your answers won't use it any more."}
          </span>
          {error && (
            <span role="alert" className="mt-1 block text-sm">
              {error}
            </span>
          )}
        </p>
        <div className="flex shrink-0 gap-2">
          <button
            type="button"
            onClick={confirmDelete}
            disabled={deleting}
            className="rounded-sm bg-live px-4 py-2 font-medium text-paper hover:brightness-95 disabled:opacity-70"
          >
            {deleting ? "Deleting…" : "Delete"}
          </button>
          <button
            type="button"
            onClick={() => setConfirming(false)}
            disabled={deleting}
            className="rounded-sm px-4 py-2 text-ink hover:bg-rail"
          >
            Keep it
          </button>
        </div>
      </li>
    );
  }

  return (
    <li className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 border-b border-line py-3.5 md:grid-cols-[minmax(0,1fr)_5rem_5.5rem_7rem_6rem] md:items-baseline">
      <div className="min-w-0">
        <p className="truncate font-medium text-ink" title={doc.source}>
          {doc.source}
        </p>
        {title && <p className="type-read truncate text-graphite">{title}</p>}
      </div>
      <p className="col-start-1 row-start-2 text-sm text-graphite md:hidden">
        {[pages(doc), size(doc.size_bytes), added(doc.ingested_at)].filter(Boolean).join(", ")}
      </p>
      <span className="hidden text-right text-graphite tabular-nums md:block">{doc.total_pages ?? "–"}</span>
      <span className="hidden text-right text-graphite tabular-nums md:block">{size(doc.size_bytes) ?? "–"}</span>
      <span className="hidden text-graphite md:block">{added(doc.ingested_at) ?? "–"}</span>
      <span className="row-span-2 text-right md:row-span-1">
        {deletable && (
          <button
            type="button"
            onClick={() => setConfirming(true)}
            className="rounded-sm px-2 py-1 text-sm text-graphite hover:bg-rail hover:text-ink"
            aria-label={`Delete ${doc.source}`}
          >
            Delete
          </button>
        )}
      </span>
    </li>
  );
}

function pages(doc: StoredDocument): string | null {
  if (!doc.total_pages) return null;
  return doc.total_pages === 1 ? "1 page" : `${doc.total_pages} pages`;
}

function size(bytes: number | undefined): string | null {
  if (bytes === undefined) return null;
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

const dateFormat = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", year: "numeric" });

function added(iso: string | undefined): string | null {
  return iso ? dateFormat.format(new Date(iso)) : null;
}
