"use client";

import { useState } from "react";
import type { Source } from "@/lib/api";
import { ChevronDownIcon } from "../icons";

/** Where a passage comes from: "handbook.pdf, p. 4" or "guide.md, Booking rooms". */
export function sourceLabel(source: Source): { file: string; place: string | null } {
  const file = source.source ?? "Unknown document";
  const { page_start: start, page_end: end } = source;
  const pages = start == null ? null : end == null || end === start ? `p. ${start}` : `pp. ${start}–${end}`;
  return { file, place: [pages, source.section].filter(Boolean).join(", ") || null };
}

const passages = (n: number) => `${n} ${n === 1 ? "passage" : "passages"}`;

/** The passages behind an answer, set like margin notes. While the answer is being written, every
 *  passage being read is shown; once it's done, the ones the answer cited. If it cited none,
 *  the passages that were searched are still listed, marked as searched rather than used. */
export function Sources({ sources, settled }: { sources: Source[]; settled: boolean }) {
  const cited = sources.filter((s) => s.cited);
  const based = settled && cited.length > 0;
  const shown = based ? cited : sources;
  if (!shown.length) return null;

  const heading = !settled
    ? `Reading ${passages(shown.length)}`
    : based
      ? `Based on ${passages(shown.length)}`
      : `Searched ${passages(shown.length)}`;

  return (
    <aside aria-label={based ? "Passages this answer is based on" : "Passages searched"} className="text-sm">
      <h3 className="mb-2 text-xs text-graphite">{heading}</h3>
      <ul className={`space-y-2 border-l-2 pl-3 ${based ? "border-cobalt/70" : "border-line"}`}>
        {shown.map((source) => (
          <SourceItem key={source.ref} source={source} />
        ))}
      </ul>
    </aside>
  );
}

function SourceItem({ source }: { source: Source }) {
  const [open, setOpen] = useState(false);
  const { file, place } = sourceLabel(source);
  return (
    <li>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="group flex w-full items-start gap-1 text-left"
      >
        <span className="min-w-0 flex-1">
          <span className="block truncate font-medium text-ink group-hover:underline">{file}</span>
          {place && <span className="block truncate text-xs text-graphite">{place}</span>}
        </span>
        <ChevronDownIcon
          size={16}
          className={`mt-0.5 shrink-0 text-graphite transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open && (
        <p className="type-read mt-1.5 max-h-64 overflow-y-auto text-[0.9375rem] whitespace-pre-line text-ink/85">
          {source.content}
        </p>
      )}
    </li>
  );
}
