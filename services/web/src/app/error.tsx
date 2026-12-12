"use client";

import Link from "next/link";
import { useEffect } from "react";
import { Wordmark } from "@/components/wordmark";

// Something broke while showing a page. Trying again re-renders it; the chat is always a way out.
export default function ErrorPage({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <div className="flex min-h-full flex-col px-6 pt-6 pb-12 md:px-16 md:pt-8">
      <Wordmark />
      <main className="mt-[14vh] max-w-xl">
        <h1 className="type-said text-[clamp(3.25rem,8vw,6.5rem)] leading-[0.9] text-ink">This page broke.</h1>
        <p className="type-read mt-5 text-lg text-graphite">
          Something went wrong while showing it. Your documents and conversations are safe. Try again, or go back to
          the chat.
        </p>
        <div className="mt-8 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={retry}
            className="rounded-sm bg-cobalt px-6 py-3 font-medium text-paper hover:bg-cobalt-deep"
          >
            Try again
          </button>
          <Link href="/chat" className="rounded-sm px-6 py-3 font-medium text-ink hover:bg-rail">
            Go to the chat
          </Link>
        </div>
      </main>
    </div>
  );
}
