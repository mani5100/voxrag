import type { Metadata } from "next";
import Link from "next/link";
import { Wordmark } from "@/components/wordmark";

export const metadata: Metadata = { title: "Not found" };

// An address that isn't part of VoxRAG.
export default function NotFound() {
  return (
    <div className="flex min-h-full flex-col px-6 pt-6 pb-12 md:px-16 md:pt-8">
      <Wordmark />
      <main className="mt-[14vh] max-w-xl">
        <h1 className="type-said text-[clamp(3.25rem,8vw,6.5rem)] leading-[0.9] text-ink">Nothing here.</h1>
        <p className="type-read mt-5 text-lg text-graphite">
          This address isn&rsquo;t part of VoxRAG. It may be mistyped, or the page has moved.
        </p>
        <Link
          href="/chat"
          className="mt-8 inline-block rounded-sm bg-cobalt px-6 py-3 font-medium text-paper hover:bg-cobalt-deep"
        >
          Go to the chat
        </Link>
      </main>
    </div>
  );
}
