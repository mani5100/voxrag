import Link from "next/link";

/** The wordmark is set like a spoken line: condensed, heavy. */
export function Wordmark({ href = "/chat", className = "" }: { href?: string; className?: string }) {
  return (
    <Link href={href} className={`type-said text-2xl leading-none tracking-tight ${className}`}>
      VoxRAG
    </Link>
  );
}
