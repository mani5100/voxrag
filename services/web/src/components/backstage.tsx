import Link from "next/link";
import { ArrowLeftIcon } from "./icons";

/** The frame of the places behind the chat (documents, your account): an ink band marks them as
 *  backstage, with the way back to the chat. */
export function Backstage({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-full flex-col">
      <header className="bg-ink text-paper">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-5">
          <Link href="/chat" className="type-said text-2xl leading-none">
            VoxRAG
          </Link>
          <Link href="/chat" className="flex items-center gap-2 rounded-sm px-2 py-1.5 text-paper/80 hover:text-paper">
            <ArrowLeftIcon size={18} />
            Back to chat
          </Link>
        </div>
      </header>
      <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-10">{children}</main>
    </div>
  );
}
