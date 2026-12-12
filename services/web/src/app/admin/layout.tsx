import Link from "next/link";
import { ArrowLeftIcon } from "@/components/icons";

// The admin area is backstage: an ink band marks it as a different place from the chat.
export default function AdminLayout({ children }: LayoutProps<"/admin">) {
  return (
    <div className="flex min-h-full flex-col">
      <header className="bg-ink text-paper">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-5">
          <div className="flex items-baseline gap-4">
            <Link href="/admin/documents" className="type-said text-2xl leading-none">
              VoxRAG
            </Link>
            <span className="text-paper/70">Admin</span>
          </div>
          <Link
            href="/chat"
            className="flex items-center gap-2 rounded-sm px-2 py-1.5 text-paper/80 hover:text-paper"
          >
            <ArrowLeftIcon size={18} />
            Back to chat
          </Link>
        </div>
      </header>
      <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-10">{children}</main>
    </div>
  );
}
