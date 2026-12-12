import { Wordmark } from "@/components/wordmark";

// Signing in and up: the line to say on the left, what stays private in the margin on the right
// (the margin is where the chat keeps its sources).
export default function AuthLayout({ children }: LayoutProps<"/">) {
  return (
    <div className="grid min-h-full lg:grid-cols-[minmax(0,1fr)_24rem]">
      <div className="flex flex-col px-6 pt-6 pb-12 md:px-16 md:pt-8">
        <Wordmark href="/login" />
        <main className="mt-[12vh] max-w-xl">{children}</main>
      </div>
      <aside
        aria-label="What stays private"
        className="border-line bg-rail px-6 py-10 md:px-16 lg:flex lg:flex-col lg:justify-end lg:border-l lg:px-10 lg:pb-16"
      >
        <h2 className="text-sm font-semibold text-ink">What stays private</h2>
        <ul className="type-read mt-4 space-y-4 text-lg text-ink">
          <li>The documents you upload are yours. Only your questions search them.</li>
          <li>Shared documents, added by an admin, are searched for everyone&rsquo;s questions.</li>
          <li>Your conversations are yours alone. Delete your account and everything goes with it.</li>
        </ul>
      </aside>
    </div>
  );
}
