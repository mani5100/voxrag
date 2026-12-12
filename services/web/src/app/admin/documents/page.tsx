import type { Metadata } from "next";

export const metadata: Metadata = { title: "Documents" };

// Upload, list and delete arrive in task 6.
export default function DocumentsPage() {
  return (
    <>
      <h1 className="type-said text-4xl text-ink">Documents</h1>
      <p className="type-read mt-3 max-w-[56ch] text-lg text-graphite">
        Everything VoxRAG answers from. Add PDF, Word, text or Markdown files; remove a document and it
        stops being used in answers straight away.
      </p>
    </>
  );
}
