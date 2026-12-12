import type { Metadata } from "next";
import { DocumentsManager } from "@/components/documents/documents-manager";

export const metadata: Metadata = { title: "Documents" };

export default function DocumentsPage() {
  return (
    <>
      <h1 className="type-said text-4xl text-ink">Documents</h1>
      <p className="type-read mt-3 max-w-[60ch] text-lg text-graphite">
        Everything VoxRAG answers from. Files you add are searched only for your questions; shared ones,
        added by an admin, for everyone&rsquo;s. Delete a document and answers stop using it straight away.
      </p>
      <DocumentsManager />
    </>
  );
}
