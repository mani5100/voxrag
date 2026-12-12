import type { Metadata } from "next";
import { Suspense } from "react";
import { Chat } from "@/components/chat/chat";

export const metadata: Metadata = { title: "Chat" };

// The chat lives in this layout, not the page: a layout stays mounted when the address changes
// between /chat and /chat/<id>, so the answer being written survives the new chat getting its id.
export default function ChatLayout({ children }: LayoutProps<"/chat">) {
  return (
    <>
      <Suspense>
        <Chat />
      </Suspense>
      {children}
    </>
  );
}
