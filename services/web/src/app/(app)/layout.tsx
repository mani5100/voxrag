import { Suspense } from "react";
import { AppRail } from "@/components/app-rail";
import { ConversationList, ConversationsProvider } from "@/components/conversations";

export default function ChatAreaLayout({ children }: LayoutProps<"/">) {
  return (
    <ConversationsProvider>
      <div className="flex h-full flex-col md:flex-row">
        <AppRail>
          <Suspense>
            <ConversationList />
          </Suspense>
        </AppRail>
        <main className="flex min-h-0 min-w-0 flex-1 flex-col">{children}</main>
      </div>
    </ConversationsProvider>
  );
}
