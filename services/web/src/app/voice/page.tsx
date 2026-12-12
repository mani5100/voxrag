import type { Metadata } from "next";
import { Suspense } from "react";
import { VoiceMode } from "@/components/voice/voice-mode";

export const metadata: Metadata = { title: "Voice mode" };

// /voice starts a new conversation; /voice?thread=<id> continues one from the chat.
export default function VoicePage() {
  return (
    <Suspense fallback={<main className="h-full bg-night" />}>
      <VoiceMode />
    </Suspense>
  );
}
