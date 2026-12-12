import type { NextRequest } from "next/server";
import { startSession } from "@/lib/sign-in";

export function POST(request: NextRequest) {
  return startSession(request, "/auth/register");
}
