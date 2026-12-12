import { NextResponse } from "next/server";
import { clearSession } from "@/lib/session";

// Signing out forgets the token in this browser. (Tokens are short-lived and checked on every
// request; deleting the account ends them everywhere at once.)
export function POST() {
  const response = new NextResponse(null, { status: 204 });
  clearSession(response);
  return response;
}
