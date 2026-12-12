// The signed-in session, server side. The RAG service's access token lives in an httpOnly cookie:
// page scripts can never read it (so a script injected into the page can't steal it), and the
// /api/rag proxy adds it to every call. SameSite=Lax keeps other sites from making requests that
// carry it. Imported only by route handlers and proxy.ts.
import type { NextRequest, NextResponse } from "next/server";

export const SESSION_COOKIE = "voxrag_session";
export const RAG_URL = (process.env.RAG_URL ?? "http://localhost:8000").replace(/\/$/, "");

export function setSession(response: NextResponse, request: NextRequest, token: string, maxAge: number) {
  response.cookies.set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "lax",
    secure: request.nextUrl.protocol === "https:",
    path: "/",
    maxAge, // the token's own lifetime: the browser drops the cookie when the token expires
  });
}

export function clearSession(response: { cookies: NextResponse["cookies"] } | Headers) {
  if (response instanceof Headers) {
    response.append("set-cookie", `${SESSION_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax`);
  } else {
    response.cookies.set(SESSION_COOKIE, "", { path: "/", maxAge: 0 });
  }
}

/** Where to go after signing in: a path inside this app, never another site. */
export function safeNext(value: string | null | undefined): string {
  return value && value.startsWith("/") && !value.startsWith("//") && !value.startsWith("/\\") ? value : "/chat";
}
