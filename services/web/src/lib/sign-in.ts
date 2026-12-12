// Signing in and creating an account: the credentials go to the RAG service, and the token it
// returns is put in the session cookie. The browser only gets the account, never the token.
import { type NextRequest, NextResponse } from "next/server";
import { RAG_URL, setSession } from "./session";

type Session = { access_token: string; expires_in: number; user: unknown };

export async function startSession(request: NextRequest, path: "/auth/login" | "/auth/register") {
  let upstream: Response;
  try {
    upstream = await fetch(`${RAG_URL}${path}`, {
      method: "POST",
      headers: forwardedHeaders(request),
      body: await request.text(),
      cache: "no-store",
    });
  } catch {
    return NextResponse.json(
      { detail: "VoxRAG's server isn't reachable right now. Try again in a moment." },
      { status: 502 },
    );
  }
  const body = await upstream.json().catch(() => ({ detail: "Something went wrong. Try again." }));
  if (!upstream.ok) {
    const headers = new Headers();
    const retry = upstream.headers.get("retry-after");
    if (retry) headers.set("retry-after", retry);
    return NextResponse.json(body, { status: upstream.status, headers });
  }
  const session = body as Session;
  const response = NextResponse.json({ user: session.user }, { status: upstream.status });
  setSession(response, request, session.access_token, session.expires_in);
  return response;
}

// The RAG service limits new accounts per client address. It only believes X-Forwarded-For when
// told to (TRUST_FORWARDED_FOR), which is right only when a proxy you run in front sets it.
function forwardedHeaders(request: NextRequest): Headers {
  const headers = new Headers({ "content-type": "application/json" });
  const forwarded = request.headers.get("x-forwarded-for");
  if (forwarded) headers.set("x-forwarded-for", forwarded);
  return headers;
}
