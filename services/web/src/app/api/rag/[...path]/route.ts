// Proxy to the RAG service: the browser only talks to this app, so the API needs no CORS and
// its address stays private. Bodies are streamed both ways (uploads in, answer streams out), and
// a client that goes away cancels the upstream request, which stops generation.
// The signed-in user's token is taken from the session cookie and sent as a bearer token; when
// the RAG service no longer accepts it (expired, account deleted) the cookie is cleared.
import type { NextRequest } from "next/server";
import { clearSession, RAG_URL, SESSION_COOKIE } from "@/lib/session";

const REQUEST_HEADERS = ["content-type", "accept"];
const RESPONSE_HEADERS = ["content-type", "content-disposition", "x-thread-id", "x-sample-rate"];

async function forward(request: NextRequest, { params }: RouteContext<"/api/rag/[...path]">) {
  const { path } = await params;
  // Signing in goes through /api/auth/*, which keeps the token out of the browser.
  if (path[0] === "auth" && path[1] !== "me") {
    return Response.json({ detail: "Not found" }, { status: 404 });
  }
  const url = `${RAG_URL}/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`;

  const headers = new Headers();
  for (const name of REQUEST_HEADERS) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const token = request.cookies.get(SESSION_COOKIE)?.value;
  if (token) headers.set("authorization", `Bearer ${token}`);
  const hasBody = request.method !== "GET" && request.method !== "HEAD";

  let upstream: Response;
  try {
    upstream = await fetch(url, {
      method: request.method,
      headers,
      body: hasBody ? request.body : undefined,
      // Required by Node's fetch to stream a request body.
      ...(hasBody ? { duplex: "half" } : {}),
      signal: request.signal,
      cache: "no-store",
      redirect: "manual",
    } as RequestInit);
  } catch (error) {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    console.error(`RAG service unreachable at ${RAG_URL}:`, error);
    return Response.json(
      { detail: "The answer service isn't reachable. Check that the RAG service is running." },
      { status: 502 },
    );
  }

  const responseHeaders = new Headers();
  for (const name of RESPONSE_HEADERS) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }
  const accountDeleted = path.join("/") === "auth/me" && request.method === "DELETE" && upstream.ok;
  if (upstream.status === 401 || accountDeleted) clearSession(responseHeaders);
  // Event streams must reach the browser as they're written: no caching, compression or buffering.
  if (upstream.headers.get("content-type")?.startsWith("text/event-stream")) {
    responseHeaders.set("cache-control", "no-cache, no-transform");
    responseHeaders.set("x-accel-buffering", "no");
  }
  return new Response(upstream.body, { status: upstream.status, headers: responseHeaders });
}

export { forward as GET, forward as POST, forward as DELETE };
