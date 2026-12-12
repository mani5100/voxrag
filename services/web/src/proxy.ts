// Sends visitors who aren't signed in to /login (and signed-in ones away from it). This only
// checks that a session cookie is there; the RAG service checks the token itself on every call,
// and an expired or revoked token clears the cookie (see /api/rag), which lands here again.
import { type NextRequest, NextResponse } from "next/server";
import { SESSION_COOKIE, safeNext } from "@/lib/session";

const AUTH_PAGES = ["/login", "/signup"];

export function proxy(request: NextRequest) {
  const signedIn = request.cookies.has(SESSION_COOKIE);
  const { pathname, search } = request.nextUrl;
  const onAuthPage = AUTH_PAGES.includes(pathname);

  if (onAuthPage && signedIn) {
    return NextResponse.redirect(new URL(safeNext(request.nextUrl.searchParams.get("next")), request.url));
  }
  if (!onAuthPage && !signedIn) {
    const login = new URL("/login", request.url);
    if (pathname !== "/" && pathname !== "/chat") login.searchParams.set("next", pathname + search);
    return NextResponse.redirect(login);
  }
  return NextResponse.next();
}

export const config = {
  // Pages only: not the API routes (they answer 401 themselves), Next's files or static assets.
  matcher: ["/((?!api|_next/static|_next/image|favicon.ico|.*\\.(?:png|jpg|jpeg|svg|ico|webp|txt)$).*)"],
};
