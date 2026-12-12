"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useId, useState } from "react";
import { ApiError, signIn, signUp } from "@/lib/api";

const PASSWORD_MIN = 8;

/** Sign in or create an account. On success the session cookie is set and we go where the
 *  person was headed (?next=), or to the chat. */
export function AuthForm({ mode }: { mode: "sign-in" | "sign-up" }) {
  const params = useSearchParams();
  const next = safeNext(params.get("next"));
  const deleted = params.get("deleted") === "1";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ids = { email: useId(), password: useId(), hint: useId(), error: useId() };
  const signingUp = mode === "sign-up";

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    if (signingUp && password.length < PASSWORD_MIN) {
      setError(`Use a password of at least ${PASSWORD_MIN} characters.`);
      return;
    }
    setPending(true);
    try {
      await (signingUp ? signUp : signIn)(email.trim(), password);
      // A full navigation, so every part of the app starts fresh as this user.
      window.location.assign(next);
    } catch (e) {
      setError(e instanceof ApiError ? friendly(e) : "Something went wrong. Try again.");
      setPending(false);
    }
  }

  const switchHref = `${signingUp ? "/login" : "/signup"}${next === "/chat" ? "" : `?next=${encodeURIComponent(next)}`}`;
  const field =
    "mt-1.5 w-full rounded-sm border border-line bg-white px-3.5 py-3 text-base text-ink placeholder:text-graphite/60 focus:border-cobalt focus:outline-none focus-visible:outline-2 focus-visible:outline-offset-0 focus-visible:outline-cobalt";

  return (
    <>
      <h1 className="type-said text-[clamp(3.25rem,8vw,6.5rem)] leading-[0.9] text-ink">
        {signingUp ? "Make an account." : "Sign in to ask."}
      </h1>
      <p className="type-read mt-5 max-w-[40ch] text-lg text-graphite">
        {signingUp
          ? "Then upload your documents and ask them anything, typed or out loud."
          : "Ask your documents anything, typed or out loud."}
      </p>

      {deleted && (
        <p role="status" className="mt-8 max-w-sm border-l-2 border-ink pl-3 text-ink">
          Your account and everything in it were deleted.
        </p>
      )}

      <form onSubmit={submit} noValidate className="mt-10 max-w-sm space-y-5" aria-describedby={error ? ids.error : undefined}>
        <div>
          <label htmlFor={ids.email} className="text-sm font-medium text-ink">
            Email
          </label>
          <input
            id={ids.email}
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className={field}
          />
        </div>
        <div>
          <div className="flex items-baseline justify-between">
            <label htmlFor={ids.password} className="text-sm font-medium text-ink">
              Password
            </label>
            <button
              type="button"
              onClick={() => setShowPassword((s) => !s)}
              className="rounded-sm text-sm text-graphite hover:text-ink"
              aria-controls={ids.password}
            >
              {showPassword ? "Hide" : "Show"}
            </button>
          </div>
          <input
            id={ids.password}
            type={showPassword ? "text" : "password"}
            autoComplete={signingUp ? "new-password" : "current-password"}
            required
            minLength={signingUp ? PASSWORD_MIN : undefined}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            aria-describedby={signingUp ? ids.hint : undefined}
            className={field}
          />
          {signingUp && (
            <p id={ids.hint} className="mt-1.5 text-sm text-graphite">
              At least {PASSWORD_MIN} characters.
            </p>
          )}
        </div>

        {error && (
          <p id={ids.error} role="alert" className="rounded-sm border border-live/40 bg-live/5 px-3 py-2.5 text-sm text-ink">
            {error}
          </p>
        )}

        <button
          type="submit"
          disabled={pending || !email || !password}
          className="rounded-sm bg-cobalt px-6 py-3 font-medium text-paper hover:bg-cobalt-deep disabled:cursor-not-allowed disabled:bg-line disabled:text-graphite"
        >
          {pending ? (signingUp ? "Creating your account…" : "Signing in…") : signingUp ? "Create account" : "Sign in"}
        </button>
      </form>

      <p className="mt-8 text-graphite">
        {signingUp ? "Already have an account? " : "New to VoxRAG? "}
        <Link href={switchHref} className="font-medium text-ink underline decoration-line underline-offset-4 hover:decoration-ink">
          {signingUp ? "Sign in" : "Create an account"}
        </Link>
      </p>
    </>
  );
}

function friendly(error: ApiError): string {
  if (error.status === 422) return "Enter a valid email address.";
  return error.message.endsWith(".") ? error.message : `${error.message}.`;
}

function safeNext(value: string | null): string {
  return value && value.startsWith("/") && !value.startsWith("//") && !value.startsWith("/\\") ? value : "/chat";
}
