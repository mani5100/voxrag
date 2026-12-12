"use client";

import { useEffect, useId, useState } from "react";
import { type Account, ApiError, deleteAccount, getAccount, signOut } from "@/lib/api";

const joinedFormat = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "long", year: "numeric" });

/** Who you're signed in as, signing out, and deleting the account with everything it owns. */
export function AccountSettings() {
  const [account, setAccount] = useState<Account | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [leaving, setLeaving] = useState(false);

  useEffect(() => {
    let live = true;
    getAccount()
      .then((a) => live && setAccount(a))
      .catch((e) => live && setLoadError(e instanceof ApiError ? e.message : "Your account couldn't be loaded."));
    return () => {
      live = false;
    };
  }, []);

  async function leave() {
    setLeaving(true);
    try {
      await signOut();
    } finally {
      // A full page load on purpose: nothing of this account stays in memory.
      // eslint-disable-next-line @next/next/no-location-assign-relative-destination
      window.location.assign("/login");
    }
  }

  if (loadError) {
    return (
      <p role="alert" className="mt-8 rounded-sm border border-live/40 bg-live/5 px-3 py-2.5 text-sm text-ink">
        {loadError}
      </p>
    );
  }
  if (!account) return <p className="mt-8 text-graphite">Loading your account…</p>;

  return (
    <>
      <dl className="mt-8 grid max-w-xl grid-cols-[8rem_minmax(0,1fr)] gap-x-6 gap-y-3 border-t border-line pt-5">
        <dt className="text-graphite">Email</dt>
        <dd className="break-all text-ink">{account.email}</dd>
        <dt className="text-graphite">Role</dt>
        <dd className="text-ink">
          {account.role === "admin" ? "Admin: you can also add and delete shared documents" : "Member"}
        </dd>
        <dt className="text-graphite">Joined</dt>
        <dd className="text-ink">{joinedFormat.format(new Date(account.created_at))}</dd>
      </dl>

      <button
        type="button"
        onClick={leave}
        disabled={leaving}
        className="mt-8 rounded-sm border border-line bg-white px-5 py-2.5 font-medium text-ink hover:border-ink disabled:opacity-60"
      >
        {leaving ? "Signing out…" : "Sign out"}
      </button>

      <DeleteAccount isAdmin={account.role === "admin"} />
    </>
  );
}

function DeleteAccount({ isAdmin }: { isAdmin: boolean }) {
  const [open, setOpen] = useState(false);
  const [password, setPassword] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ids = { heading: useId(), password: useId(), error: useId() };

  async function confirm(event: React.FormEvent) {
    event.preventDefault();
    setPending(true);
    setError(null);
    try {
      await deleteAccount(password);
      // The session cookie was cleared with the account; the sign-in page says it's done.
      // eslint-disable-next-line @next/next/no-location-assign-relative-destination
      window.location.assign("/login?deleted=1");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "The account couldn't be deleted. Try again.");
      setPending(false);
    }
  }

  return (
    <section aria-labelledby={ids.heading} className="mt-16 max-w-xl border-t-2 border-live pt-5">
      <h2 id={ids.heading} className="text-lg font-semibold text-ink">
        Delete your account
      </h2>
      <p className="type-read mt-2 text-lg text-graphite">
        This deletes your documents, your conversations and your uploads, then the account itself. It can&rsquo;t be
        undone.{" "}
        {isAdmin
          ? "Shared documents stay: everyone else still uses them."
          : "Shared documents aren't yours, so they stay."}
      </p>

      {!open ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="mt-5 rounded-sm border border-live/60 px-5 py-2.5 font-medium text-ink hover:bg-live/5"
        >
          Delete account…
        </button>
      ) : (
        <form onSubmit={confirm} className="mt-5 space-y-4" aria-describedby={error ? ids.error : undefined}>
          <div>
            <label htmlFor={ids.password} className="text-sm font-medium text-ink">
              Enter your password to confirm
            </label>
            <input
              id={ids.password}
              type="password"
              autoComplete="current-password"
              autoFocus
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="mt-1.5 w-full max-w-sm rounded-sm border border-line bg-white px-3.5 py-3 text-base text-ink focus:border-live focus:outline-none focus-visible:outline-2 focus-visible:outline-offset-0 focus-visible:outline-live"
            />
          </div>
          {error && (
            <p id={ids.error} role="alert" className="rounded-sm border border-live/40 bg-live/5 px-3 py-2.5 text-sm text-ink">
              {error.endsWith(".") ? error : `${error}.`}
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <button
              type="submit"
              disabled={pending || !password}
              className="rounded-sm bg-live px-5 py-2.5 font-medium text-paper hover:brightness-95 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {pending ? "Deleting everything…" : "Delete my account"}
            </button>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                setPassword("");
                setError(null);
              }}
              disabled={pending}
              className="rounded-sm px-5 py-2.5 text-ink hover:bg-rail"
            >
              Keep my account
            </button>
          </div>
        </form>
      )}
    </section>
  );
}
