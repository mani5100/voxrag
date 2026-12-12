"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { type Account, getAccount, signOut } from "@/lib/api";

/** Who's signed in, and the way out. Lives at the foot of the rail. */
export function AccountMenu() {
  const [account, setAccount] = useState<Account | null>(null);
  const [leaving, setLeaving] = useState(false);

  useEffect(() => {
    let live = true;
    getAccount()
      .then((a) => live && setAccount(a))
      .catch(() => {}); // a 401 already sends the browser to /login
    return () => {
      live = false;
    };
  }, []);

  async function leave() {
    setLeaving(true);
    try {
      await signOut();
    } finally {
      // A full page load on purpose: nothing of this user's conversations stays in memory.
      // eslint-disable-next-line @next/next/no-location-assign-relative-destination
      window.location.assign("/login");
    }
  }

  return (
    <div className="mt-2 flex items-center gap-2 border-t border-line px-2 pt-3">
      <Link href="/account" className="min-w-0 flex-1 rounded-sm px-1 py-0.5 hover:bg-paper">
        <p className="truncate text-sm text-ink">{account?.email ?? "\u00a0"}</p>
        <p className="text-xs text-graphite">{account?.role === "admin" ? "Admin, your account" : "Your account"}</p>
      </Link>
      <button
        type="button"
        onClick={leave}
        disabled={leaving}
        className="shrink-0 rounded-sm px-2 py-1.5 text-sm text-graphite hover:bg-paper hover:text-ink disabled:opacity-60"
      >
        {leaving ? "Signing out…" : "Sign out"}
      </button>
    </div>
  );
}
