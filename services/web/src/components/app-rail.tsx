"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { AccountMenu } from "./account-menu";
import { CloseIcon, DocumentsIcon, MenuIcon, PlusIcon, SignalIcon } from "./icons";
import { Wordmark } from "./wordmark";

/** The chat area's side rail: new chat, conversation history, and the way to voice mode.
 *  On small screens it's a drawer opened from the top bar. */
export function AppRail({ children }: { children?: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const opener = useRef<HTMLButtonElement>(null);
  const drawer = useRef<HTMLElement>(null);
  const closer = useRef<HTMLButtonElement>(null);

  // The open drawer is a dialog: focus moves into it, Tab stays inside it, and Escape closes it.
  // Closing hands focus back to the menu button, unless a link in the drawer was followed.
  useEffect(() => {
    if (!open) return;
    // On the next frame: until then the drawer is still hidden, and hidden things can't take focus.
    const frame = requestAnimationFrame(() => closer.current?.focus());
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        opener.current?.focus();
      } else if (event.key === "Tab" && drawer.current) {
        const items = drawer.current.querySelectorAll<HTMLElement>("a[href], button:not([disabled])");
        const first = items[0];
        const last = items[items.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const close = () => {
    setOpen(false);
    opener.current?.focus();
  };

  return (
    <>
      <header className="flex items-center justify-between border-b border-line bg-paper px-4 py-3 md:hidden">
        <Wordmark />
        <button
          ref={opener}
          type="button"
          onClick={() => setOpen(true)}
          className="rounded-sm p-2 text-ink hover:bg-rail"
          aria-label="Open conversations"
          aria-expanded={open}
          aria-controls="app-rail"
        >
          <MenuIcon />
        </button>
      </header>

      {open && (
        <div className="fixed inset-0 z-30 bg-ink/30 md:hidden" onClick={close} aria-hidden="true" />
      )}

      <nav
        ref={drawer}
        id="app-rail"
        aria-label="Conversations"
        // Following any link in the drawer closes it.
        onClick={(event) => {
          if ((event.target as HTMLElement).closest("a")) setOpen(false);
        }}
        className={`fixed inset-y-0 left-0 z-40 flex w-[17rem] flex-col bg-rail duration-200 md:static md:translate-x-0 ${
          // Closed on mobile: off-screen and out of the tab order. Closing, visibility waits for the
          // slide to finish; opening, it's visible at once, so focus can move straight in.
          open
            ? "visible translate-x-0 transition-[translate]"
            : "-translate-x-full transition-[translate,visibility] max-md:invisible"
        }`}
      >
        <div className="flex items-center justify-between px-5 pt-6 pb-5">
          <Wordmark />
          <button
            ref={closer}
            type="button"
            onClick={close}
            className="rounded-sm p-1.5 text-graphite hover:text-ink md:hidden"
            aria-label="Close conversations"
          >
            <CloseIcon />
          </button>
        </div>

        <div className="px-3">
          <Link
            href="/chat"
            className="flex items-center gap-2 rounded-sm border border-line bg-paper px-3 py-2.5 font-medium text-ink hover:border-ink"
          >
            <PlusIcon size={18} />
            New chat
          </Link>
        </div>

        <div className="mt-6 min-h-0 flex-1 overflow-y-auto px-3 pb-4">{children}</div>

        <div className="border-t border-line px-3 py-3">
          <Link
            href="/voice"
            className="flex items-center gap-3 rounded-sm px-2 py-2 font-medium text-ink hover:bg-paper"
          >
            <span className="grid size-8 place-items-center rounded-full bg-cobalt text-paper">
              <SignalIcon size={16} />
            </span>
            Voice mode
          </Link>
          <Link
            href="/documents"
            className="flex items-center gap-3 rounded-sm px-2 py-2 text-graphite hover:bg-paper hover:text-ink"
          >
            <span className="grid size-8 place-items-center">
              <DocumentsIcon size={18} />
            </span>
            Documents
          </Link>
          <AccountMenu />
        </div>
      </nav>
    </>
  );
}
