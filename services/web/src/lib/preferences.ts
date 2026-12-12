"use client";

// Small on/off settings remembered in this browser.
import { useCallback, useSyncExternalStore } from "react";

const listeners = new Set<() => void>();

function subscribe(listener: () => void) {
  listeners.add(listener);
  window.addEventListener("storage", listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", listener);
  };
}

function usePreference(key: string, fallback: boolean): [boolean, (on: boolean) => void] {
  const read = useCallback(() => {
    try {
      const value = localStorage.getItem(key);
      return value === null ? fallback : value === "on";
    } catch {
      return fallback;
    }
  }, [key, fallback]);
  const on = useSyncExternalStore(subscribe, read, () => fallback);
  const set = useCallback(
    (value: boolean) => {
      try {
        localStorage.setItem(key, value ? "on" : "off");
      } catch {
        // storage unavailable: the choice lasts until reload
      }
      listeners.forEach((l) => l());
    },
    [key],
  );
  return [on, set];
}

/** Speak answers in the chat. On by default: VoxRAG is voice-first. */
export const useSpeakAnswers = () => usePreference("voxrag:speak-answers", true);

/** Voice mode listens again after each answer, like a call. */
export const useHandsFree = () => usePreference("voxrag:hands-free", true);
