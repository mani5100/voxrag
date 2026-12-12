"use client";

// Records a spoken question with MediaRecorder, with a live input level for the meter.
import { useCallback, useEffect, useRef, useState } from "react";

export type Recording = { blob: Blob; filename: string };
export type RecorderState = "idle" | "starting" | "recording";

const MAX_SECONDS = 120;

// The API accepts webm, ogg, m4a/mp4 (among others); browsers record one of these.
const FORMATS: Array<{ mime: string; extension: string }> = [
  { mime: "audio/webm;codecs=opus", extension: "webm" },
  { mime: "audio/webm", extension: "webm" },
  { mime: "audio/ogg;codecs=opus", extension: "ogg" },
  { mime: "audio/mp4", extension: "m4a" },
];

export function microphoneError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError")
    return "Microphone access is blocked. Allow it in your browser's site settings, then try again.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No microphone was found. Connect one and try again.";
  if (name === "NotReadableError") return "The microphone is in use by another app. Close it and try again.";
  return "The microphone couldn't be started. Check your browser's microphone settings.";
}

/** Voice-activity detection: after speech has been heard, a pause this long ends the question. */
export type AutoStop = {
  onSilence: () => void; // speech was heard, then a pause: time to send
  onNoSpeech?: () => void; // nothing was said for a while
  silenceMs?: number;
  noSpeechMs?: number;
};

const SPEECH_LEVEL = 0.08; // smoothed level above which input counts as speech
// Once someone is talking, quieter sound (a soft ending, a trailing word) still counts as talking.
const STILL_TALKING_LEVEL = 0.05;
const MIN_SPEECH_MS = 400;

export function useRecorder({ onLimit, autoStop }: { onLimit?: () => void; autoStop?: AutoStop } = {}) {
  const [state, setState] = useState<RecorderState>("idle");
  const [seconds, setSeconds] = useState(0);
  const [level, setLevel] = useState(0); // 0..1, smoothed input loudness
  const recorder = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const cleanup = useRef<(() => void) | null>(null);
  const onLimitRef = useRef(onLimit);
  const autoStopRef = useRef(autoStop);
  useEffect(() => {
    onLimitRef.current = onLimit;
    autoStopRef.current = autoStop;
  }, [onLimit, autoStop]);

  const release = useCallback(() => {
    cleanup.current?.();
    cleanup.current = null;
    recorder.current = null;
    setState("idle");
    setSeconds(0);
    setLevel(0);
  }, []);

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      throw new Error("Recording needs a secure connection (https or localhost) and a recent browser.");
    }
    setState("starting");
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (error) {
      setState("idle");
      throw new Error(microphoneError(error));
    }

    const format = FORMATS.find((f) => MediaRecorder.isTypeSupported(f.mime));
    const media = new MediaRecorder(stream, format ? { mimeType: format.mime } : undefined);
    chunks.current = [];
    media.ondataavailable = (event) => event.data.size && chunks.current.push(event.data);
    media.start(250);
    recorder.current = media;

    // Input level for the meter.
    const audio = new AudioContext();
    const analyser = audio.createAnalyser();
    analyser.fftSize = 512;
    audio.createMediaStreamSource(stream).connect(analyser);
    const samples = new Uint8Array(analyser.fftSize);
    // Measured on a timer, not animation frames: frames stop in background tabs, and voice
    // detection has to keep working there.
    let smoothed = 0;
    const startedAt = performance.now();
    let speechSince = 0; // when the current stretch of speech began
    let heardSpeech = false;
    let lastLoud = 0;
    let fired = false;
    const measure = () => {
      analyser.getByteTimeDomainData(samples);
      let sum = 0;
      for (const s of samples) sum += ((s - 128) / 128) ** 2;
      smoothed = smoothed * 0.6 + Math.min(1, Math.sqrt(sum / samples.length) * 4) * 0.4;
      setLevel(smoothed);

      const vad = autoStopRef.current;
      if (vad && !fired) {
        const now = performance.now();
        if (smoothed > SPEECH_LEVEL) {
          speechSince ||= now;
          lastLoud = now;
          if (now - speechSince > MIN_SPEECH_MS) heardSpeech = true;
        } else {
          speechSince = 0;
          if (heardSpeech && smoothed > STILL_TALKING_LEVEL) lastLoud = now;
        }
        if (heardSpeech && now - lastLoud > (vad.silenceMs ?? 2200)) {
          fired = true;
          vad.onSilence();
        } else if (!heardSpeech && now - startedAt > (vad.noSpeechMs ?? 8000)) {
          fired = true;
          vad.onNoSpeech?.();
        }
      }
    };
    const meter = window.setInterval(measure, 50);

    const began = performance.now();
    const timer = window.setInterval(() => {
      const elapsed = Math.floor((performance.now() - began) / 1000);
      setSeconds(elapsed);
      if (elapsed >= MAX_SECONDS) onLimitRef.current?.();
    }, 250);

    cleanup.current = () => {
      window.clearInterval(meter);
      window.clearInterval(timer);
      void audio.close();
      stream.getTracks().forEach((t) => t.stop());
    };
    setState("recording");
  }, []);

  /** Stops and returns the recording. */
  const stop = useCallback(async (): Promise<Recording | null> => {
    const media = recorder.current;
    if (!media) return null;
    const stopped = new Promise<void>((resolve) => media.addEventListener("stop", () => resolve(), { once: true }));
    media.stop();
    await stopped;
    const type = media.mimeType || chunks.current[0]?.type || "audio/webm";
    const extension = FORMATS.find((f) => type.startsWith(f.mime.split(";")[0]))?.extension ?? "webm";
    release();
    const blob = new Blob(chunks.current, { type });
    return blob.size ? { blob, filename: `question.${extension}` } : null;
  }, [release]);

  /** Stops and throws the recording away. */
  const cancel = useCallback(() => {
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
    release();
  }, [release]);

  useEffect(() => () => cleanup.current?.(), []);

  return { state, seconds, level, start, stop, cancel, maxSeconds: MAX_SECONDS };
}
