"use client";

// Plays a spoken answer as it streams in: 16-bit PCM chunks, scheduled back to back with Web Audio.

type Listener = (playing: boolean) => void;

export class SpeechPlayer {
  private context: AudioContext | null = null;
  private nextTime = 0;
  private sources = new Set<AudioBufferSourceNode>();
  private listeners = new Set<Listener>();
  private playing = false;

  /** Call from a click or key press: browsers only start audio after a user gesture. */
  unlock() {
    this.context ??= new AudioContext();
    if (this.context.state === "suspended") void this.context.resume();
  }

  enqueue(pcm16Base64: string, sampleRate: number) {
    this.unlock();
    const context = this.context!;
    const bytes = Uint8Array.from(atob(pcm16Base64), (c) => c.charCodeAt(0));
    const samples = new Int16Array(bytes.buffer, 0, bytes.length >> 1);
    if (!samples.length) return;

    const buffer = context.createBuffer(1, samples.length, sampleRate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;

    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    // Right after the previous chunk; a little ahead of now if playback has caught up.
    const at = Math.max(context.currentTime + 0.05, this.nextTime);
    source.start(at);
    this.nextTime = at + buffer.duration;
    this.sources.add(source);
    source.onended = () => {
      this.sources.delete(source);
      if (!this.sources.size) this.setPlaying(false);
    };
    this.setPlaying(true);
  }

  /** Stops speaking now and drops what was queued. */
  stop() {
    for (const source of this.sources) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // already stopped
      }
    }
    this.sources.clear();
    this.nextTime = 0;
    this.setPlaying(false);
  }

  get isPlaying() {
    return this.playing;
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  close() {
    this.stop();
    void this.context?.close();
    this.context = null;
  }

  private setPlaying(playing: boolean) {
    if (playing === this.playing) return;
    this.playing = playing;
    for (const listener of this.listeners) listener(playing);
  }
}
