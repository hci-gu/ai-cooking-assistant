import { useEffect, useRef, useState } from "react";
import type { SpokenFeedback } from "./useAssistant";

// macOS novelty voices (singing, bells, robots): not for instructions.
const NOVELTY = new Set(
  ("Albert,Bad News,Bahh,Bells,Boing,Bubbles,Cellos,Good News,Jester,Organ,Superstar," +
    "Trinoids,Whisper,Wobble,Zarvox,Junior,Ralph,Fred,Kathy").split(","),
);

/** English voices available in this browser (they load asynchronously). */
export function useVoices(): SpeechSynthesisVoice[] {
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  useEffect(() => {
    if (!("speechSynthesis" in window)) return;
    const load = () =>
      setVoices(
        speechSynthesis
          .getVoices()
          .filter((v) => v.lang.toLowerCase().startsWith("en") && !NOVELTY.has(v.name)),
      );
    load();
    speechSynthesis.addEventListener("voiceschanged", load);
    return () => speechSynthesis.removeEventListener("voiceschanged", load);
  }, []);
  return voices;
}

// -- keeping the audio output awake ------------------------------------------------------
//
// Speakers and headphones (Bluetooth, monitor speakers, many USB DACs) power down after a
// moment of silence and need a few hundred ms to wake up; browser speech doesn't wait, so
// the first sound of every sentence gets cut off. While cooking we play an inaudible signal
// (noise at -80 dBFS: real silence would let the device sleep anyway) so it stays awake.

const WAKE_MS = 600; // how long a sleeping output may need
let audio: { ctx: AudioContext; startedAt: number } | null = null;

export function keepAudioAwake(on: boolean): void {
  if (on && !audio) {
    const ctx = new AudioContext();
    const buffer = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = (Math.random() * 2 - 1) * 1e-4;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.loop = true;
    source.connect(ctx.destination);
    source.start();
    void ctx.resume(); // allowed: the page has been clicked (start / test)
    audio = { ctx, startedAt: performance.now() };
  } else if (!on && audio) {
    void audio.ctx.close();
    audio = null;
  }
}

/** Ms to wait before speaking so a just-woken output doesn't clip the start. */
function wakeDelay(): number {
  if (!audio) return 0;
  return Math.max(0, WAKE_MS - (performance.now() - audio.startedAt));
}

// -- speaking ------------------------------------------------------------------------------

export interface VoiceOptions {
  voice: SpeechSynthesisVoice | null;
  rate: number; // 1 = normal
}

function utterance(text: string, { voice, rate }: VoiceOptions): SpeechSynthesisUtterance {
  const u = new SpeechSynthesisUtterance(text);
  u.lang = voice?.lang ?? "en-US";
  if (voice) u.voice = voice;
  u.rate = rate;
  return u;
}

/** Say a sentence now (the voice test). Wakes the audio output first if needed. */
export function say(text: string, options: VoiceOptions, onEnd?: () => void): void {
  if (!("speechSynthesis" in window)) return;
  const u = utterance(text, options);
  u.onend = u.onerror = () => onEnd?.();
  setTimeout(() => speechSynthesis.speak(u), wakeDelay());
}

/**
 * Speaks new coach feedback with the browser's text-to-speech. Only feedback that arrives
 * live is spoken (history from a reload is not), each message once. If messages pile up
 * faster than they can be said, the backlog is dropped: the latest one matters.
 */
export function useSpeech(feedback: SpokenFeedback[], enabled: boolean, options: VoiceOptions): void {
  const handled = useRef(new Set<number>());
  const queued = useRef(0);
  const { voice, rate } = options;

  useEffect(() => {
    if (!("speechSynthesis" in window)) return;
    const fresh = feedback
      .filter((f) => f.id > 0 && !handled.current.has(f.id))
      .reverse(); // oldest first
    for (const f of fresh) {
      handled.current.add(f.id); // also when muted: unmuting doesn't replay the backlog
      if (!enabled || f.speak === false) continue;
      if (queued.current >= 2) {
        speechSynthesis.cancel();
        queued.current = 0;
      }
      const u = utterance(f.message, { voice, rate });
      u.onend = u.onerror = () => {
        queued.current = Math.max(0, queued.current - 1);
      };
      queued.current += 1;
      setTimeout(() => speechSynthesis.speak(u), wakeDelay());
    }
  }, [feedback, enabled, voice, rate]);

  // Muting stops what is being said right now.
  useEffect(() => {
    if (!enabled && "speechSynthesis" in window) {
      speechSynthesis.cancel();
      queued.current = 0;
    }
  }, [enabled]);
}
