#!/usr/bin/env python3
"""Generate clean, subtle procedural WAV sound effects for growthx-long-studio:
- pop.wav: soft warm UI pop for character/card/diagram box reveals
- whoosh.wav: gentle airy transition whoosh for scene/chapter changes
- thud.wav: subtle deep cinematic impact for story_stat giant numbers
"""
import os
import wave
import numpy as np

SR = 44100


def write_wav(path: str, samples: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def make_pop() -> np.ndarray:
    dur = 0.095
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    # Warm upward-then-downward pitch sweep
    f = 320.0 + 480.0 * np.exp(-t * 38.0)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    env = np.sin(np.pi * np.clip(t / 0.012, 0, 1) * 0.5) * np.exp(-t * 34.0)
    sig = 0.42 * np.sin(phase) * env
    return sig


def make_whoosh() -> np.ndarray:
    dur = 0.28
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, n)
    # Smooth low-pass moving average for airy, non-harsh whoosh
    win = 28
    kernel = np.ones(win) / win
    smooth = np.convolve(noise, kernel, mode="same")
    # Secondary gentle body resonance
    body = np.sin(2.0 * np.pi * (140.0 + 180.0 * (t / dur)) * t) * 0.18
    env = np.sin(np.pi * (t / dur)) ** 1.7
    sig = (smooth * 0.75 + body) * env * 0.38
    return sig


def make_thud() -> np.ndarray:
    dur = 0.26
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    f = 58.0 + 115.0 * np.exp(-t * 26.0)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    env = (1.0 - np.exp(-t * 240.0)) * np.exp(-t * 14.0)
    sig = 0.55 * np.sin(phase) * env
    return sig


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sfx_dir = os.path.join(root, "assets", "sfx")
    write_wav(os.path.join(sfx_dir, "pop.wav"), make_pop())
    write_wav(os.path.join(sfx_dir, "whoosh.wav"), make_whoosh())
    write_wav(os.path.join(sfx_dir, "thud.wav"), make_thud())
    print(f"[SFX] Generated pop.wav, whoosh.wav, thud.wav in {sfx_dir}")


if __name__ == "__main__":
    main()
