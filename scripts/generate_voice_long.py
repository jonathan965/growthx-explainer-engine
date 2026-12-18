#!/usr/bin/env python3
"""Generate 8-12 min English narration with Qwen3-TTS (paragraph-chunked for stable long-form quality)
+ 100% Python-3.13-safe faster-whisper word alignment via soundfile float32 NumPy array.
Outputs <episode_dir>/audio/voice.mp3 and <episode_dir>/audio/words.json.
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def split_paragraphs(text: str, max_chars: int = 550) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    chunks = []
    for p in paras:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            sents = re.split(r"(?<=[.!?])\s+", p)
            cur = ""
            for s in sents:
                if len(cur) + len(s) + 1 <= max_chars:
                    cur = f"{cur} {s}".strip()
                else:
                    if cur:
                        chunks.append(cur)
                    cur = s
            if cur:
                chunks.append(cur)
    return chunks


def generate_voice(script_text: str, out_mp3: Path, ref_audio: str | None = None, tempo: float = 1.04):
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Qwen3-TTS (run on Google Colab Tesla T4).")

    dtype = torch.float16
    use_clone = bool(ref_audio and Path(ref_audio).exists())
    if use_clone:
        print(f"[Voice] Loading Qwen3-TTS Base for voice clone: {ref_audio}")
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=dtype)
    else:
        print("[Voice] Loading Qwen3-TTS CustomVoice (Ryan)...")
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cuda:0", dtype=dtype)

    chunks = split_paragraphs(script_text)
    print(f"[Voice] Synthesizing {len(chunks)} chunks...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        concat_list = tmp_dir / "list.txt"
        lines = []
        for idx, chunk in enumerate(chunks):
            if use_clone:
                wavs, sr = model.generate_voice_clone(text=chunk, language="English", ref_audio=ref_audio, ref_text="")
            else:
                wavs, sr = model.generate_custom_voice(
                    text=chunk,
                    language="English",
                    speaker="Ryan",
                    instruct="Engaging, calm, articulate YouTube psychology explainer narrator, natural pacing and emphasis.",
                )
            wav_p = tmp_dir / f"chunk_{idx:03d}.wav"
            # Add 220ms natural breath pause between paragraphs
            audio = np.asarray(wavs[0], dtype=np.float32)
            pause = np.zeros(int(sr * 0.22), dtype=np.float32)
            sf.write(str(wav_p), np.concatenate([audio, pause]), sr)
            lines.append(f"file '{wav_p}'")
            print(f"  chunk {idx + 1}/{len(chunks)} done")

        concat_list.write_text("\n".join(lines))
        raw_wav = tmp_dir / "full_raw.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(raw_wav)], check=True)
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(raw_wav),
            "-af", f"atempo={tempo},loudnorm=I=-15:TP=-1.5:LRA=9",
            "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3),
        ], check=True)
    print(f"[Voice] Saved normalized narration -> {out_mp3}")


def align_words(voice_mp3: Path, words_json: Path, model_size: str = "small"):
    import soundfile as sf
    from faster_whisper import WhisperModel

    with tempfile.TemporaryDirectory() as tmp:
        wav16 = Path(tmp) / "voice_16k.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(voice_mp3), "-ac", "1", "-ar", "16000", str(wav16)], check=True)
        audio_np, sr = sf.read(str(wav16), dtype="float32")
        duration = float(len(audio_np) / sr)

    print(f"[Align] Running faster-whisper ({model_size}) on {duration:.1f}s float32 numpy array...")
    model = WhisperModel(model_size, device="cuda", compute_type="float16")
    segments, _ = model.transcribe(audio_np, language="en", word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        for w in (seg.words or []):
            txt = w.word.strip()
            if txt:
                words.append({"w": txt, "t0": round(float(w.start), 3), "t1": round(float(w.end), 3)})

    payload = {"audio": "audio/voice.mp3", "duration": round(duration, 3), "method": "faster-whisper", "words": words}
    words_json.write_text(json.dumps(payload, indent=2))
    print(f"[Align] Saved {len(words)} word timestamps -> {words_json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode_dir", help="Episode folder containing audio/script.txt")
    ap.add_argument("--ref", default=None, help="Optional reference WAV for voice cloning")
    ap.add_argument("--align-only", action="store_true", help="Skip TTS and only align existing audio/voice.mp3")
    args = ap.parse_args()

    ep = Path(args.episode_dir).resolve()
    script_p = ep / "audio" / "script.txt"
    voice_p = ep / "audio" / "voice.mp3"
    words_p = ep / "audio" / "words.json"

    if not args.align_only:
        generate_voice(script_p.read_text(), voice_p, ref_audio=args.ref)
    align_words(voice_p, words_p)


if __name__ == "__main__":
    main()
