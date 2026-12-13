"""Run IndexTTS-2 on CPU: line 1 of texts.txt for every example voice, line 2 for the 3 lowest-pitched ones.

Runs inside the index-tts checkout (uv run python run_index.py). Reference audio is only the example voices
that the index-tts repo itself ships; no other recordings are used.
"""
import glob
import json
import os
import subprocess
import time
import traceback

import librosa
import numpy as np

from indextts.infer_v2 import IndexTTS2

OUT = "out"
os.makedirs(OUT, exist_ok=True)
LINES = [x.strip() for x in open("texts.txt", encoding="utf-8") if x.strip()]
FIRST, FULL = LINES[0], LINES[1]


def f0_median(path: str) -> float:
    y, sr = librosa.load(path, sr=16000, duration=10)
    f0, _, _ = librosa.pyin(y, fmin=70, fmax=400, sr=sr)
    f0 = f0[~np.isnan(f0)]
    return float(np.median(f0)) if len(f0) else 0.0


def to_mp3(wav: str, mp3: str) -> float:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-ac", "1", "-b:a", "128k", mp3], check=True)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", mp3],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


refs = sorted(glob.glob("examples/voice_*.wav"))
print("refs:", refs, flush=True)
pitch = {r: f0_median(r) for r in refs}
print("pitch:", pitch, flush=True)
low3 = sorted(refs, key=lambda r: pitch[r] or 999)[:3]

tts = IndexTTS2(cfg_path="checkpoints_2/config.yaml", model_dir="checkpoints_2",
                use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)
notes = []


def run(ref: str, text: str, tag: str) -> None:
    name = os.path.splitext(os.path.basename(ref))[0].replace("_", "")
    wav, mp3 = f"{OUT}/os-indextts2-{name}{tag}.wav", f"{OUT}/os-indextts2-{name}{tag}.mp3"
    t0 = time.time()
    try:
        tts.infer(spk_audio_prompt=ref, text=text, output_path=wav, verbose=False)
        dur = to_mp3(wav, mp3)
        os.remove(wav)
        notes.append({"file": os.path.basename(mp3), "ref": os.path.basename(ref), "ref_f0_hz": round(pitch[ref], 1),
                      "chars": len(text), "audio_sec": round(dur, 2), "infer_sec": round(time.time() - t0, 1), "params": "default"})
    except Exception:
        notes.append({"file": os.path.basename(mp3), "ref": os.path.basename(ref), "error": traceback.format_exc()[-800:]})
    json.dump(notes, open(f"{OUT}/notes-indextts2.json", "w"), ensure_ascii=False, indent=1)
    print(notes[-1], flush=True)


for r in refs:
    run(r, FIRST, "-l1")
for r in low3:
    run(r, FULL, "-l2")
