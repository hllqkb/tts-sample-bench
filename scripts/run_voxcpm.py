"""VoxCPM2 voice design (no reference audio): a plain-language voice description in front of each line of texts.txt."""
import json
import os
import subprocess
import time
import traceback

import soundfile as sf
from voxcpm import VoxCPM

OUT = "out"
os.makedirs(OUT, exist_ok=True)
LINES = [x.strip() for x in open("texts.txt", encoding="utf-8") if x.strip()]
DESC = "年轻男声，语速偏快，像在和朋友讲自己的经验，自然不播音"
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
notes = []
for li, text in enumerate(LINES, 1):
    wav, mp3 = f"{OUT}/os-voxcpm2-l{li}.wav", f"{OUT}/os-voxcpm2-l{li}.mp3"
    t0 = time.time()
    try:
        out = model.generate(text=f"({DESC}){text}", cfg_value=2.0, inference_timesteps=10)
        sf.write(wav, out, model.tts_model.sample_rate)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-ac", "1", "-b:a", "128k", mp3], check=True)
        os.remove(wav)
        notes.append({"file": os.path.basename(mp3), "desc": DESC, "chars": len(text), "audio_sec": round(len(out) / model.tts_model.sample_rate, 2),
                      "infer_sec": round(time.time() - t0, 1), "params": "cfg_value=2.0, inference_timesteps=10 (installed voxcpm has no seed argument)"})
    except Exception:
        notes.append({"file": os.path.basename(mp3), "error": traceback.format_exc()[-800:]})
    print(notes[-1], flush=True)
json.dump(notes, open(f"{OUT}/notes-voxcpm2.json", "w"), ensure_ascii=False, indent=1)
