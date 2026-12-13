"""Run CosyVoice-300M-SFT (preset voices) on CPU: the Chinese male preset reads both lines of texts.txt."""
import json
import os
import subprocess
import sys
import time
import traceback

import soundfile as sf

sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import CosyVoice  # noqa: E402

OUT = "out"
os.makedirs(OUT, exist_ok=True)
LINES = [x.strip() for x in open("texts.txt", encoding="utf-8") if x.strip()]
cv = CosyVoice("pretrained_models/CosyVoice-300M-SFT", load_jit=False, load_trt=False, fp16=False)
spks = cv.list_available_spks()
print("spks:", spks, flush=True)
notes = [{"available_spks": spks}]
ASCII = {"中文男": "zh-male", "中文女": "zh-female", "英文男": "en-male"}
for spk in [s for s in spks if "男" in s and s.startswith("中文")]:
  for li, TEXT in enumerate(LINES, 1):
    mp3 = f"{OUT}/os-cosyvoice-{ASCII.get(spk, 'spk')}-l{li}.mp3"
    wav = mp3[:-4] + ".wav"
    t0 = time.time()
    try:
        import torch
        parts = [o["tts_speech"] for o in cv.inference_sft(TEXT, spk, stream=False)]
        speech = torch.cat(parts, dim=1)
        sf.write(wav, speech.squeeze(0).numpy(), cv.sample_rate)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-ac", "1", "-b:a", "128k", mp3], check=True)
        os.remove(wav)
        notes.append({"file": os.path.basename(mp3), "spk": spk, "chars": len(TEXT), "audio_sec": round(speech.shape[1] / cv.sample_rate, 2),
                      "infer_sec": round(time.time() - t0, 1), "params": "inference_sft default, model CosyVoice-300M-SFT"})
    except Exception:
        notes.append({"file": os.path.basename(mp3), "spk": spk, "error": traceback.format_exc()[-800:]})
    print(notes[-1], flush=True)
json.dump(notes, open(f"{OUT}/notes-cosyvoice.json", "w"), ensure_ascii=False, indent=1)
