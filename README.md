# tts-sample-bench

Open-source TTS sample runs on GitHub Actions (CPU only).

- `texts.txt`: two lines of test text.
- `scripts/`: one synthesis script per model (IndexTTS-2, CosyVoice-300M-SFT, VoxCPM2 voice design).
- `.github/workflows/tts-samples.yml`: installs each model on a standard runner, synthesizes both lines, and attaches the mp3 files plus timing notes to the `samples-1` release.

IndexTTS-2 uses only the example voices shipped in its own repository as references. No other audio is used.
Models are not mine: IndexTTS-2 (index-tts/index-tts), CosyVoice (FunAudioLLM/CosyVoice), VoxCPM2 (OpenBMB/VoxCPM). Check each project's license before reusing the outputs.
