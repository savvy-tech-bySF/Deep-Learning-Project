import os, subprocess, json, time
from pathlib import Path

# env safety (works even if you forgot to set in shell)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", r"C:\DL\hf_cache")
os.environ.setdefault("CT2_DIR", r"C:\DL\ct2_cache")

# ---- CONFIG ----
VIDEO = next((p for p in (Path("raw_videos")).glob("*.*")), None)
LANG = "ur"
MODEL = "medium"   # use "medium" for quick test, upgrade to "large-v2" later
# ---------------

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

tmp_wav = Path("tmp_15s.wav")
print("Cutting 15s sample…")
subprocess.run([FFMPEG,"-y","-ss","30","-i",str(VIDEO),"-t","15","-ac","1","-ar","16000","-vn",str(tmp_wav)],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("Loading faster-whisper…")
from faster_whisper import WhisperModel
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
model = WhisperModel(MODEL, device=device, compute_type="float32")

print("Transcribing sample…")
segs, info = model.transcribe(str(tmp_wav), language=LANG, task="transcribe",
                              word_timestamps=True, beam_size=5, best_of=5,
                              condition_on_previous_text=False, temperature=0.0)

words=[]
text=[]
for s in segs:
    if s.text: text.append(s.text.strip())
    if getattr(s,"words",None):
        for w in s.words:
            words.append({"start":float(w.start or 0),"end":float(w.end or 0),"word":(w.word or "").strip()})

print("Text:", " ".join(text)[:200], "…")
print(f"Word tokens: {len(words)}")
Path("smoke_words.json").write_text(json.dumps({"text":" ".join(text),"words":words}, ensure_ascii=False, indent=2), encoding="utf-8")
print("Wrote smoke_words.json")
